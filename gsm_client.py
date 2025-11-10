#!/usr/bin/env python3
import sys
import json
import math
import requests
from concurrent.futures import ThreadPoolExecutor, as_completed
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry
from tqdm import tqdm
from collections import defaultdict
import os  # <-- added
import threading  # <-- added

if len(sys.argv) < 2:
    print("Usage: python client.py <gateway_or_node_name_without_domain>")
    sys.exit(1)

HOST = sys.argv[1]
PORT = 8080
URL = f"http://{HOST}.hyak.local:{PORT}/v1/completions"
HEADERS = {"Content-Type": "application/json"}
RESULT = defaultdict(list)
RESULT_LOCK = threading.Lock()  # <-- added

BATCH_SIZE = 5
CONCURRENCY = 128
TIMEOUT = 560
NUM_SAMPLES = 32

DATA_PATH = "/mmfs1/gscratch/ark/zhengbr/text-diffusion/RMData/gsm8k_regenerate.jsonl"
MODEL_NAME = "Dream-org/Dream-v0-Instruct-7B"

# ---- checkpointing knobs (added) ----
CHECKPOINT_EVERY = 1000  # generations (successful items) between checkpoints
OUTPUT_PATH = "gsm_data_regenerated.json"
TMP_PATH = OUTPUT_PATH + ".tmp"

try:
    with open(OUTPUT_PATH, "r") as f:
        loaded = json.load(f)
    RESULT = defaultdict(list, {k: list(v) for k, v in loaded.items()})
except FileNotFoundError:
    pass


def make_session(pool_maxsize=CONCURRENCY * 2):
    """Connection-pooled session with basic retries on transient errors."""
    sess = requests.Session()
    retry = Retry(
        total=3,
        backoff_factor=0.5,
        status_forcelist=(429, 500, 502, 503, 504),
        allowed_methods=frozenset(["POST", "GET"]),
        raise_on_status=False,
    )
    adapter = HTTPAdapter(pool_connections=pool_maxsize, pool_maxsize=pool_maxsize, max_retries=retry)
    sess.mount("http://", adapter)
    sess.mount("https://", adapter)
    return sess


def post_batch(session, url, headers, batch):
    """Send one batch; return (ok, status_code or error)."""
    payload = {"model": MODEL_NAME, "texts": batch}
    try:
        r = session.post(url, headers=headers, json=payload, timeout=TIMEOUT)
        # Consider 200 the only success; you can parse r.json() if you need outputs
        if r.status_code == 200:
            data = dict(r.json())
            with RESULT_LOCK:  # <-- added
                for index, prompt in enumerate(data["prompts"]):
                    RESULT[prompt].append(data["generations"][index])
            return True, 200
        return False, r.status_code
    except Exception as e:
        return False, str(e)


# ---- new helper: atomic checkpoint write ----
def write_checkpoint():
    with RESULT_LOCK:  # <-- added
        snapshot = {k: list(v) for k, v in RESULT.items()}  # <-- added
    with open(TMP_PATH, "w") as f:
        json.dump(snapshot, f)  # <-- changed to dump snapshot
    os.replace(TMP_PATH, OUTPUT_PATH)


def main():
    texts = []
    with open(DATA_PATH, "r") as f:
        for line in f:
            for i in range(NUM_SAMPLES):
                texts.append(json.loads(line)["question"])
    #texts = texts[43029:]
    batches = [texts[i:i + BATCH_SIZE] for i in range(0, len(texts), BATCH_SIZE)]

    session = make_session()

    successes = 0
    failures = 0
    failure_samples = []

    # ---- tracking for checkpointing (added) ----
    gens_completed = 0
    last_checkpoint_at = 0

    with ThreadPoolExecutor(max_workers=CONCURRENCY) as ex, tqdm(total=len(batches), desc="Submitting", unit="batch") as pbar:
        for start in range(0, len(batches), CONCURRENCY):
            group = batches[start:start + CONCURRENCY]

            # map futures to their batch sizes so we can count "generations"
            future_to_batchlen = {}
            futures = []
            for batch in group:
                fut = ex.submit(post_batch, session, URL, HEADERS, batch)
                future_to_batchlen[fut] = len(batch)
                futures.append(fut)

            # Wait for this wave to finish before launching the next
            for fut in as_completed(futures):
                ok, info = fut.result()
                if ok:
                    successes += 1
                    gens_completed += future_to_batchlen[fut]  # ---- increment generations (added)
                    # checkpoint if we've crossed the next threshold
                    if gens_completed - last_checkpoint_at >= CHECKPOINT_EVERY:
                        write_checkpoint()
                        last_checkpoint_at = gens_completed
                else:
                    print(info)
                    failures += 1
                    if len(failure_samples) < 5:
                        failure_samples.append(info)
                pbar.update(1)

    print(f"\nDone. Success: {successes}, Failures: {failures}")
    if failure_samples:
        print("Sample failure info:", failure_samples)

    # final save
    write_checkpoint()


if __name__ == "__main__":
    main()
