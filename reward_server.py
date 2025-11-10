from fastapi import HTTPException
from pydantic import BaseModel
from typing import List, Optional, Dict
import asyncio
import uvicorn
import os
import gc
import time
import uuid
import random
import socket
import types
from threading import Thread
from queue import Queue

import torch
import numpy as np  # optional, but kept since it was in your original
from fire import Fire

from transformers import AutoTokenizer
from model.modeling_dream import DreamModel
from model.generation_utils_block import DreamGenerationMixin

# literegistry
from literegistry import ServiceAPI

# --- CUDA allocator hint (as in your original) ---
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

# --- Globals ---
MODEL = None
TOKENIZER = None
TASK_QUEUE = Queue()
RESULTS: Dict[str, dict] = {}
TASK_THREAD = None


# --- Schemas (unchanged route contract; added gen params with defaults) ---
class PredictionRequest(BaseModel):
    texts: List[str]
    context: Optional[List[str]] = None
    use_tqdm: bool = False
    batch_size: Optional[int] = None

    # Optional generation controls (backward compatible)
    max_new_tokens: int = 128
    steps: int = 128
    temperature: float = 1
    top_p: Optional[float] = None
    top_k: Optional[int] = None
    alg: str = "entropy"
    alg_temp: float = 0.1
    block_length: int = 32


class TaskStatus(BaseModel):
    status: str
    rewards: Optional[List[float]] = None        # kept for backward compatibility
    generations: Optional[List[str]] = None      # NEW: holds text generations
    error: Optional[str] = None
    extra: Optional[List[str]] = None
    prompts: Optional[List[str]] = None          # NEW: echoes original inputs


# --- Utilities ---
def clear_gpu_memory():
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
    gc.collect()


def _trim_at_eos(text: str, eos_token: Optional[str]) -> str:
    if eos_token and eos_token in text:
        return text.split(eos_token)[0].strip()
    return text.strip()


# --- Worker thread: now does generation, not evaluation ---
def process_queue():
    global MODEL, TOKENIZER
    while True:
        try:
            if not TASK_QUEUE.empty():
                task_id, request = TASK_QUEUE.get()
                try:
                    # If you previously used set_context, keep only if supported by your model.
                    # DreamModel typically doesn't expose set_context; comment left for clarity.
                    # if request.context is not None and hasattr(MODEL, "set_context"):
                    #     MODEL.set_context(request.context)

                    outs: List[str] = []
                    with torch.no_grad():
                        for user_input in request.texts:
                            # Apply chat template like in your working script
                            message = [{"role": "user", "content": user_input}]
                            inputs = TOKENIZER.apply_chat_template(
                                message,
                                return_tensors="pt",
                                return_dict=True,
                                add_generation_prompt=True,
                            )
                            input_ids = inputs.input_ids.to("cuda")
                            attention_mask = inputs.attention_mask.to("cuda")

                            output = MODEL.diffusion_generate(
                                input_ids,
                                attention_mask=attention_mask,
                                max_new_tokens=request.max_new_tokens,
                                output_history=True,
                                return_dict_in_generate=True,
                                steps=request.steps,
                                temperature=request.temperature,
                                top_p=request.top_p,
                                top_k=request.top_k,
                                alg=request.alg,
                                alg_temp=request.alg_temp,
                                block_length=request.block_length,
                            )

                            # Decode only the new tokens
                            new_tokens = output.sequences[0][len(input_ids[0]):].tolist()
                            gen = TOKENIZER.decode(new_tokens)
                            gen = _trim_at_eos(gen, TOKENIZER.eos_token)
                            outs.append(gen)

                    # Preserve old field ('rewards') as None; add 'generations' and 'prompts'
                    RESULTS[task_id] = {
                        "status": "completed",
                        "rewards": None,
                        "generations": outs,
                        "prompts": request.texts,  # NEW
                    }

                    clear_gpu_memory()

                except Exception as e:
                    RESULTS[task_id] = {
                        "status": "failed",
                        "error": str(e),
                        "extra": [str(len(t)) for t in request.texts] if getattr(request, "texts", None) else None,
                        "prompts": request.texts if getattr(request, "texts", None) else None,  # NEW
                    }
                    # Optional: log traceback for debugging
                    import traceback
                    print(f"Error processing task {task_id}:\n{traceback.format_exc()}")
                finally:
                    TASK_QUEUE.task_done()
            else:
                time.sleep(0.1)
        except Exception as e:
            print(f"Error in queue processing: {str(e)}")
            time.sleep(1)


# --- Server factory (routes unchanged) ---
def create_server(
    reward_type: str = "value",  # kept for compatibility; unused in generation mode
    reward_model_path: str = "Dream-org/Dream-v0-Instruct-7B",
    reward_model_batch_size: int = 8,  # unused; kept for compatibility
    reward_device: int = 0,
    reward_device_count: int = 1,
    host: str = "0.0.0.0",
    request_timeout: int = 360 * 2,
    poll_interval: int = 1,
    registry_path: str = "/gscratch/scrubbed/zhengbr/registry",
):
    port = random.randint(8000, 10000)
    metadata = {
        # Keep registry compatible; route remains /evaluate
        "reward_type": reward_type,
        "device": reward_device,
        "device_count": reward_device_count,
        "model_path": reward_model_path,
        "route": "/evaluate",
        "args": ["context", "texts"],
        # You may optionally add a service label without breaking consumers:
        "service": "text-generation",
    }

    app = ServiceAPI(
        title="Dream Text Generation Server (evaluate route)",
        hostname=f"{socket.gethostname()}.hyak.local",
        port=port,
        metadata=metadata,
        registry_path=registry_path,
    )

    @app.on_event("startup")
    async def startup():
        global MODEL, TOKENIZER, TASK_THREAD
        try:
            # Load tokenizer + model like your working code
            TOKENIZER = AutoTokenizer.from_pretrained(
                reward_model_path, trust_remote_code=True
            )
            MODEL = DreamModel.from_pretrained(
                reward_model_path,
                torch_dtype=torch.bfloat16,
                trust_remote_code=True,
            ).to("cuda").eval()

            # Bind generation mixin methods
            MODEL.diffusion_generate = types.MethodType(DreamGenerationMixin.diffusion_generate, MODEL)
            MODEL._sample = types.MethodType(DreamGenerationMixin._sample, MODEL)

            # Start queue processing thread
            TASK_THREAD = Thread(target=process_queue, daemon=True)
            TASK_THREAD.start()

        except Exception as e:
            print(f"Error loading model: {str(e)}")
            raise HTTPException(status_code=500, detail=f"Model loading failed: {str(e)}")

    # --- Routes (unchanged paths) ---
    @app.post("/v1/completions", response_model=TaskStatus)
    async def evaluate(request: PredictionRequest):
        if MODEL is None:
            raise HTTPException(status_code=503, detail="Model not loaded")

        task_id = str(uuid.uuid4())
        RESULTS[task_id] = {"status": "pending"}
        TASK_QUEUE.put((task_id, request))

        print(f"Task {task_id} added to queue. batchsize: {len(request.texts)}")

        # Poll for result up to timeout
        elapsed = 0.0
        while elapsed < request_timeout:
            result = RESULTS.get(task_id)
            if result and result["status"] in ("completed", "failed"):
                return TaskStatus(**result)
            await asyncio.sleep(poll_interval)
            elapsed += poll_interval

        # Timed out
        raise HTTPException(status_code=504, detail="Task processing took too long")

    @app.get("/queue_size")
    async def get_queue_size():
        return {"queue_size": TASK_QUEUE.qsize()}

    @app.get("/health")
    async def health_check():
        if MODEL is None:
            raise HTTPException(status_code=503, detail="Model not loaded")
        if not TASK_THREAD or not TASK_THREAD.is_alive():
            raise HTTPException(status_code=503, detail="Task processing thread not running")
        return {
            "status": "healthy",
            "service": "text-generation",
            "device": f"cuda:{reward_device}" if torch.cuda.is_available() else "cpu",
            "queue_size": TASK_QUEUE.qsize(),
        }

    # Run the server
    uvicorn.run(app, host=host, port=port)


if __name__ == "__main__":
    Fire(create_server)
