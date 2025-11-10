#!/bin/bash
#SBATCH --partition=gpu-a40
#SBATCH --account=ark
#SBATCH --gres=gpu:1
#SBATCH --time=7-23:59:00
#SBATCH --job-name=registry_gateway

source ~/.bashrc
conda deactivate
conda activate textdiff

echo "Server Started"

literegistry gateway --registry /gscratch/scrubbed/zhengbr/registry --host 0.0.0.0 --port 8080