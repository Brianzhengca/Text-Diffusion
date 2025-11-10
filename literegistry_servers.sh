#!/bin/bash
#SBATCH --partition=ckpt
#SBATCH --account=ark
#SBATCH --gres=gpu:2
#SBATCH --constraint="[l40|a40|l40s]"
#SBATCH --time=2-13:59:00
#SBATCH --job-name=run_evals
#SBATCH --requeue

source ~/.bashrc
conda deactivate
conda activate textdiff

python reward_server.py