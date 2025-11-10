#!/bin/bash
#SBATCH --job-name=gsm_client
#SBATCH --partition=gpu-2080ti    
#SBATCH --account=ark        
#SBATCH --nodes=1
#SBATCH --ntasks=1                 
#SBATCH --cpus-per-task=16         
#SBATCH --mem=60G                  
#SBATCH --time=1-02:00:00
#SBATCH --output=gsm_client.out

source ~/.bashrc
conda deactivate
conda activate textdiff

python gsm_client.py g3041