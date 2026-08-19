#!/bin/bash
#SBATCH --job-name=llm-ddp8
#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:8
#SBATCH --cpus-per-task=64
#SBATCH --mem=256G
#SBATCH --time=04:00:00
#SBATCH --output=logs/%x-%j.out

set -euo pipefail
source .venv/bin/activate
export OMP_NUM_THREADS=8
export NCCL_DEBUG=WARN
mkdir -p logs
srun torchrun --standalone --nnodes=1 --nproc_per_node=8 scripts/ddp_toy.py
