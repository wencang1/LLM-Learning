#!/bin/bash
#SBATCH --job-name=llm-single
#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=04:00:00
#SBATCH --output=logs/%x-%j.out

set -euo pipefail
# 按集群实际模块/环境修改下面两行
source .venv/bin/activate
srun python scripts/device_doctor.py
