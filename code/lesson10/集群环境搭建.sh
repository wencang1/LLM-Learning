#!/usr/bin/env bash
# 集群环境搭建 —— 连上集群后，一键装好训练全家桶
# 用法: bash 集群环境搭建.sh     (建议先跑 集群检查.sh 确认环境)
set -e

ENV_NAME="llm"

echo "=== [1/4] 检查 conda ==="
if ! command -v conda >/dev/null 2>&1; then
    echo "未检测到 conda，安装 Miniconda 到 \$HOME/miniconda3 ..."
    wget -q https://repo.anaconda.com/miniconda/Miniconda3-latest-Linux-x86_64.sh -O /tmp/miniconda.sh
    bash /tmp/miniconda.sh -b -p "$HOME/miniconda3"
    # shellcheck disable=SC1091
    source "$HOME/miniconda3/etc/profile.d/conda.sh"
else
    echo "已检测到 conda"
fi
# shellcheck disable=SC1091
source "$HOME/miniconda3/etc/profile.d/conda.sh" 2>/dev/null || true

echo "=== [2/4] 创建环境 $ENV_NAME (Python 3.11) ==="
conda create -n "$ENV_NAME" python=3.11 -y
conda activate "$ENV_NAME"

echo "=== [3/4] 安装 PyTorch (CUDA 12.1, 适配 3090) ==="
pip install torch --index-url https://download.pytorch.org/whl/cu121

echo "=== [4/4] 安装生态库 ==="
pip install transformers datasets accelerate peft trl sentencepiece
pip install vllm
pip install wandb tensorboard   # 实验监控（可选但推荐）

echo
echo "=== 验证 ==="
python -c "import torch; print('torch', torch.__version__, '| cuda:', torch.cuda.is_available(), '| gpus:', torch.cuda.device_count())"
echo
echo "完成！以后使用:  conda activate $ENV_NAME"
echo "下一步: 按 快速开始.md 的集群任务开始（L11 起需要本环境）"
