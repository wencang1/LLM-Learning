#!/usr/bin/env bash
# 第十课练习 B：在集群上用 vLLM 部署 OpenAI 兼容 API
# =====================================================
# 用法: bash vllm_serve.sh [模型名] [张量并行卡数] [端口]
# 例:   bash vllm_serve.sh Qwen/Qwen2.5-0.5B-Instruct 1 8000
#       bash vllm_serve.sh Qwen/Qwen2.5-7B-Instruct 2 8000
#
# 前置（一次性，见集群接入指南）:
#   conda activate llm
#   pip install vllm transformers
#
# 启动后测试:
#   curl http://localhost:8000/v1/models
#   python bench_client.py 8 32

MODEL="${1:-Qwen/Qwen2.5-0.5B-Instruct}"
TP="${2:-1}"
PORT="${3:-8000}"

echo "部署 $MODEL, tensor-parallel-size=$TP, port=$PORT"
python -m vllm.entrypoints.openai.api_server \
    --model "$MODEL" \
    --tensor-parallel-size "$TP" \
    --max-model-len 8192 \
    --gpu-memory-utilization 0.9 \
    --port "$PORT"
