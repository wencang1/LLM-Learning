#!/usr/bin/env bash
# 集群环境一键检查 —— 连上集群后跑这一条命令，把输出整段贴给我即可
# 用法: bash 集群检查.sh
set -u

echo "==================== 1. GPU 与驱动 ===================="
nvidia-smi || echo "[FAIL] nvidia-smi 不可用——请确认驱动已安装"
echo
echo "==================== 2. 卡间拓扑 ===================="
nvidia-smi topo -m || echo "[FAIL] topo 查询失败"
echo
echo "==================== 3. CUDA 编译器 ===================="
nvcc --version 2>/dev/null | tail -2 || echo "[WARN] 未找到 nvcc（仅驱动也可用，但训练需与 torch 匹配）"
echo
echo "==================== 4. Python / conda ===================="
python --version 2>&1 || echo "[WARN] 无 python"
conda --version 2>&1 || echo "[WARN] 无 conda（后续用 miniconda）"
echo
echo "==================== 5. 内存与磁盘 ===================="
free -h | head -2
echo "---"
df -h / | tail -1
echo
echo "==================== 6. 磁盘可用空间(数据目录建议) ===================="
df -h | grep -E "^/dev|Filesystem" | head -8
echo
echo "==================== 7. 网络(多机用) ===================="
ip addr show 2>/dev/null | grep -E "inet " | grep -v 127.0.0.1 || hostname -I 2>/dev/null
echo
echo "==================== 完成 ===================="
echo "请把以上全部输出贴给我（或直接贴文件）。"
