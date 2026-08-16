"""
第二十三课练习：量化 —— 先看懂误差，再上真模型
================================================
Part A（必做，纯 numpy）：对称量化的误差分析 + outlier 的作用（AWQ 的动机）
Part B（可选，需 bitsandbytes）：真实模型 4bit 加载对比
运行：python quantize_demo.py
"""
import numpy as np

np.random.seed(0)

# ---------- Part A: 对称量化误差 ----------
def quantize_sym(w, bits):
    """对称量化: w_q = round(w/s)*s, s = max|w| / (2^(bits-1)-1)"""
    s = np.abs(w).max() / (2 ** (bits - 1) - 1)
    w_q = np.round(w / s).clip(-2 ** (bits - 1), 2 ** (bits - 1) - 1) * s
    return w_q

def report(name, w, bits_list=(8, 4, 3)):
    print(f"\n{name}:")
    for bits in bits_list:
        wq = quantize_sym(w, bits)
        mse = np.mean((w - wq) ** 2)
        snr = 10 * np.log10(np.var(w) / mse + 1e-12)
        print(f"  {bits}bit:  MSE={mse:.3e}  信噪比 SNR={snr:.1f} dB")

# 典型 LLM 权重分布: 高斯主体 + 少量 outlier（稀疏大值）
w_normal = np.random.randn(4096, 4096).astype(np.float32) * 0.02
w_outlier = w_normal.copy()
w_outlier[::100] *= 10        # 每 100 行放一个大 outlier

report("含 outlier 的权重（真实 LLM 常见）", w_outlier)
report("无 outlier 的纯高斯权重", w_normal)

print("""
观察：
  1) 同是 4bit，有 outlier 的 MSE 远大于无 outlier 的——因为 scale 被 outlier 撑大，
     大多数「小权重」被粗量化。
  2) 这就是 GPTQ/AWQ 存在的意义：不简单按全局 scale 舍入，而是逐层/逐通道优化、
     保护重要权重。AWQ 的核心直觉 = 找重要通道，别让 outlier 毁掉整层。
""")

# ---------- Part B（可选）: 真实模型 4bit 对比 ----------
# pip install bitsandbytes
# from transformers import AutoModelForCausalLM, BitsAndBytesConfig
# qcfg = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_compute_dtype=torch.bfloat16,
#                           bnb_4bit_quant_type="nf4")
# model_4bit = AutoModelForCausalLM.from_pretrained("Qwen/Qwen2.5-7B",
#                                                   quantization_config=qcfg, device_map="auto")
# model_bf16 = AutoModelForCausalLM.from_pretrained("Qwen/Qwen2.5-7B",
#                                                   torch_dtype=torch.bfloat16, device_map="auto")
# 对比: 显存占用 / 生成速度 / 同文本 PPL（L16 的 compute_ppl 思路）
print("""
Part B 提示：真实模型上对比 4bit vs BF16 的（显存, 速度, PPL 三项）。
  预期: 4bit 显存 ~1/4、速度相当或略快、PPL 略升（INT4 通常 <5% 相对退化）。
""")
