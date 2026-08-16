"""
第十课练习 A：HuggingFace 推理实战（本地 RTX 3060 可跑）
=========================================================
加载 Qwen2.5-0.5B-Instruct（约 1GB 权重），做对话生成 + 采样参数对比 + PPL 实验。
运行：python hf_inference.py

⚠️ 网络提示：国内下载 HuggingFace 模型可先设置镜像：
   在 PowerShell 里:  $env:HF_ENDPOINT = "https://hf-mirror.com"
   或在代码开头加:   import os; os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"
"""
import os
# os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"   # 需要镜像时取消注释

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL_NAME = "Qwen/Qwen2.5-0.5B-Instruct"

print(f"加载 {MODEL_NAME} ...")
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
model = AutoModelForCausalLM.from_pretrained(
    MODEL_NAME,
    torch_dtype=torch.bfloat16,     # 3090/3060 都支持 BF16
    device_map="auto",
)
n_params = sum(p.numel() for p in model.parameters())
print(f"参数量: {n_params/1e6:.0f}M   词表大小: {tokenizer.vocab_size}   设备: {model.device}")

# ---------- 1. 对话生成 ----------
def chat(user, max_new_tokens=100, **gen_kwargs):
    messages = [{"role": "user", "content": user}]
    prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
    out = model.generate(**inputs, max_new_tokens=max_new_tokens, pad_token_id=tokenizer.eos_token_id,
                         do_sample=True, **gen_kwargs)
    return tokenizer.decode(out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True)

print("\n=== 默认采样（temperature=0.7）===")
print(chat("用三句话解释什么是反向传播"))

print("\n=== temperature=0.1（保守）===")
print(chat("写一首关于秋天的五言绝句", temperature=0.1))

print("\n=== temperature=1.5（发散）===")
print(chat("写一首关于秋天的五言绝句", temperature=1.5))

# ---------- 2. Perplexity 实验 ----------
def perplexity(text):
    enc = tokenizer(text, return_tensors="pt").to(model.device)
    with torch.no_grad():
        logits = model(**enc).logits
    logits = logits[..., :-1, :].contiguous()
    labels = enc["input_ids"][..., 1:].contiguous()
    loss = torch.nn.functional.cross_entropy(logits.view(-1, logits.size(-1)), labels.view(-1))
    return float(torch.exp(loss))

print("\n=== Perplexity（越低 = 模型越会预测这段文本）===")
tests = [
    "机器学习的核心是从数据中自动学习规律。",
    "深度学习是一种基于多层神经网络的机器学习方法。",
    "qzwxecrv tbynmkiu opljhgf dsa",
]
for t in tests:
    print(f"PPL={perplexity(t):8.2f}  | {t[:18]}...")

print("""
观察：
  1) temperature 对「创造力 vs 保守」的影响（0.1 可能复读、1.5 可能乱来）。
  2) PPL：正常中文 PPL 低，乱码 PPL 高 → PPL 衡量「模型对这段文本的熟悉度」。
""")
