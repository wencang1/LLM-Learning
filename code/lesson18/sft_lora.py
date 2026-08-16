"""
第十八课练习：LoRA SFT 指令微调（peft + transformers）
======================================================
对 Qwen2.5-0.5B（基座版）做指令微调：内置 12 条中文指令，
对比 SFT 前后的回答，观察「不会听话 -> 会听话」的转变。
运行：python sft_lora.py   （首次下载模型约 1GB）
前置：pip install peft transformers
"""
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import LoraConfig, get_peft_model

torch.manual_seed(0)
device = "cuda" if torch.cuda.is_available() else "cpu"

# ---------- 数据：12 条中英指令（教学演示；真实场景用开源指令集/自造）----------
DATA = [
    ("用一句话介绍机器学习", "机器学习是让计算机从数据中自动学习规律的技术。"),
    ("2 + 3 等于几？", "2 + 3 = 5。"),
    ("太阳从哪边升起？", "太阳从东方升起。"),
    ("水的化学式是什么？", "水的化学式是 H2O。"),
    ("一年有几个季节？", "一年有四个季节：春、夏、秋、冬。"),
    ("什么是反向传播？", "反向传播是神经网络中根据损失函数计算梯度并更新参数的算法。"),
    ("猫是哺乳动物吗？", "是的，猫是哺乳动物。"),
    ("中国有多少个省份？", "中国有 34 个省级行政区。"),
    ("地球绕什么转？", "地球绕太阳转。"),
    ("请用三个词描述夏天", "炎热、阳光、蝉鸣。"),
    ("What is the capital of France?", "The capital of France is Paris."),
    ("1 米等于多少厘米？", "1 米等于 100 厘米。"),
]

# ---------- 模型：用基座版（不是 Instruct），SFT 效果才明显 ----------
MODEL = "Qwen/Qwen2.5-0.5B"
print(f"加载 {MODEL} ...")
tokenizer = AutoTokenizer.from_pretrained(MODEL)
tokenizer.pad_token = tokenizer.eos_token
model = AutoModelForCausalLM.from_pretrained(MODEL, torch_dtype=torch.bfloat16, device_map="auto")

# ---------- LoRA ----------
lora_cfg = LoraConfig(
    r=8, lora_alpha=16, lora_dropout=0.05, bias="none",
    target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                    "gate_proj", "up_proj", "down_proj"],
    task_type="CAUSAL_LM",
)
model = get_peft_model(model, lora_cfg)
model.print_trainable_parameters()

# ---------- SFT 前回答 ----------
@torch.no_grad()
def ask(prompt, max_new=64):
    msgs = [{"role": "user", "content": prompt}]
    text = tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    inputs = tokenizer(text, return_tensors="pt").to(model.device)
    out = model.generate(**inputs, max_new_tokens=max_new, do_sample=False,
                         pad_token_id=tokenizer.eos_token_id)
    return tokenizer.decode(out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True).strip()

print("\n=== SFT 前（基座不会回答问题，只会续写）===")
for q, _ in DATA[:3]:
    print(f"Q: {q}\nA: {ask(q)}\n")

# ---------- 训练数据：chat 模板 + label masking（prompt 部分 -100）----------
def tokenize_example(q, a):
    user_part = tokenizer.apply_chat_template(
        [{"role": "user", "content": q}], tokenize=False, add_generation_prompt=True)
    full = user_part + a + tokenizer.eos_token
    ids = tokenizer(full, return_tensors="pt")["input_ids"][0]
    user_len = len(tokenizer(user_part, return_tensors="pt")["input_ids"][0])
    labels = ids.clone()
    labels[:user_len] = -100          # 只对回答算 loss
    return ids, labels

def collate(examples):
    xs, ys = zip(*examples)
    max_len = max(len(x) for x in xs)
    pad_id = tokenizer.pad_token_id
    xb = torch.stack([F.pad(x, (0, max_len - len(x)), value=pad_id) for x in xs])
    yb = torch.stack([F.pad(y, (0, max_len - len(y)), value=-100) for y in ys])
    attn = (xb != pad_id).long()
    return xb.to(device), yb.to(device), attn.to(device)

examples = [tokenize_example(q, a) for q, a in DATA]
xb, yb, am = collate(examples)

# ---------- 训练（3 epoch，lr 2e-4）----------
opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=2e-4)
EPOCHS = 3
print("=== LoRA SFT 训练中 ===")
for epoch in range(1, EPOCHS + 1):
    model.train()
    opt.zero_grad()
    loss = model(input_ids=xb, attention_mask=am, labels=yb).loss
    loss.backward()
    opt.step()
    print(f"epoch {epoch}/{EPOCHS}  loss={loss.item():.4f}")

# ---------- SFT 后回答 ----------
print("\n=== SFT 后（学会了指令跟随）===")
for q, a in DATA:
    print(f"Q: {q}\nA: {ask(q)}\n  (参考答案: {a})")
