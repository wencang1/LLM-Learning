"""
第七课练习：从零实现 mini-GPT（PyTorch，不调 nn.Transformer）
=============================================================
训练一个会写古诗的字符级 GPT。
运行：python minigpt.py    （GPU 几十秒；CPU 约 1-2 分钟）
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

torch.manual_seed(0)
device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"设备: {device}")

# ---------- 1. 数据：五首唐诗（公共领域），字符级 ----------
text = """床前明月光疑是地上霜举头望明月低头思故乡
白日依山尽黄河入海流欲穷千里目更上一层楼
春眠不觉晓处处闻啼鸟夜来风雨声花落知多少
千山鸟飞绝万径人踪灭孤舟蓑笠翁独钓寒江雪
红豆生南国春来发几枝愿君多采撷此物最相思"""
text = text.replace("\n", "") * 5

chars = sorted(set(text))
stoi = {c: i for i, c in enumerate(chars)}
itos = {i: c for c, i in stoi.items()}
V = len(chars)
data = torch.tensor([stoi[c] for c in text], dtype=torch.long)
print(f"字符表: {V} 个, 训练字符: {len(data)} 个")

# ---------- 2. 模型：GPT ----------
class CausalSelfAttention(nn.Module):
    def __init__(self, n_embd, n_head, block_size):
        super().__init__()
        self.n_head = n_head
        self.c_attn = nn.Linear(n_embd, 3 * n_embd)      # Q/K/V 一次算
        self.c_proj = nn.Linear(n_embd, n_embd)
        self.register_buffer("mask", torch.tril(torch.ones(block_size, block_size))
                             .view(1, 1, block_size, block_size))

    def forward(self, x):
        B, T, C = x.shape
        q, k, v = self.c_attn(x).chunk(3, dim=2)         # (B,T,C) 各一份
        h, dh = self.n_head, C // self.n_head
        q = q.view(B, T, h, dh).transpose(1, 2)          # (B,h,T,dh)
        k = k.view(B, T, h, dh).transpose(1, 2)
        v = v.view(B, T, h, dh).transpose(1, 2)
        att = (q @ k.transpose(-2, -1)) / (dh ** 0.5)    # 缩放点积 (L6)
        att = att.masked_fill(self.mask[:, :, :T, :T] == 0, float("-inf"))
        att = F.softmax(att, dim=-1)
        y = att @ v                                      # (B,h,T,dh)
        y = y.transpose(1, 2).contiguous().view(B, T, C)
        return self.c_proj(y)

class Block(nn.Module):
    def __init__(self, n_embd, n_head, block_size):
        super().__init__()
        self.ln1 = nn.LayerNorm(n_embd)
        self.attn = CausalSelfAttention(n_embd, n_head, block_size)
        self.ln2 = nn.LayerNorm(n_embd)
        self.ffn = nn.Sequential(
            nn.Linear(n_embd, 4 * n_embd), nn.GELU(),
            nn.Linear(4 * n_embd, n_embd),
        )

    def forward(self, x):
        x = x + self.attn(self.ln1(x))   # pre-norm + 残差
        x = x + self.ffn(self.ln2(x))
        return x

class GPT(nn.Module):
    def __init__(self, vocab, n_layer=4, n_head=4, n_embd=128, block_size=64):
        super().__init__()
        self.block_size = block_size
        self.tok_emb = nn.Embedding(vocab, n_embd)
        self.pos_emb = nn.Embedding(block_size, n_embd)
        self.blocks = nn.ModuleList([Block(n_embd, n_head, block_size) for _ in range(n_layer)])
        self.ln_f = nn.LayerNorm(n_embd)
        self.head = nn.Linear(n_embd, vocab, bias=False)

    def forward(self, idx):
        B, T = idx.shape
        x = self.tok_emb(idx) + self.pos_emb(torch.arange(T, device=idx.device))
        for blk in self.blocks:
            x = blk(x)
        return self.head(self.ln_f(x))   # (B,T,V)

block_size, batch_size = 64, 32
model = GPT(V, n_layer=4, n_head=4, n_embd=128, block_size=block_size).to(device)
n_params = sum(p.numel() for p in model.parameters())
print(f"模型参数量: {n_params/1e6:.2f}M   (公式估算 12·n_layer·d²≈0.79M，加上 embedding 接近)")

# ---------- 3. 训练 ----------
def get_batch():
    ix = torch.randint(len(data) - block_size, (batch_size,))
    x = torch.stack([data[i:i + block_size] for i in ix]).to(device)
    y = torch.stack([data[i + 1:i + 1 + block_size] for i in ix]).to(device)
    return x, y

opt = torch.optim.AdamW(model.parameters(), lr=3e-4)
lossf = nn.CrossEntropyLoss()
STEPS = 2000
print(f"\n初始 loss 约为 ln({V})={__import__('math').log(V):.2f}（纯随机猜测）\n")

for step in range(1, STEPS + 1):
    model.train()
    xb, yb = get_batch()
    opt.zero_grad()
    logits = model(xb)
    loss = lossf(logits.view(-1, V), yb.view(-1))
    loss.backward()
    opt.step()
    if step % 200 == 0:
        print(f"step {step:5d}/{STEPS}  loss={loss.item():.4f}")

# ---------- 4. 生成 ----------
@torch.no_grad()
def generate(seed="床前", length=40, temp=0.8, top_k=0):
    model.eval()
    ids = [stoi[c] for c in seed]
    for _ in range(length):
        x = torch.tensor([ids[-block_size:]], device=device)
        logits = model(x)[0, -1] / temp
        if top_k:
            v, _ = torch.topk(logits, top_k)
            logits[logits < v[-1]] = -float("inf")
        probs = F.softmax(logits, dim=-1)
        ids.append(torch.multinomial(probs, 1).item())
    return "".join(itos[i] for i in ids)

for temp in [0.5, 0.8, 1.2]:
    print(f"\n--- temperature={temp} ---")
    print(generate("床前", length=40))
print("\n试试其他开头: generate('春眠')、generate('白日')")
