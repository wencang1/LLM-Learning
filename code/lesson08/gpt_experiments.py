"""
第八课练习 A：Transformer 实验课
=================================
1) 对比「可学习 vs 正弦」位置编码的训练曲线
2) 训练后可视化 attention 权重热力图（看模型学到了什么关注模式）
运行：python gpt_experiments.py   （GPU 约 1 分钟 / CPU 2-3 分钟）
"""
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

torch.manual_seed(0)
device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"设备: {device}")

# ---------- 数据（同 L7）----------
text = """床前明月光疑是地上霜举头望明月低头思故乡
白日依山尽黄河入海流欲穷千里目更上一层楼
春眠不觉晓处处闻啼鸟夜来风雨声花落知多少
千山鸟飞绝万径人踪灭孤舟蓑笠翁独钓寒江雪
红豆生南国春来发几枝愿君多采撷此物最相思""".replace("\n", "") * 5
chars = sorted(set(text))
stoi = {c: i for i, c in enumerate(chars)}
itos = {i: c for c, i in stoi.items()}
V = len(chars)
data = torch.tensor([stoi[c] for c in text], dtype=torch.long)

# ---------- 正弦位置编码（《Attention Is All You Need》原版公式）----------
def sinusoidal_pe(block_size, n_embd):
    pe = torch.zeros(block_size, n_embd)
    pos = torch.arange(block_size).unsqueeze(1).float()
    div = torch.exp(torch.arange(0, n_embd, 2).float() * (-np.log(10000.0) / n_embd))
    pe[:, 0::2] = torch.sin(pos * div)
    pe[:, 1::2] = torch.cos(pos * div)
    return pe

# ---------- GPT（同 L7，加位置编码开关；forward 时记录注意力权重）----------
class CausalSelfAttention(nn.Module):
    def __init__(self, n_embd, n_head, block_size):
        super().__init__()
        self.n_head = n_head
        self.c_attn = nn.Linear(n_embd, 3 * n_embd)
        self.c_proj = nn.Linear(n_embd, n_embd)
        self.register_buffer("mask", torch.tril(torch.ones(block_size, block_size)).view(1, 1, block_size, block_size))

    def forward(self, x):
        B, T, C = x.shape
        q, k, v = self.c_attn(x).chunk(3, dim=2)
        h, dh = self.n_head, C // self.n_head
        q = q.view(B, T, h, dh).transpose(1, 2)
        k = k.view(B, T, h, dh).transpose(1, 2)
        v = v.view(B, T, h, dh).transpose(1, 2)
        att = (q @ k.transpose(-2, -1)) / (dh ** 0.5)
        att = att.masked_fill(self.mask[:, :, :T, :T] == 0, float("-inf"))
        att = F.softmax(att, dim=-1)
        self.last_att = att.detach()     # 记录，供可视化 (B,h,T,T)
        return self.c_proj((att @ v).transpose(1, 2).contiguous().view(B, T, C))

class Block(nn.Module):
    def __init__(self, n_embd, n_head, block_size):
        super().__init__()
        self.ln1 = nn.LayerNorm(n_embd)
        self.attn = CausalSelfAttention(n_embd, n_head, block_size)
        self.ln2 = nn.LayerNorm(n_embd)
        self.ffn = nn.Sequential(nn.Linear(n_embd, 4 * n_embd), nn.GELU(), nn.Linear(4 * n_embd, n_embd))

    def forward(self, x):
        x = x + self.attn(self.ln1(x))
        return x + self.ffn(self.ln2(x))

class GPT(nn.Module):
    def __init__(self, vocab, n_layer=4, n_head=4, n_embd=128, block_size=64, pos_type="learned"):
        super().__init__()
        self.block_size = block_size
        self.pos_type = pos_type
        self.tok_emb = nn.Embedding(vocab, n_embd)
        if pos_type == "learned":
            self.pos_emb = nn.Embedding(block_size, n_embd)
        elif pos_type == "sinusoidal":
            self.register_buffer("pos_emb", sinusoidal_pe(block_size, n_embd))
        else:
            raise ValueError(pos_type)
        self.blocks = nn.ModuleList([Block(n_embd, n_head, block_size) for _ in range(n_layer)])
        self.ln_f = nn.LayerNorm(n_embd)
        self.head = nn.Linear(n_embd, vocab, bias=False)

    def forward(self, idx):
        B, T = idx.shape
        if self.pos_type == "learned":
            pe = self.pos_emb(torch.arange(T, device=idx.device))
        else:
            pe = self.pos_emb[:T]
        x = self.tok_emb(idx) + pe
        for blk in self.blocks:
            x = blk(x)
        return self.head(self.ln_f(x))

# ---------- 训练并记录 loss ----------
BS, BLK = 32, 64

def train(pos_type, steps=1200, lr=3e-4):
    model = GPT(V, pos_type=pos_type).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr)
    lossf = nn.CrossEntropyLoss()
    losses = []
    for step in range(steps):
        model.train()
        ix = torch.randint(len(data) - BLK, (BS,))
        x = torch.stack([data[i:i + BLK] for i in ix]).to(device)
        y = torch.stack([data[i + 1:i + 1 + BLK] for i in ix]).to(device)
        opt.zero_grad()
        loss = lossf(model(x).view(-1, V), y.view(-1))
        loss.backward()
        opt.step()
        if step % 50 == 0:
            losses.append((step, loss.item()))
    return model, losses

print("训练「可学习位置编码」模型...")
m_learned, lr_learned = train("learned")
print("训练「正弦位置编码」模型...")
m_sin, lr_sin = train("sinusoidal")

# ---------- loss 曲线对比 ----------
try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.figure(figsize=(8, 5))
    for curve, name in [(lr_learned, "learned"), (lr_sin, "sinusoidal")]:
        s, v = zip(*curve)
        plt.plot(s, v, label=name)
    plt.xlabel("step"); plt.ylabel("loss")
    plt.legend(); plt.grid(alpha=0.3)
    plt.title("Positional encoding comparison")
    plt.savefig("pos_enc_compare.png", dpi=120)
    print("loss 对比图已保存: pos_enc_compare.png")
except Exception as e:
    print("(绘图跳过:", e, ")")

# ---------- 生成对比 ----------
@torch.no_grad()
def generate(model, seed="床前", length=40, temp=0.8):
    model.eval()
    ids = [stoi[c] for c in seed]
    for _ in range(length):
        x = torch.tensor([ids[-BLK:]], device=device)
        logits = model(x)[0, -1] / temp
        ids.append(torch.multinomial(F.softmax(logits, dim=-1), 1).item())
    return "".join(itos[i] for i in ids)

print("\n可学习位置编码:", generate(m_learned))
print("正弦位置编码:  ", generate(m_sin))

# ---------- Attention 可视化（块 0，每个头一张热力图）----------
@torch.no_grad()
def viz_attention(model, seed="床前明月光"):
    model.eval()
    ids = torch.tensor([[stoi[c] for c in seed]], device=device)
    model(ids)
    att = model.blocks[0].attn.last_att[0]      # (h, T, T)
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, axes = plt.subplots(1, att.size(0), figsize=(4 * att.size(0), 4))
        for h in range(att.size(0)):
            ax = axes[h] if att.size(0) > 1 else axes
            ax.imshow(att[h].cpu(), cmap="Blues")
            ax.set_title(f"head {h}")
            ax.set_xticks(range(len(seed))); ax.set_yticks(range(len(seed)))
            ax.set_xticklabels(list(seed)); ax.set_yticklabels(list(seed))
        plt.suptitle("Block 0 attention (query row -> key col)")
        plt.tight_layout()
        plt.savefig("attention_viz.png", dpi=120)
        print("\nattention 可视化已保存: attention_viz.png")
    except Exception as e:
        print("(可视化跳过:", e, ")")

viz_attention(m_learned)

print("""
观察提示：
  1) 两种位置编码的 loss 曲线差异（可学习通常略好或相当，因为数据驱动）。
  2) 注意力热力图：不同 head 的关注模式不同（有的强关注最近邻，有的更分散）——
     这就是「多头各有分工」的直接证据。
  3) 生成文本：模型是在「背诗」——注意训练数据只有 100 字 ×5 遍。
""")
