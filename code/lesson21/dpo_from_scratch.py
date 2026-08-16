"""
第二十一课练习：手写 DPO —— 免 RM、免 PPO 的对齐
==================================================
SFT 一个 mini-GPT（古诗 A 语料）作为初始策略；
构造偏好对：(prompt, chosen=古诗A真实续写, rejected=古诗B随机续写)；
手写 DPO loss 直接优化策略（π_ref 冻结），观察偏好准确率与生成变化。
运行：python dpo_from_scratch.py   （GPU 1-2 分钟 / CPU 2-4 分钟）
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

torch.manual_seed(0)
device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"设备: {device}")

# ---------- 数据：两个语料（好=古诗A 风格，坏=古诗B 风格）----------
CORPUS_A = ("床前明月光疑是地上霜举头望明月低头思故乡"
            "白日依山尽黄河入海流欲穷千里目更上一层楼"
            "春眠不觉晓处处闻啼鸟夜来风雨声花落知多少")
CORPUS_B = ("慈母手中线游子身上衣临行密密缝意恐迟迟归"
            "离离原上草一岁一枯荣野火烧不尽春风吹又生"
            "锄禾日当午汗滴禾下土谁知盘中餐粒粒皆辛苦")

chars = sorted(set(CORPUS_A + CORPUS_B))
stoi = {c: i for i, c in enumerate(chars)}
itos = {i: c for c, i in stoi.items()}
V = len(chars)
print(f"词表大小: {V}")

# ---------- mini-GPT（同 L7）----------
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
    def __init__(self, vocab, n_layer=4, n_head=4, n_embd=128, block_size=32):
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
        return self.head(self.ln_f(x))

# ---------- 工具 ----------
def seq_logprob(model, ids):
    """整段序列的 log 概率（teacher forcing）"""
    x = torch.tensor([ids[:-1]], device=device)
    logits = model(x)[0]                                        # (T-1, V)
    labels = torch.tensor(ids[1:], device=device)
    lp = F.log_softmax(logits, dim=-1)
    return lp[torch.arange(len(ids) - 1, device=device), labels].sum()

def make_pairs(n):
    """构造偏好对：prompt=A 中 3 字片段，chosen=A 真实续写 6 字，rejected=B 随机 6 字"""
    pairs = []
    for _ in range(n):
        i = torch.randint(0, len(CORPUS_A) - 9, (1,)).item()
        p = [stoi[c] for c in CORPUS_A[i:i + 3]]
        yw = [stoi[c] for c in CORPUS_A[i + 3:i + 9]]
        j = torch.randint(0, len(CORPUS_B) - 6, (1,)).item()
        yl = [stoi[c] for c in CORPUS_B[j:j + 6]]
        pairs.append((p, yw, yl))
    return pairs

@torch.no_grad()
def generate(model, seed, length=15, temp=0.8):
    model.eval()
    ids = [stoi[c] for c in seed]
    for _ in range(length):
        x = torch.tensor([ids[-32:]], device=device)
        logits = model(x)[0, -1] / temp
        ids.append(torch.multinomial(F.softmax(logits, dim=-1), 1).item())
    return "".join(itos[i] for i in ids)

# ---------- 1. SFT：先在古诗 A 上训一个策略（模拟 SFT 模型）----------
print("\n=== 1. SFT 预训练（古诗 A）===")
policy = GPT(V).to(device)
dataA = torch.tensor([stoi[c] for c in CORPUS_A * 40], dtype=torch.long)
opt = torch.optim.AdamW(policy.parameters(), lr=3e-4)
lossf = nn.CrossEntropyLoss()
for step in range(600):
    ix = torch.randint(len(dataA) - 33, (16,))
    x = torch.stack([dataA[i:i + 32] for i in ix]).to(device)
    y = torch.stack([dataA[i + 1:i + 33] for i in ix]).to(device)
    opt.zero_grad()
    loss = lossf(policy(x).view(-1, V), y.view(-1))
    loss.backward()
    opt.step()
print(f"SFT loss={loss.item():.4f}")
print("SFT 生成:", generate(policy, "床前"))

# ---------- 2. 冻结参考模型 π_ref（=SFT 模型副本）----------
ref = GPT(V).to(device)
ref.load_state_dict(policy.state_dict())
for p in ref.parameters():
    p.requires_grad_(False)

# ---------- 3. DPO 训练 -----------
print("\n=== 2. DPO 训练（只优化 π，π_ref 冻结）===")
BETA = 0.1
opt2 = torch.optim.AdamW(policy.parameters(), lr=1e-3)
STEPS = 400

def dpo_loss(pairs):
    total = torch.tensor(0.0, device=device)
    for p, yw, yl in pairs:
        lw = seq_logprob(policy, p + yw) - seq_logprob(ref, p + yw)     # log π(yw)/π_ref(yw)
        ll = seq_logprob(policy, p + yl) - seq_logprob(ref, p + yl)     # log π(yl)/π_ref(yl)
        total = total + -F.logsigmoid(BETA * (lw - ll))                 # DPO loss
    return total / len(pairs)

for step in range(1, STEPS + 1):
    pairs = make_pairs(8)
    opt2.zero_grad()
    loss = dpo_loss(pairs)
    loss.backward()
    opt2.step()
    if step % 100 == 0:
        print(f"step {step:4d}/{STEPS}  DPO loss={loss.item():.4f}")

# ---------- 4. 评估：偏好准确率 + 生成 ----------
@torch.no_grad()
def pref_acc(model, n=100):
    correct = 0
    for p, yw, yl in make_pairs(n):
        lw = seq_logprob(model, p + yw) - seq_logprob(ref, p + yw)
        ll = seq_logprob(model, p + yl) - seq_logprob(ref, p + yl)
        correct += (lw > ll).item()
    return correct / n

print(f"\n偏好准确率（chosen 概率 > rejected 概率）: {pref_acc(policy):.2%}")
print("DPO 后生成:", generate(policy, "床前"))
print("DPO 后生成:", generate(policy, "春眠"))

print("""
理解：
  1) 没有任何奖励模型、没有任何在线采样——只靠静态偏好对，策略就被「拉向」好风格。
  2) π_ref 是 SFT 模型：DPO 学的是「相对 SFT 的偏移」，所以不会偏离语言能力太远。
  3) 这就是 LLaMA/Qwen 对齐的实际做法。
""")
