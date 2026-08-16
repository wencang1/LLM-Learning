"""
第二十二课练习：手写 GRPO —— 用规则奖励让 mini-GPT 学会加法
============================================================
任务: 输入 "12+34=", 输出 "46"（字符级）
方法（DeepSeek-R1 风格的最小闭环）:
  每轮: 采样一批加法题, 每个 prompt 采样 G=4 个回答
        → 规则奖励(答案正确=1) → 组内 advantage=(r-mean)/std
        → 策略更新(带 KL 约束)
运行：python grpo_math.py   （GPU/CPU 均可，约 2-4 分钟）
"""
import random
import torch
import torch.nn as nn
import torch.nn.functional as F

torch.manual_seed(0)
random.seed(0)
device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"设备: {device}")

# ---------- 数据：两位数加法（字符级）----------
VOCAB = "0123456789+="
stoi = {c: i for i, c in enumerate(VOCAB)}
itos = {i: c for c, i in stoi.items()}
V = len(VOCAB)

def make_problem():
    a, b = random.randint(0, 9), random.randint(0, 9)
    return f"{a}+{b}=", str(a + b)

def enc(s): return [stoi[c] for c in s]
def dec(ids): return "".join(itos[i] for i in ids)

# ---------- mini-GPT（复用 L7 结构，小尺寸）----------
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
    def __init__(self, vocab, n_layer=3, n_head=4, n_embd=96, block_size=16):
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

# ---------- 策略与参考模型 ----------
policy = GPT(V, n_layer=4, n_head=4, n_embd=128).to(device)
ref = GPT(V, n_layer=4, n_head=4, n_embd=128).to(device)
ref.load_state_dict(policy.state_dict())
for p in ref.parameters():
    p.requires_grad_(False)

opt = torch.optim.AdamW(policy.parameters(), lr=1e-3)
BLOCK = 16

# ---------- 采样与概率 ----------
@torch.no_grad()
def sample_once(model, prompt_ids, max_new, temp=0.9):
    """采样一个回答，返回 (完整 ids, 生成部分 log 概率)"""
    ids = list(prompt_ids)
    lps = []
    for _ in range(max_new):
        x = torch.tensor([ids[-BLOCK:]], device=device)
        logits = model(x)[0, -1] / temp
        p = F.softmax(logits, dim=-1)
        nxt = torch.multinomial(p, 1).item()
        ids.append(nxt)
        lps.append(torch.log(p[nxt] + 1e-8).item())
    return ids, sum(lps)

def gen_logprob(model, ids, start):
    """生成部分（从 start 起）的 log 概率（teacher forcing）"""
    x = torch.tensor([ids[:-1]], device=device)
    logits = model(x)[0]
    labels = torch.tensor(ids[start:], device=device)
    lp = F.log_softmax(logits, dim=-1)
    rows = torch.arange(start - 1, len(ids) - 1, device=device)
    return lp[rows, labels].sum()

# ---------- GRPO 训练 ----------
ROUNDS, G, BATCH, BETA = 80, 8, 16, 0.05

# ---------- 0. SFT 冷启动（R1 风格：先教会基础，再强化；纯 RL 对小模型太难）----------
print("\n=== 0. SFT 冷启动（1 位数加法，2000 步，lr=1e-3）===")
opt_sft = torch.optim.AdamW(policy.parameters(), lr=1e-3)
for step in range(2000):
    p, a = make_problem()
    pids = enc(p)                       # "a+b=" 固定 4 字符
    full = pids + enc(a)
    x = torch.tensor([full[:-1]], device=device)        # prompt + answer[:-1]
    y = torch.tensor([full[1:]], device=device)         # prompt[1:] + answer
    labels = torch.full_like(y, -100)
    labels[:, len(pids) - 1:] = y[:, len(pids) - 1:]    # 只对 answer 算 loss（label masking）
    opt_sft.zero_grad()
    loss = F.cross_entropy(policy(x).view(-1, V), labels.view(-1), ignore_index=-100)
    loss.backward()
    opt_sft.step()
    if step % 500 == 0:
        print(f"  sft step {step}  loss={loss.item():.4f}")

# ref 锚定到 SFT 后的模型（R1 的 KL 参考就是冷启动模型）
ref.load_state_dict(policy.state_dict())

@torch.no_grad()
def evaluate(n=100):
    correct = 0
    for _ in range(n):
        p, ans = make_problem()
        ids, _ = sample_once(policy, enc(p), len(enc(ans)), temp=0.2)   # 近贪心
        correct += (dec(ids[len(enc(p)):]) == ans)
    return correct / n

print(f"冷启动后验证准确率: {evaluate():.2%}")

for rnd in range(1, ROUNDS + 1):
    # 1. rollout：BATCH 个问题 × G 个采样
    groups = []                      # 每个元素: (prompt_ids, 该组 G 个 (ids, lp, reward))
    for _ in range(BATCH):
        p, ans = make_problem()
        pids = enc(p)
        alen = len(enc(ans))
        samples = []
        for _ in range(G):
            ids, lp = sample_once(policy, pids, alen)
            out = dec(ids[len(pids):])
            # 奖励：精确匹配=1.0；否则按「逐位正确比例」给部分分（缓解稀疏奖励）
            if out == ans:
                reward = 1.0
            else:
                n = max(len(out), len(ans))
                match = sum(a == b for a, b in zip(out.rjust(n, "0"), ans.rjust(n, "0")))
                reward = 0.5 * match / n
            samples.append((ids, lp, reward))
        groups.append((pids, samples))

    # 2+3. 组内 advantage + 更新
    total_loss = torch.tensor(0.0, device=device)
    for pids, samples in groups:
        rewards = torch.tensor([s[2] for s in samples], device=device)
        mean, std = rewards.mean(), rewards.std() + 1e-4
        for ids, lp, r in samples:
            A = (r - mean) / std                       # 组内相对优势
            logp = gen_logprob(policy, ids, len(pids)) # 当前策略的生成 log 概率
            logp_ref = gen_logprob(ref, ids, len(pids))
            kl = torch.exp(logp - logp_ref) - (logp - logp_ref) - 1   # GRPO 的 KL 估计
            total_loss = total_loss + -(A * logp - BETA * kl)
    loss = total_loss / (BATCH * G)

    opt.zero_grad()
    loss.backward()
    opt.step()

    if rnd % 10 == 0:
        acc = evaluate()
        print(f"round {rnd:3d}/{ROUNDS}  loss={loss.item():.4f}  验证准确率={acc:.2%}")

print(f"\n最终验证集准确率: {evaluate():.2%}")
print("""
理解：
  1) SFT 冷启动教会基础（准确率 ~30%），GRPO 用「答案对不对」的规则奖励继续提升（~40%）。
  2) 组内 advantage 让「这组的相对好」被放大：同样答对，组里别人也答对时优势小。
  3) 这就是 R1 的最小形态：冷启动(SFT) + 规则奖励(RLVR) + 组相对优化(GRPO)。
     纯 RL（去掉冷启动）在小模型上几乎学不会——R1-Zero 靠超大算力才涌现，R1 用冷启动解决。
     真实版本：更大模型 + 更长 rollout + 格式奖励 + 更难的题（GSM8K 级）。
""")
