"""
第十五课：预训练实战脚本（0.3B / FSDP 8 卡）
============================================
用法：
  冒烟测试（本地 1 卡，验证链路通不通）:
      python pretrain.py --smoke --steps 300 --batch 16 --save_every 150

  正式训练（集群 8 卡）:
      torchrun --nproc_per_node=8 pretrain.py \
          --data data_tokens.bin --vocab_size 16000 --size 0.3B \
          --steps 100000 --batch 8 --block 2048 --accum 8 \
          --lr 3e-4 --warmup 2000 --save_every 5000 --eval_every 1000

  续训: 加 --resume ckpt/step5000.pt

数据准备（L14）: 清洗语料 → sentencepiece 训练 → tokenize → 存 uint16 bin：
    import numpy as np, sentencepiece as spm
    sp = spm.SentencePieceProcessor(model_file="mytokenizer.model")
    ids = sp.encode(open("corpus.txt", encoding="utf-8").read(), out_type=int)
    np.array(ids, dtype=np.uint16).tofile("data_tokens.bin")
"""
import argparse
import json
import math
import os
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.distributed as dist
from torch.distributed.fsdp import FullyShardedDataParallel as FSDP
from torch.distributed.fsdp import ShardingStrategy, MixedPrecision
from torch.distributed.algorithms._checkpoint.checkpoint_wrapper import (
    checkpoint_wrapper, CheckpointImpl)

POEMS = ("床前明月光疑是地上霜举头望明月低头思故乡"
         "白日依山尽黄河入海流欲穷千里目更上一层楼"
         "春眠不觉晓处处闻啼鸟夜来风雨声花落知多少"
         "千山鸟飞绝万径人踪灭孤舟蓑笠翁独钓寒江雪"
         "红豆生南国春来发几枝愿君多采撷此物最相思")

MODEL_SIZES = {
    "smoke": dict(n_layer=4, n_head=4, n_embd=128, block_size=64),
    "0.1B":  dict(n_layer=12, n_head=12, n_embd=768, block_size=2048),
    "0.3B":  dict(n_layer=24, n_head=16, n_embd=1024, block_size=2048),
}

# ---------------- 模型（与 L7/L8 一致的 GPT；进阶可用 RoPE，见 L8） ----------------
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
    def __init__(self, vocab, n_layer, n_head, n_embd, block_size):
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

def smoke_data():
    """冒烟测试用的字符级古诗数据（L7 同款），保证 loss 真的会下降"""
    text = POEMS * 40
    chars = sorted(set(text))
    stoi = {c: i for i, c in enumerate(chars)}
    data = np.array([stoi[c] for c in text], dtype=np.uint16)
    return data, len(chars), stoi

# ---------------- 工具 ----------------
def rank0():
    return int(os.environ.get("RANK", 0)) == 0

def world_size():
    return int(os.environ.get("WORLD_SIZE", 1))

def local_rank():
    return int(os.environ.get("LOCAL_RANK", 0))

def load_data(args):
    if args.smoke:
        data, V, _ = smoke_data()
        return data, V
    mm = np.memmap(args.data, dtype=np.uint16, mode="r")
    if len(mm) == 0:
        raise RuntimeError(f"数据文件为空: {args.data}")
    return mm, args.vocab_size

def get_batch(data, batch, block, device):
    n = len(data) - block - 1
    ix = np.random.randint(0, n, size=batch)
    x = np.stack([data[i:i + block] for i in ix]).astype(np.int64)
    y = np.stack([data[i + 1:i + 1 + block] for i in ix]).astype(np.int64)
    return torch.from_numpy(x).to(device), torch.from_numpy(y).to(device)

def lr_at(step, lr, warmup, total, min_lr_ratio=0.1):
    if step < warmup:
        return lr * (step + 1) / max(warmup, 1)
    t = (step - warmup) / max(1, total - warmup)
    min_lr = lr * min_lr_ratio
    return min_lr + 0.5 * (lr - min_lr) * (1 + math.cos(math.pi * t))

@torch.no_grad()
def eval_ppl(model, data, block, V, device):
    """取 5 个随机 block 算平均 PPL（训练监控用；正式评估见 L16）"""
    model.eval()
    n = len(data) - block - 1
    losses = []
    for _ in range(5):
        i = np.random.randint(0, n)
        x = torch.from_numpy(data[i:i + block].astype(np.int64)).unsqueeze(0).to(device)
        y = torch.from_numpy(data[i + 1:i + 1 + block].astype(np.int64)).unsqueeze(0).to(device)
        logits = model(x)
        loss = F.cross_entropy(logits[0].reshape(-1, V), y[0].reshape(-1))
        losses.append(loss.item())
    model.train()
    return math.exp(sum(losses) / len(losses))

# ---------------- 主流程 ----------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--size", default="0.3B")
    ap.add_argument("--data", default="data_tokens.bin")
    ap.add_argument("--vocab_size", type=int, default=16000)
    ap.add_argument("--steps", type=int, default=100000)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--block", type=int, default=0, help="0=用 size 默认")
    ap.add_argument("--accum", type=int, default=1, help="梯度累积步数")
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--warmup", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--save_every", type=int, default=5000)
    ap.add_argument("--eval_every", type=int, default=1000)
    ap.add_argument("--log_every", type=int, default=50)
    ap.add_argument("--ckpt_dir", default="ckpt")
    ap.add_argument("--resume", default=None)
    ap.add_argument("--no_ckpt", action="store_true", help="关闭 activation checkpointing")
    args = ap.parse_args()

    w, lr_ = world_size(), local_rank()
    use_fsdp = w > 1
    if use_fsdp:
        dist.init_process_group("nccl")
        torch.cuda.set_device(lr_)
    device = torch.device(f"cuda:{lr_}" if use_fsdp else ("cuda" if torch.cuda.is_available() else "cpu"))

    np.random.seed(args.seed + lr_)
    torch.manual_seed(args.seed)

    # 数据
    data, V = load_data(args)
    size = "smoke" if args.smoke else args.size
    cfg = dict(MODEL_SIZES[size])
    if args.block:
        cfg["block_size"] = args.block
    block = cfg["block_size"]

    # 模型（CPU 构建；FSDP 负责搬到 GPU 并分片）
    model = GPT(V, **cfg)
    if use_fsdp:
        mp = MixedPrecision(param_dtype=torch.bfloat16, reduce_dtype=torch.bfloat16,
                            buffer_dtype=torch.bfloat16)
        if not args.no_ckpt:
            for i in range(len(model.blocks)):
                model.blocks[i] = checkpoint_wrapper(model.blocks[i],
                                                     checkpoint_impl=CheckpointImpl.NO_REENTRANT)
        for i in range(len(model.blocks)):
            model.blocks[i] = FSDP(model.blocks[i], sharding_strategy=ShardingStrategy.FULL_SHARD,
                                   mixed_precision=mp, device_id=lr_)
        model = FSDP(model, sharding_strategy=ShardingStrategy.FULL_SHARD,
                     mixed_precision=mp, device_id=lr_)
    else:
        model.to(device)

    n_params = sum(p.numel() for p in model.parameters())
    if rank0():
        print(f"[config] size={size} vocab={V} params={n_params/1e6:.1f}M "
              f"block={block} GPUs={w} global_batch={args.batch * args.accum * w} tokens")

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, betas=(0.9, 0.95), weight_decay=0.1)
    lossf = nn.CrossEntropyLoss()
    start_step = 0
    if args.resume and os.path.exists(args.resume):
        ckpt = torch.load(args.resume, map_location="cpu", weights_only=False)
        model.load_state_dict(ckpt["model"])
        opt.load_state_dict(ckpt["opt"])
        start_step = ckpt["step"]
        if rank0():
            print(f"[resume] from step {start_step}")

    os.makedirs(args.ckpt_dir, exist_ok=True)
    if rank0():
        with open(os.path.join(args.ckpt_dir, "config.json"), "w") as f:
            json.dump({**vars(args), "vocab": V}, f, indent=2, ensure_ascii=False)

    # ---------- 训练 ----------
    step = start_step
    t_last = time.time()
    opt.zero_grad()
    while step < args.steps:
        model.train()
        for _ in range(args.accum):
            xb, yb = get_batch(data, args.batch, block, device)
            loss = lossf(model(xb).view(-1, V), yb.view(-1)) / args.accum
            loss.backward()
        for g in opt.param_groups:
            g["lr"] = lr_at(step, args.lr, args.warmup, args.steps)
        gn = model.clip_grad_norm_(1.0) if use_fsdp else \
             torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        opt.zero_grad()
        step += 1

        if rank0() and step % args.log_every == 0:
            dt = time.time() - t_last
            tps = args.log_every * args.batch * args.accum * w * block / max(dt, 1e-9)
            mem = torch.cuda.max_memory_allocated() / 1e9 if torch.cuda.is_available() else 0
            print(f"step {step}/{args.steps}  loss={loss.item() * args.accum:.4f}  "
                  f"lr={opt.param_groups[0]['lr']:.2e}  grad_norm={float(gn):.3f}  "
                  f"tok/s={tps:.0f}  mem={mem:.1f}GB")
            t_last = time.time()

        # 注意: FSDP 前向是全体 rank 的集体操作，eval 必须所有 rank 一起跑
        if step % args.eval_every == 0:
            ppl = eval_ppl(model, data, block, V, device)
            if rank0():
                print(f"  [eval] step {step}  PPL={ppl:.2f}")

        if step % args.save_every == 0 or step == args.steps:
            sd = model.state_dict()          # FSDP 下是全体 rank 的集体操作
            if rank0():
                torch.save({"model": sd, "opt": opt.state_dict(), "step": step, "cfg": cfg},
                           os.path.join(args.ckpt_dir, f"step{step}.pt"))
                print(f"[save] {args.ckpt_dir}/step{step}.pt")

    if use_fsdp:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
