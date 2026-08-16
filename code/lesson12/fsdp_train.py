"""
第十二课练习：FSDP 多卡训练（集群 8×3090）
===========================================
用法（集群）:
  torchrun --nproc_per_node=8 fsdp_train.py --shard full --bf16
  torchrun --nproc_per_node=8 fsdp_train.py --shard no --bf16
  torchrun --nproc_per_node=4 fsdp_train.py --shard shard_grad --bf16
本地单卡（无 FSDP）:  python fsdp_train.py --shard no
"""
import os
import time
import argparse
import torch
import torch.nn as nn
import torch.distributed as dist
from torch.distributed.fsdp import FullyShardedDataParallel as FSDP
from torch.distributed.fsdp import ShardingStrategy, MixedPrecision


def rank():
    return int(os.environ.get("RANK", 0))

def world():
    return int(os.environ.get("WORLD_SIZE", 1))

def local_rank():
    return int(os.environ.get("LOCAL_RANK", 0))


def make_model(vocab=256, n_embd=512, n_layer=8, n_head=8, block_size=128):
    class MiniGPT(nn.Module):
        def __init__(self):
            super().__init__()
            self.tok = nn.Embedding(vocab, n_embd)
            self.pos = nn.Embedding(block_size, n_embd)
            layer = nn.TransformerEncoderLayer(d_model=n_embd, nhead=n_head,
                                               dim_feedforward=4 * n_embd,
                                               dropout=0.0, batch_first=True)
            self.blocks = nn.TransformerEncoder(layer, num_layers=n_layer)
            self.head = nn.Linear(n_embd, vocab)

        def forward(self, idx):
            B, T = idx.shape
            x = self.tok(idx) + self.pos(torch.arange(T, device=idx.device))
            return self.head(self.blocks(x))

    return MiniGPT()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--shard", choices=["full", "shard_grad", "no"], default="full")
    ap.add_argument("--bf16", action="store_true")
    ap.add_argument("--steps", type=int, default=300)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--block", type=int, default=128)
    args = ap.parse_args()

    r, w, lr_ = rank(), world(), local_rank()
    if w > 1:
        dist.init_process_group("nccl", rank=r, world_size=w)
        torch.cuda.set_device(lr_)
    device = torch.device(f"cuda:{lr_}" if w > 1 else ("cuda" if torch.cuda.is_available() else "cpu"))

    torch.manual_seed(0)
    model = make_model(block_size=args.block).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    if r == 0:
        print(f"模型参数: {n_params/1e6:.1f}M  设备: {device}")

    if w > 1:
        mp = None
        if args.bf16:
            mp = MixedPrecision(param_dtype=torch.bfloat16,
                                reduce_dtype=torch.bfloat16,
                                buffer_dtype=torch.bfloat16)
        shard_map = {"full": ShardingStrategy.FULL_SHARD,
                     "shard_grad": ShardingStrategy.SHARD_GRAD_OP,
                     "no": ShardingStrategy.NO_SHARD}
        model = FSDP(model, sharding_strategy=shard_map[args.shard],
                     mixed_precision=mp, device_id=lr_ if torch.cuda.is_available() else None)

    opt = torch.optim.AdamW(model.parameters(), lr=3e-4)
    lossf = nn.CrossEntropyLoss()

    def get_batch():
        x = torch.randint(0, 256, (args.batch, args.block)).to(device)
        y = torch.roll(x, -1, dims=1)
        return x, y

    t0 = time.time()
    for step in range(args.steps):
        xb, yb = get_batch()
        opt.zero_grad()
        loss = lossf(model(xb).view(-1, 256), yb.view(-1))
        loss.backward()
        opt.step()
        if r == 0 and step % 100 == 0:
            print(f"step {step:4d}  loss={loss.item():.4f}")
    dt = time.time() - t0
    tokens = args.steps * args.batch * args.block
    mem = torch.cuda.max_memory_allocated() / 1e9 if torch.cuda.is_available() else 0

    if r == 0:
        print(f"\nshard={args.shard}  bf16={args.bf16}  GPUs={w}")
        print(f"吞吐: {tokens/dt:.0f} tokens/s 整体 | {tokens/dt/w:.0f} tokens/s/GPU")
        print(f"峰值显存: {mem:.2f} GB/卡")
        print("提示: 小模型下各策略差异不大；FSDP 的显存收益要在 0.5B+ 模型上才明显（阶段 5）。")
    if w > 1:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
