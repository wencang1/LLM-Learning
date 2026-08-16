"""
第十一课练习：DDP 分布式训练
============================
单卡:   python ddp_demo.py
多卡:   torchrun --nproc_per_node=2 ddp_demo.py    （集群用 2/4/8 卡）
观察:   多卡 loss 曲线与单卡一致；整体吞吐≈卡数倍；每卡显存不省（全量模型每卡一份）
"""
import os
import time
import argparse
import torch
import torch.nn as nn
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=800)
    ap.add_argument("--batch", type=int, default=32)
    args = ap.parse_args()

    rank = int(os.environ.get("RANK", 0))
    world = int(os.environ.get("WORLD_SIZE", 1))
    lrank = int(os.environ.get("LOCAL_RANK", 0))
    if world > 1:
        dist.init_process_group("nccl", rank=rank, world_size=world)
        torch.cuda.set_device(lrank)
    device = torch.device(f"cuda:{lrank}" if world > 1 else ("cuda" if torch.cuda.is_available() else "cpu"))

    # ---------- 语料（同 L7 五首诗）----------
    text = ("床前明月光疑是地上霜举头望明月低头思故乡"
            "白日依山尽黄河入海流欲穷千里目更上一层楼"
            "春眠不觉晓处处闻啼鸟夜来风雨声花落知多少"
            "千山鸟飞绝万径人踪灭孤舟蓑笠翁独钓寒江雪"
            "红豆生南国春来发几枝愿君多采撷此物最相思") * 20
    chars = sorted(set(text))
    stoi = {c: i for i, c in enumerate(chars)}
    V = len(chars)
    data = torch.tensor([stoi[c] for c in text], dtype=torch.long)

    # ---------- 迷你 GPT（简化实现，够演示 DDP）----------
    class MiniGPT(nn.Module):
        def __init__(self):
            super().__init__()
            self.tok = nn.Embedding(V, 128)
            self.pos = nn.Embedding(64, 128)
            layer = nn.TransformerEncoderLayer(d_model=128, nhead=4, dim_feedforward=512,
                                               dropout=0.0, batch_first=True)
            self.blocks = nn.TransformerEncoder(layer, num_layers=4)
            self.head = nn.Linear(128, V)

        def forward(self, idx):
            B, T = idx.shape
            x = self.tok(idx) + self.pos(torch.arange(T, device=idx.device))
            return self.head(self.blocks(x))

    torch.manual_seed(0)
    model = MiniGPT().to(device)
    if world > 1:
        model = DDP(model, device_ids=[lrank] if device.type == "cuda" else None)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-4)
    lossf = nn.CrossEntropyLoss()

    def get_batch():
        ix = torch.randint(len(data) - 64, (args.batch,))
        x = torch.stack([data[i:i + 64] for i in ix]).to(device)
        y = torch.stack([data[i + 1:i + 65] for i in ix]).to(device)
        return x, y

    t0 = time.time()
    for step in range(args.steps):
        xb, yb = get_batch()
        opt.zero_grad()
        loss = lossf(model(xb).view(-1, V), yb.view(-1))
        loss.backward()
        opt.step()
        if rank == 0 and step % 100 == 0:
            print(f"step {step:4d}  loss={loss.item():.4f}")
    dt = time.time() - t0
    tokens = args.steps * args.batch * 64

    if rank == 0:
        print(f"\nGPU={world}  整体吞吐 {tokens/dt:.0f} tokens/s | 每卡 {tokens/dt/world:.0f} tokens/s/GPU")
        print("预期: DDP 不省显存（每卡都有完整模型）；吞吐≈线性扩展（模型够大、通信占比低时）")
    if world > 1:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
