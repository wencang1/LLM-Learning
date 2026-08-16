"""
第十六课练习 A：评估预训练模型（PPL + 生成样例）
=================================================
用法:
  冒烟模型（字符级古诗）:
      python eval_model.py --checkpoint ../lesson15/ckpt/step300.pt --smoke
  正式模型（0.3B，需要 L14 的 tokenizer）:
      python eval_model.py --checkpoint ckpt/step100000.pt \
          --tokenizer ../lesson14/mytokenizer.model --vocab_size 16000
"""
import argparse
import json
import math
import os
import sys

import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "lesson15"))
from pretrain import GPT, MODEL_SIZES, smoke_data  # noqa: E402


def load_model(path, smoke=False, vocab_size=16000, tokenizer=None):
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    cfg = ckpt.get("cfg", {})
    if smoke:
        data, V, stoi = smoke_data()
        itos = {i: c for c, i in stoi.items()}
        enc = lambda t: [stoi.get(c, 0) for c in t]
        dec = lambda ids: "".join(itos[i] for i in ids)
    else:
        V = vocab_size
        if tokenizer:
            import sentencepiece as spm
            sp = spm.SentencePieceProcessor(model_file=tokenizer)
            enc, dec = sp.encode, sp.decode
        else:
            raise ValueError("正式模型评估需要 --tokenizer（L14 训练出的 .model）")
    size = "smoke" if smoke else cfg.get("size", "0.3B")
    model = GPT(V, **MODEL_SIZES[size])
    model.load_state_dict(ckpt["model"])
    model.eval()
    return model, ckpt.get("step", 0), enc, dec


@torch.no_grad()
def compute_ppl(model, enc, texts, block, device):
    total_loss, total_tokens = 0.0, 0
    for t in texts:
        ids = enc(t)
        for i in range(0, len(ids) - 1, block):
            n_avail = len(ids) - 1 - i                      # 可配对预测的数量
            if n_avail < 1:
                continue
            n = min(block, n_avail)
            x = torch.tensor(ids[i:i + n], dtype=torch.long).unsqueeze(0).to(device)
            y = torch.tensor(ids[i + 1:i + 1 + n], dtype=torch.long).unsqueeze(0).to(device)
            logits = model(x)
            loss = F.cross_entropy(logits[0].reshape(-1, logits.size(-1)), y[0].reshape(-1))
            total_loss += loss.item() * n
            total_tokens += n
    return math.exp(total_loss / max(total_tokens, 1))


@torch.no_grad()
def generate(model, enc, dec, prompt, length=50, temp=0.8, top_k=40, block=256, device="cpu"):
    ids = enc(prompt)
    for _ in range(length):
        x = torch.tensor([ids[-block:]], dtype=torch.long).to(device)
        logits = model(x)[0, -1] / temp
        if top_k:
            v, _ = torch.topk(logits, top_k)
            logits[logits < v[-1]] = -float("inf")
        ids.append(int(torch.multinomial(F.softmax(logits, dim=-1), 1).item()))
    return dec(ids)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--tokenizer", default=None)
    ap.add_argument("--vocab_size", type=int, default=16000)
    ap.add_argument("--text", default=None, help="评估文本文件（每行一段）；缺省用内置演示文本")
    ap.add_argument("--block", type=int, default=256)
    ap.add_argument("--temp", type=float, default=0.8)
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, step, enc, dec = load_model(args.checkpoint, args.smoke, args.vocab_size, args.tokenizer)
    model.to(device)
    # 序列长度不能超过模型的位置编码上限
    block = min(args.block, model.block_size)
    print(f"加载 checkpoint: step={step}  设备={device}  block={block}")

    # 评估文本
    demo_texts = [
        "床前明月光，疑是地上霜。",
        "深度学习是机器学习的一个分支，使用多层神经网络。",
        "大语言模型通过预测下一个词来学习语言的规律。",
    ]
    if args.smoke:
        # smoke 模型的词表是古诗字符（无标点），用无标点文本才有意义
        demo_texts = ["床前明月光疑是地上霜举头望明月低头思故乡",
                      "白日依山尽黄河入海流欲穷千里目更上一层楼",
                      "春眠不觉晓处处闻啼鸟夜来风雨声花落知多少"]
    texts = demo_texts
    if args.text:
        with open(args.text, encoding="utf-8") as f:
            texts = [ln.strip() for ln in f if ln.strip()]

    ppl = compute_ppl(model, enc, texts, block, device)
    print(f"\n=== PPL（越低越好；只可与同词表模型对比）===")
    print(f"PPL = {ppl:.2f}")

    print(f"\n=== 生成样例（temperature={args.temp}）===")
    for prompt in ["床前明月", "机器学习的核心是", "床前明月光，疑是地上霜"]:
        try:
            print(f"[{prompt}] -> {generate(model, enc, dec, prompt, temp=args.temp, block=block, device=device)}")
        except KeyError:
            print(f"[{prompt}] -> (词表不含该字，换一个 prompt 试试)")


if __name__ == "__main__":
    main()
