"""
第十四课练习：训练自己的 tokenizer（sentencepiece）+ 序列打包
==============================================================
1) 生成演示语料（中英混合）
2) sentencepiece 训练 BPE tokenizer（词表 2000）
3) 检查中文/英文切分效果
4) 序列打包演示（对比 padding 浪费）
运行：python train_tokenizer.py
前置：pip install sentencepiece
"""
import sentencepiece as spm

# ---------- 1. 演示语料（真实使用时换成 L13 清洗后的数据）----------
demo = """
机器学习是人工智能的核心，深度学习是它的一个分支。
神经网络通过大量数据学习特征，从而完成分类、生成等任务。
大语言模型基于 Transformer 架构，通过预测下一个词进行预训练。
The quick brown fox jumps over the lazy dog.
Deep learning is a subset of machine learning.
Language models learn from massive text corpora.
""" * 50    # 重复放大，模拟有一定规模的语料

with open("demo_corpus.txt", "w", encoding="utf-8") as f:
    f.write(demo)
print("已生成演示语料 demo_corpus.txt")

# ---------- 2. 训练 BPE tokenizer ----------
spm.SentencePieceTrainer.train(
    input="demo_corpus.txt",
    model_prefix="mytokenizer",
    vocab_size=400,            # 演示用小语料只能支撑小词表（唯一片段 ~453）；
                               # 真实语料（百万级 token）才能训 16k-32k 词表
    model_type="bpe",
    character_coverage=0.9995,
    pad_id=0, unk_id=1, bos_id=2, eos_id=3,
)
print("tokenizer 已保存: mytokenizer.model / mytokenizer.vocab\n")

sp = spm.SentencePieceProcessor(model_file="mytokenizer.model")

# ---------- 3. 检查切分效果 ----------
tests = [
    "机器学习很有趣",
    "深度学习是机器学习的子集",
    "大语言模型预训练",
    "The quick brown fox",
    "transformer architecture",
]
print("=== 切分效果（| 表示 token 边界）===")
for s in tests:
    pieces = sp.encode(s, out_type=str)
    print(f"{s:<20} -> {len(pieces):>2} tokens: {' | '.join(pieces)}")

# ---------- 4. 序列打包演示 ----------
short_seqs = [sp.encode(s) for s in tests]
BLOCK = 12
print(f"\n=== 序列打包（block_size={BLOCK}）===")
total_pad_before = sum(BLOCK - len(s) for s in short_seqs)
print(f"打包前：{len(short_seqs)} 条序列分别补 padding，总 padding 浪费 = {total_pad_before} 个 token")

def pack(sequences, block_size, eos=3, pad=0):
    blocks, cur = [], []
    for seq in sequences:
        if len(cur) + len(seq) + 1 > block_size:
            blocks.append(cur + [pad] * (block_size - len(cur)))
            cur = []
        cur += seq + [eos]
    if cur:
        blocks.append(cur + [pad] * (block_size - len(cur)))
    return blocks

packed = pack(short_seqs, BLOCK)
total_pad_after = sum(b.count(0) for b in packed)
print(f"打包后：{len(packed)} 个 block（EOS=3 分隔），总 padding 浪费 = {total_pad_after} 个 token")
for b in packed:
    print("  ", b)
print(f"\npadding 减少: {total_pad_before} -> {total_pad_after}  （序列越长/越参差，收益越大）")

print("""
观察：
  1) 小词表（400）下中文几乎全拆单字、英文高频词整词——词表越小序列越长。
     实战（0.3B 预训练）建议词表 16k-32k（需要大语料支撑）。
  2) 打包把 5 条短序列塞进更少的 block，训练算力几乎不浪费在 padding 上。
""")
