# 第十四课：训练自己的 Tokenizer 与数据打包

> 学习目标：用 sentencepiece 训练自己的 BPE tokenizer，掌握数据 tokenize 与序列打包（预训练效率的关键）。
> 前置：完成 L9（BPE 原理）+ L13（数据工程）。
> 预计时间：1.5 小时阅读 + 2 小时练习。

---

## 1. 为什么要自训 tokenizer

开源模型的 tokenizer 是**为它的语料配比优化的**——中文占比低的模型，对中文切分就低效
（同样一段中文，token 数更多、上下文利用率更差）。自己的数据 → 自己的 tokenizer，更贴合。

## 2. sentencepiece 快速上手

```python
import sentencepiece as spm
spm.SentencePieceTrainer.train(
    input="corpus.txt",          # 清洗后的语料（文本文件）
    model_prefix="mytokenizer",  # 输出 .model / .vocab
    vocab_size=16000,            # 词表大小（中文建议 10k-30k）
    model_type="bpe",            # 或 "unigram"（LLaMA 用）
    character_coverage=0.9995,   # 覆盖 99.95% 的字符（留一点给罕见字=UNK）
    pad_id=0, unk_id=1, bos_id=2, eos_id=3,
)
```

**训练后检查三件事**：
1. **切分质量**：常见中文词是否被切成整词？英文单词是否整词？（词表太小 → 全拆单字）
2. **词表内容**：`mytokenizer.vocab` 里前 200 条是什么？（高频字词、特殊 token）
3. **压缩率**：语料平均 tokens/样本——tokenizer 好不好，看同样文本 token 数少不少

## 3. 数据 tokenize 与存储

大规模预处理流程：

```
清洗后文本 → tokenizer 编码 → 保存为二进制 token 序列
```

工程要点：
- 用 **uint16 数组**存（词表 <65536 时），numpy memmap 或箭头格式
- 训练时**随机起点切片**（不固定样本边界，天然数据增广）
- 大语料用 `datasets` 库流式处理，避免一次性载入内存

## 4. 序列打包（Sequence Packing）—— 效率关键

**问题**：样本长度参差，直接 padding 到 block_size 会浪费大量算力（padding token 也要前向）。
比如平均 300 token 的样本 pad 到 2048 → 85% 是白算的。

**解法**：把多条短样本**拼接**成一个 block（样本间用 EOS 分隔）：

```
[样本A][EOS][样本B][EOS][样本C]...直到 block 满
```

- 显存与算力利用率大幅提升（业界标准做法）
- 注意：跨样本的「假依赖」问题——可配合 attention mask 分隔（进阶），多数实现直接拼接也够用

## 5. 数据管线全貌（阶段 5 的标准流程）

```
原始语料 → 清洗(L13) → 训练 tokenizer(L14) → 全量 tokenize → 打包/存 uint16
         → FSDP 预训练(L15) → 评估(L16)
```

## 6. 本课练习（code/lesson14/）

`train_tokenizer.py`：
1. 自动生成演示语料（中英混合）并训练 2000 词表 BPE tokenizer
2. 检查中文/英文切分效果
3. 序列打包演示（对比 padding 浪费）

## 7. 自测题

1. 为什么自训 tokenizer 比直接用开源模型的更贴合我们的预训练？（中文视角）
2. `character_coverage` 是什么？设 0.9995 而不是 1.0 的原因？
3. 预训练数据为什么存成 uint16 数组而不是直接存文本？
4. 序列打包解决什么问题？EOS 分隔的作用？
5. 中文语料下，词表 2000 和 20000 的切分差异会是什么样？哪个更适合预训练？
