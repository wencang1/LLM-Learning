# 第七课：从零实现 mini-GPT —— 亲手造出会写诗的小模型

> 学习目标：用 PyTorch 从零实现一个完整的 GPT（不调 nn.Transformer），训练它生成古诗——这是整个课程的里程碑。
> 前置：L2（PyTorch）+ L6（Attention）。
> 预计时间：2 小时阅读 + 3-4 小时写代码。

---

## 1. GPT 是什么

- **Decoder-only Transformer**：只用 Transformer 的解码器部分（带因果掩码）
- **训练目标**：next-token prediction——给前文，预测下一个 token（自监督，不需要人工标注！这就是为什么能用海量文本训练）
- **生成方式**：自回归——把预测出的 token 接回输入，继续预测下一个

## 2. 完整数据流

```
token ids [3, 47, 12, ...]          ← 输入（字符/子词编号）
   ↓ token embedding (V×d)  + 位置编码 (可学习)      ← 加和
   ↓
[ Transformer Block ] × N
     LayerNorm → 多头因果注意力 → 残差相加
     LayerNorm → FFN(4×d) → 残差相加
   ↓
LayerNorm → Linear(V) → logits     ← 预测每个 token 的概率
   ↓ softmax + 采样
下一个 token
```

## 3. 每个组件的为什么

**位置编码（可学习）**：attention 本身不感知顺序（对位置做置换，结果不变），必须显式注入位置信息。两种做法：正弦固定 / 可学习（GPT 用可学习）。L8 会讲更现代的 RoPE。

**Pre-norm（GPT-2 之后的标准）**：`x = x + attn(LayerNorm(x))`——先归一化再进子层。
好处：残差路径上的信号更干净，深层网络训练更稳定。早期的 post-norm 训练深模型容易崩。

**残差连接**：`x + sublayer(x)`——梯度可以「抄近路」直接流回浅层，是深层 Transformer 能训练的关键。

**FFN（前馈网络）**：每个位置独立的 `Linear(d→4d) → GELU → Linear(4d→d)`。
两件事：① 注意力是「位置之间交换信息」，FFN 是「每个位置内部做非线性变换」；
② 知识主要存在 FFN 里（研究表明 FFN 相当于键值记忆）。

**因果掩码**：见 L6。

## 4. 训练细节

- **Batch 构造**：从语料随机取起点，切出固定长度（block_size）的连续序列 → 让每个 batch 覆盖不同的上下文
- **损失**：对序列每个位置都预测下一个 token → 整个 batch 的交叉熵
- **优化器**：AdamW（L3 学过，大模型默认）
- **Loss 曲线解读**：初始 loss ≈ ln(词表大小)（纯随机猜测）；训练后下降；**loss 越低 = 模型越会预测下一个字符**

## 5. 参数量估算（必会技能）

Transformer 参数量近似公式（不含 embedding）：

```
P ≈ 12 × n_layer × d²
```

（来源：注意力 4 个 d×d 矩阵 + FFN 2 个 d×4d 矩阵，每个带 bias 大约 12 个 d²）
本课模型 4 层 d=128：≈ 12×4×128² ≈ 0.79M 参数（加上 embedding 约 1M）。
**记住这个公式**：以后估算任何 Transformer 模型规模都用它。

## 6. 本课练习（code/lesson07/）

`minigpt.py`：从零实现（Embedding + 手写因果注意力 + Block + 生成），训练中文古诗字符模型，观察：
- loss 从 ~4.5 降到多少
- 生成文本质量随训练进行的变化
- temperature / top-k 对生成的影响

## 7. 自测题

1. 为什么用 pre-norm？残差连接在训练中起什么作用？
2. token embedding 和位置编码为什么是「相加」而不是拼接？
3. 训练时 batch 怎么构造？随机切序列有什么意义？
4. temperature 和 top-k 分别控制生成的什么？
5. 用公式估算一个 n_layer=12, d=768 的模型参数量（不含 embedding）？
