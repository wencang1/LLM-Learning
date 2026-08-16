# 第四课练习说明（code/lesson04/）

## 0. 前置
- 完成阶段 0（L1-L3），`conda activate llm` 环境可用

## 1. 练习任务

### 任务 1（必做）：跑通手写 word2vec
```powershell
cd code\lesson04
python word2vec_numpy.py
```
记录：训练 loss 变化、nearest 结果、cos 相似度数值。

### 任务 2（必做）：负采样实验
把 `K = 5` 改成 `K = 1` 和 `K = 15` 各跑一遍，对比：
- loss 下降速度、最终数值
- 相似词结果质量变化
- 运行时间变化

### 任务 3（思考，写进笔记）
- 观察 `said` 的近邻（预期是 began/replied/thought 等对话动词）——为什么「对话动词」会聚在一起？（分布式假设）
- 把 `cnt[w] >= 8` 的过滤阈值改成 50 再跑：词表变小后近邻质量怎么变？为什么？
- 把 `EPOCHS` 从 3 改成 1 再跑：效果差在哪？为什么学习率衰减（而非固定）能让训练稳定？

## 2. 提交格式
```
1. 任务 1 的输出（loss 曲线 + nearest + cos 数值）
2. 任务 2 三组 K 的对比表
3. 任务 3 两个问题的回答
4. 自测题 5 题答案
5. 疑问
```

## 3. 自测题（答案见 自测题答案.md）
1. one-hot 的三个缺点是什么？
2. 分布式假设是什么？它为什么能成立？
3. Skip-gram 和 CBOW 的区别？
4. 为什么用负采样而不是完整 softmax？K 太小/太大会怎样？
5. word2vec 的 embedding 和 GPT 的 embedding 有什么本质区别？
