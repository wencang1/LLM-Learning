# 第三课练习说明（code/lesson03/）

## 0. 前置
- 完成第一、二课练习（PyTorch 环境可用）

## 1. 练习任务

### 任务 1：过拟合演示
```powershell
cd code\lesson03
python overfit_demo.py
```
记录 4 行结果，回答：
- 为什么「小数据 + 大模型」会过拟合？
- dropout 和 weight decay 分别把测试 acc 拉回了多少？

### 任务 2：学习率扫描
```powershell
python lr_scan.py
```
回答：你选的 lr 是多少？正式训练你会用多少？为什么 1e-2 会发散？

### 任务 3：思考题（在笔记里写）
1. 把你的 MNIST 网络故意调成「欠拟合」（比如只有 16 个神经元），描述 train/val acc 的形态。
2. 如果 weight decay 加得太大（比如 1.0），会发生什么？为什么？
3. 什么时候该用 early stopping 而不是手动定 epoch？

## 2. 提交格式
```
1. overfit_demo 表格 + 3 个问题的回答
2. lr_scan 结果 + 你的选择与理由
3. 自测题 5 题答案
4. 疑问
```

## 3. 自测题（答案见 自测题答案.md，先自己做再看）
1. weight decay 和 dropout 分别通过什么机理抑制过拟合？
2. 为什么 dropout 在推理时要关闭（并做 (1-p) 缩放）？
3. 「小数据过拟合测试」能一次性查出哪几类问题？
4. 学习率扫描怎么操作？如何从结果里选 lr？
5. 训练 95%/验证 60% vs 训练 80%/验证 79%，分别说明什么？怎么处理？
