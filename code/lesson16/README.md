# 第十六课练习说明（code/lesson16/）

## 0. 前置
- 完成 L15（有至少一个 checkpoint：冒烟 step300 或正式 stepXXXXX）

## 1. 练习任务

### 任务 1（必做）：评估冒烟模型
```powershell
cd code\lesson16
python eval_model.py --checkpoint ..\lesson15\ckpt\step300.pt --smoke
```
记录：PPL、生成样例。生成的质量如何？（预期：背得出诗里出现过的字，但组织差——因为数据只有古诗）

### 任务 2（必做）：训练进度对比（对照实验）
L15 冒烟训练时每 150 步存了档。评估 step150 与 step300 两个 checkpoint：
```powershell
python eval_model.py --checkpoint ..\lesson15\ckpt\step150.pt --smoke
python eval_model.py --checkpoint ..\lesson15\ckpt\step300.pt --smoke
```
回答：PPL 和生成质量随训练步数怎么变？这说明了什么？

### 任务 3（集群，正式模型）：
对档 3 训练出的 0.3B 模型：
1. 用上面的命令（带 `--tokenizer` 与 `--vocab_size 16000`）算 PPL
2. 用你自己的 5 段中文文本（新闻/科普/闲聊）评估，观察领域差异
3. （可选）装 lm-evaluation-harness 跑 1 个轻量任务（如 `--tasks cmmlu` 或 `arc_easy`）

### 任务 4（思考）
1. 我们的冒烟模型 PPL 可能比 Qwen2.5-0.5B 差很多——这个比较公平吗？为什么？
2. 「PPL 低但生成质量差」可能的原因？（提示：L16 讲义第 1 节）
3. 如果你想判断「再训 2 倍数据值不值」，用我们课程里的什么方法？

## 2. 提交格式
```
1. 任务 1 输出
2. 任务 2 对照表 + 结论
3. 任务 3 结果（正式模型 PPL/生成/benchmark）
4. 任务 4 回答
5. 自测题 5 题答案
6. 疑问
```

## 3. 自测题（答案见 自测题答案.md）
1. PPL 和 benchmark 准确率各衡量什么？什么时候 PPL 会误导？
2. Chinchilla 法则说了什么？对 8×3090 的含义？
3. Kaplan 和 Chinchilla 的结论差异在哪？为什么？
4. few-shot 是什么？0-shot 和 5-shot 各测什么能力？
5. 训练曲线里「loss 平台但 PPL 持续下降」可能说明什么？
