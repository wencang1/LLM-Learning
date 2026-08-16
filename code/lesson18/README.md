# 第十八课练习说明（code/lesson18/）

## 0. 前置
- 完成 L17（LoRA）
- `pip install peft transformers`；本地 3060 可跑（0.5B 模型 ~1GB）

## 1. 练习任务

### 任务 1（必做）：跑通 LoRA SFT
```powershell
cd code\lesson18
python sft_lora.py
```
记录：
- `trainable params` 占比
- SFT 前 3 条回答（预期：不像回答）
- SFT 后 12 条回答 vs 参考答案（几条正确？几条格式对但内容错？）

### 任务 2（必做）：epoch 实验
`EPOCHS` 改成 1 和 10 各跑一遍，对比：
- loss 终值与回答质量
- 10 epoch 时是否「背题」（训练数据外的同型问题答得好吗？试试 `ask("3 + 4 等于几？")`）

### 任务 3（必做）：数据实验
往 `DATA` 里加 5 条你自己的指令（领域自选），重新训练，观察：
- 模型能学会你的新指令吗？
- 之前 12 条的答案还记得吗？（能力保留测试）

### 任务 4（集群进阶，可选）：对 L15 的 0.3B 基座做 SFT
把 `MODEL` 换成你的 checkpoint（需要把我们的 GPT 包成 HF 格式或用 transformers 加载），
对比 LoRA SFT vs 全参 SFT（0.3B 全参在 8 卡上没问题）的效果与成本。

## 2. 提交格式
```
1. 任务 1 输出（前后对比）
2. 任务 2 epoch 对比 + 外推测试结果
3. 任务 3 结果
4. 自测题 5 题答案
5. 疑问
```

## 3. 自测题（答案见 自测题答案.md）
1. Label masking 是什么？为什么必要？
2. 为什么 SFT 的 epoch 要少（1-3）？多了会怎样？
3. LoRA SFT 和全参 SFT 各自的适用场景？
4. 怎么缓解 SFT 的能力损伤（至少 2 种）？
5. 训练用模板 A、推理用模板 B 会怎样？
