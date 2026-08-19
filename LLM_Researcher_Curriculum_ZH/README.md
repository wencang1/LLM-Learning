# LLM Researcher Curriculum ZH

    一套面向“从启发式算法基础，逐步达到基模研究员能力”的中文交互式 Jupyter 课程。
    内容覆盖数学、Transformer、预训练、数据、GPU/分布式、SFT、PEFT、偏好优化、RLHF/GRPO、评测、安全、推理与机制可解释性。

    ## 快速开始

    ```bash
    python3 -m venv .venv
    source .venv/bin/activate
    python -m pip install --upgrade pip
    pip install -r requirements-core.txt
    python -m ipykernel install --user --name llm-course --display-name "Python 3 (LLM Course)"
    jupyter lab
    ```

    先打开 `00_start_here.ipynb`。进入 Hugging Face/后训练章节前，再安装：

    ```bash
    pip install -r requirements-llm.txt
    ```

    `requirements-systems.txt` 中的 DeepSpeed、FlashAttention 等依 CUDA/PyTorch/编译器组合，
    只在第 11–12 章根据目标节点安装，不要在基础环境中一次性安装。

    ## 章节

    - [01 研究工具链：Python、Linux、Git 与可复现实验](01_tooling_experiments.ipynb) — 2–3 周
- [02 线性代数、张量与自动微分](02_math_autodiff.ipynb) — 3–4 周
- [03 概率、信息论与优化](03_probability_information_optimization.ipynb) — 4–5 周
- [04 神经网络、表示学习与泛化](04_neural_networks.ipynb) — 3–4 周
- [05 语言数据、Unicode 与分词](05_text_tokenization.ipynb) — 3 周
- [06 注意力与 Transformer 架构](06_attention_transformer.ipynb) — 4–5 周
- [07 从零构建一个 Decoder-only MiniGPT](07_minigpt_from_scratch.ipynb) — 4 周
- [08 预训练：目标、训练循环与稳定性](08_pretraining_science.ipynb) — 4–5 周
- [09 缩放定律、计算最优与实验设计](09_scaling_laws.ipynb) — 3–4 周
- [10 预训练数据工程、质量与治理](10_data_engineering.ipynb) — 4–6 周
- [11 GPU、数值精度、显存与性能优化](11_gpu_numerics_performance.ipynb) — 4–5 周
- [12 分布式训练、集群调度与容错](12_distributed_scheduling.ipynb) — 5–6 周
- [13 监督式微调（SFT）与指令数据](13_supervised_finetuning.ipynb) — 3–4 周
- [14 LoRA、QLoRA 与参数高效微调](14_lora_qlora_peft.ipynb) — 3–4 周
- [15 偏好数据、奖励模型与 DPO](15_preference_reward_dpo.ipynb) — 4–5 周
- [16 强化学习基础与 RLHF/PPO](16_rlhf_ppo.ipynb) — 6–8 周
- [17 GRPO、可验证奖励与推理后训练](17_grpo_reasoning_rlvr.ipynb) — 5–7 周
- [18 评测、安全、可靠性与测量科学](18_evaluation_safety.ipynb) — 5–6 周
- [19 推理、量化、服务与系统优化](19_inference_serving.ipynb) — 4–5 周
- [20 机制可解释性、前沿架构与研究员 Capstone](20_interpretability_frontiers_capstone.ipynb) — 10–16 周（可与求职并行）

    ## 项目结构

    - `scripts/device_doctor.py`：设备、CUDA、PyTorch 与 dtype 体检；
    - `scripts/memory_estimator.py`：训练状态显存数量级估算；
    - `scripts/ddp_toy.py`：1–8 GPU DDP 基线；
    - `slurm/`：单 GPU 与单节点 8 GPU 模板；
    - `configs/`：DeepSpeed/FSDP 示例配置（使用前核对当前版本）；
    - `progress_template.csv`：学习与产出追踪；
    - `RESOURCES.md`：论文、官方课程与工具栈索引。

    ## 复现规则

    1. 每次 run 保存 config、Git commit、环境、seed、数据 manifest 和 raw metrics；
    2. 任何“更好”至少有固定预算、成对评测和不确定度；
    3. 先通过极小数据过拟合与 causality test，再投入多卡；
    4. 任何性能优化同时报告质量、tokens/s、step time、显存与硬件条件；
    5. 课程中的容量数字是起始估算，不是硬件承诺，以 `device_doctor` 和实测为准。

    官方资源链接核对日期：2026-08-17。社区软件变化快，建议为真实项目创建 lockfile/容器，不盲目追随最新版本。
