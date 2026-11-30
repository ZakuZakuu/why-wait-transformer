# Why Wait? Exploring the Value of Sequential Computation in Transformers

**Research Proposal v0.2 · CUHKSZ NLP Final Project & CS336**

单人组（Group 44），按 Track B2 推进。核心问题很直接：**Transformer 块里 Attention 和 MLP 为什么需要串行等待？在同参数、同算力预算下，串行与并行的真实差距是什么，串行连接又在训练的哪个阶段、哪些层真正发挥作用？**

---

## 1. 为什么做这个题

灵感直接来自 CS336 Lecture 3：既然 Attention 和 MLP 各自算完再加回残差流，为什么主流架构大多维持串行顺序？PaLM 当年用并行结构换来过吞吐提升，且大尺寸下质量损失很小，但为什么后来多数模型还是守住了串行？

- **有明确抓手**：围绕同层 `Attention → MLP` 的计算依赖展开，不搞花哨的新架构，重点把“工程代价/收益”和“内部机制演化”串成一条好讲的故事。
- **边界清晰、不贪大**：所有结论只限定在当前小模型、数据集和算力预算内，不强行解释整个工业界的架构路线；哪怕最终发现两者差距不大，也能作为客观对照结果写进报告。

## 2. 研究问题与核心假设

- **RQ1（基础对照与效率）**：同参数规模、同数据与同 Token 预算下，串行模型与并行模型的验证集 Loss/PPL、训练吞吐、显存占用和耗时有何差异？
- **RQ2（训练动态与分层敏感度）**：已训练的串行模型在不同 Checkpoint 上，对单层同层 `Attention → MLP` 连接的敏感度如何随训练进度和层深度变化？
- **H1**：串行让当前层 MLP 立刻接住本层 Attention 的新特征，并行则把这部分加工推迟到后续层；在同预算下，两者的最终 Loss 差距可能并不悬殊，但内部信息流转路径不同。
- **H2**：不同层、不同训练阶段对该连接的依赖程度可能存在差异，具体变化形态以实验观测为准。

## 3. 相关工作与参考坐标

- **CS336 课程与作业**：https://cs336.stanford.edu/
- **PaLM (2022)**：https://arxiv.org/abs/2204.02311
- **First Attentions Last (FAL, NeurIPS 2025)**：https://arxiv.org/html/2510.14614v2
- **Transformers, Parallel Computation, and Logarithmic Depth (ICML 2024)**：https://arxiv.org/abs/2402.09268
- **The Impact of Depth on Compositional Generalization in Transformer Language Models (NAACL 2024)**：https://arxiv.org/abs/2310.19956
- **Improving Transformer Models by Reordering their Sublayers (2019)**：https://arxiv.org/abs/1911.03864
- **GPT-NeoX (`use_parallel_residual`)**：https://huggingface.co/docs/transformers/model_doc/gpt_neox

## 4. 模型定义与受控对照原则

```python
a = self.attention(self.norm1(x))
if self.parallel and intervene_alpha is None:
    m = self.mlp(self.norm2(x))
elif intervene_alpha is None:
    m = self.mlp(self.norm2(x + a))
else:
    m = self.mlp(self.norm2(x + intervene_alpha * a))
y = x + a + m
```

- 两支均使用独立 `RMSNorm`（`norm1`、`norm2`），确保参数量与算子结构一致（不视作 PaLM 完整复现）。
- 正式 Parallel 训练分支直接走 `norm2(x)`，避免 `0 * a` 制造伪计算依赖。
- 对齐 tokenizer、数据切分与顺序、初始权重快照、有效 batch size、优化器、学习率调度、精度与总 Token 预算。

## 5. 实验计划（冻结范围）

| 编号 | 实验内容 | 核心产出 | 优先级 |
| :--- | :--- | :--- | :---: |
| **E0** | 自实现核心组件与 Colab 冒烟测试 | 跑通训练、验证、存读档、日志、profile 与 `alpha` 干预闭环 | 必做 |
| **E1** | Serial vs. Parallel 同预算训练对照 | Loss/PPL 曲线、tokens/s、峰值显存、耗时与 8–10 个 Checkpoint | 必做 |
| **E2** | Checkpoint × Layer 单层 `alpha=0` 干预评估 | `delta_NLL` 热力图与分层变化曲线 | 必做 |
| **E3** | B2 补充系统对照（固定有效 batch 调 micro-batch/grad_accum） | 吞吐、峰值显存、val loss 与 profiling summary | 必做 |
| **E4** | 轻量重复序列/前缀匹配探针（纯推理） | 辅助观察复制/匹配表现 | 可选 |

**明确不做**：跨深度重新完整预训练、多卡通信、CUDA Streams/算子融合优化、自定义 Triton kernel、大型下游 benchmark、0.5B 级模型训练。

## 6. 关键节点

- **11/30 – 12/01**：E0 最小闭环（Colab 冒烟测试 + 单测）
- **12/02 – 12/04**：FineWeb-Edu 数据切分 + A100 Pilot 冻结正式配置
- **12/05 – 12/08**：E1 主对照训练（Serial vs. Parallel）
- **12/09 – 12/10**：E2 机制干预分析 + E3 系统对照
- **12/11 – 12/16**：数据复核、图表与 Poster 制作（留缓冲）
- **2026-12-17 17:00**：Poster 提交（12/18 现场 4 分钟展示）
- **2026-12-25 23:59**：Final Report 提交（正文上限 6 页 + 可复现仓库）
