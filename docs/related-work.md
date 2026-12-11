# Related Work 底稿：并行 Transformer 块（Parallel Attention + MLP）

> 用途：讨论故事主线 + Poster 开场 + Final Report Related Work 的素材库。
> 收集日期：2026-12-06。
> 核实状态：✅ = 已联网核实原文/源码；🟡 = 仅经二手摘要/搜索摘要核实，引用前需读原文对应段落；⚪ = 凭记忆列出（arXiv ID 高置信），未在本轮联网核实。

---

## A. 现象：谁用并行块，谁用串行块

| 模型 | 年份 | 块结构 | 依据 | 状态 |
| :--- | :---: | :--- | :--- | :---: |
| GPT-J (Mesh Transformer JAX) | 2021 | 并行（共享 LN） | 被 PaLM / NeoX / Falcon 引为并行块起源 | 🟡 |
| GPT-NeoX-20B / Pythia | 2022 | 并行（**意外地**用了两个独立 LN） | NeoX 论文 §2.1.2；HF `use_parallel_residual` | ✅ |
| PaLM | 2022 | 并行（共享 LN） | PaLM 论文 §2 | ✅ |
| ViT-22B | 2023 | 并行 + QKV/MLP-in 融合、out-proj/MLP-out 融合 | ViT-22B 论文 | 🟡 |
| Falcon 7B / 40B / 180B | 2023 | 并行 | Falcon 论文 §4.3.4；HF `parallel_attn=True`，40B 新架构"always uses parallel attention" | ✅ |
| Cohere Command R | 2024 | 并行（单个 `input_layernorm`，`residual + attn + mlp`） | HF `modeling_cohere.py` | ✅ |
| Cohere Command A (111B) / R7B | 2025 | 并行（同上） | HF `modeling_cohere2.py`；Command A 技术报告 | ✅ |
| Cohere Command A+ (218B MoE, 25B active) | 2026 | 并行（**Attention 与 MoE 并行**） | Raschka LLM Architecture Gallery | 🟡 |
| gpt-oss (MoE) | 2025 | 串行 | HF `modeling_gpt_oss.py` | ✅ |
| Llama / Qwen / DeepSeek / Mistral / Gemma | 2023– | 串行（Llama 式 pre-norm） | 待逐个打开 HF 源码确认 | ⚪ |
| GPT-4/5 等闭源 | — | **未知**，不可作为证据 | — | — |

**要点**：并行块在 2021–2023 年间流行（GPT-J → NeoX → PaLM → Falcon），Llama 之后主流开源模型转向串行；**Cohere 是唯一持续坚持并行块的主流厂商**，且其技术报告明确声称"equivalent performance but significant improvement in throughput"。这是我们故事必须正面处理的反例。

---

## B. 并行块的"收益"到底从哪里来（文献中的三种说法）

1. **矩阵乘融合（单设备计算侧）**
   - PaLM：并行形式"roughly 15% faster training speed at large scales"，因为 MLP 与 Attention 的输入矩阵乘可以融合。✅
   - ViT-22B：QKV 投影与 MLP 第一层融合为一次 matmul；out-proj 与 MLP 第二层也融合。15% 数字**引自 PaLM**，非 ViT-22B 自测。🟡
   - 有文献明确指出：提速来自融合成单个 kernel，**而不是两个分支同时执行**。🟡（来源待定位）
2. **张量并行通信（多设备通信侧）**
   - GPT-NeoX-20B：串行块在张量并行下前向需要两次 all-reduce，并行块可本地先合并再做**一次** all-reduce；在 Mesh Transformer JAX 中带来约 15% 吞吐提升。✅
   - Falcon：并行化"cuts the number of all_reduce necessary from two to one per layer"。✅
3. **通信与计算重叠**
   - Command A：Attention 之后的 reduce-scatter 可以在张量/序列并行下与其他计算重叠。🟡（摘要被截断，需读原文）

**对我们的含义**：
- 我们是**单卡**实验，只能检验第 1 种收益（融合）；第 2、3 种（大模型训练/推理中可能更重要的那部分）**我们测不了**，必须在报告中明确写成局限，并用文献论证。
- 收益的来源随时代迁移：PaLM/ViT-22B 强调融合 → NeoX/Falcon 强调通信 → Command A 强调重叠。

---

## C. "质量代价"的证据：文献结论并不一致

| 来源 | 规模 | 结论 | 状态 |
| :--- | :--- | :--- | :---: |
| PaLM | 8B / 62B | 8B 有小幅下降，62B 无下降，**外推（extrapolated）** 540B 质量中性 | ✅ |
| GPT-NeoX-20B | 小规模实验 | 独立 LN vs 共享 LN"makes no difference"（注意：这是 LN 绑定的对照，不是并行 vs 串行） | ✅ |
| Falcon | 1B / 3B 消融 | "no measurable degradation in zero-shot performance or perplexity"（未给数字） | ✅ |
| FAL (NeurIPS 2025) | GPT-2 774M / 1.5B | 朴素 Parallel"degrades model quality"，因为丢掉 MHA→MLP 连接且无替代特征 | 🟡 |
| Command A | 111B | "equivalent performance" | 🟡 |
| CQIL | LLaMA-7B 推理时 | 对**已训练好**的模型第 13–30 层改并行（不重训），下游平均 65.0 → 63.7 | 🟡 |
| Sonkar & Baraniuk (PAF) | RoBERTa/BERT-large | 从串行初始化后改并行，GLUE 六任务表现几乎相同 | 🟡 |

**要点**：
- 文献对"并行块是否损失质量"**结论相互矛盾**，且普遍缺少干净的受控消融。⚠️ 出处更正：这一评论**不是** CS336 课程原文，而来自第三方笔记（blog.rakeshraushan.org："evidence is mixed since clean ablations are scarce"）🟡；JHU CSCI 601-771 课件有类似说法（"no extremely serious ablations"，仅经搜索摘要核实）🟡。
- **CS336 Lecture 3 原始幻灯片**（`stanford-cs336/lectures/lecture_03.pdf`，第 27–29 页）✅ 原文为："A few models (GPTJ, PaLM, GPT-NeoX) do parallel layers. Originally in GPT-J" / "If implemented right, LayerNorm can be shared, and matrix multiplies can be fused" / "Recent Models: Cohere Command A, Falcon 2 11B, Command R+"；总结页："Serial vs parallel layers: Most models now use serial layers"。幻灯片**没有**解释原因，也没有评价消融证据。
- **可能的新视角（待我们实验支持）**：我们在 100M 观察到 warmup 150→300 会翻转胜负。如果在公平调参后这一点仍成立，"配方敏感性"可能是文献结论互相矛盾的原因之一。⚠️ 这是假设，不能写成结论。

---

## D. 替代方案：后来者如何"既要又要"

| 工作 | 思路 | 与我们的关系 | 状态 |
| :--- | :--- | :--- | :---: |
| **FAL / FAL+**（NeurIPS 2025, 2510.14614） | 去掉每层块内的 MHA→MLP 连接，改为把**第一层** Attention 输出送给所有后续 MLP；动机是第一层块梯度平均比后续层大 5.9×/7.0×。单卡吞吐最高 1.18×，多卡训练时间最多减少 44%，PPL 优于 GPT-2 baseline；"喂最近一层 attention"反而显著变差（21.34 vs 17.75） | **直接呼应 E2 的 Block 0 悬崖**：第一层 Attention→MLP 的连接最关键 | 🟡 |
| **Ladder Residual**（2501.06589, Tri Dao 等） | 让每层使用"两层之前"的输入，使张量并行通信与计算重叠；多节点 TP 下推理吞吐提升 >30%；**在 prefill/decode 延迟上优于并行块** | 说明"减少通信"这一收益**有更好的替代方案**，并行块不再是唯一选择 | 🟡 |
| **Simplifying Transformer Blocks**（ICLR 2024, 2311.01906） | 用信号传播理论去掉跳连、V/O 投影、串行子块和归一化；吞吐快 16%、参数少 15% | 并行（去掉串行子块）是"简化"的一部分 | 🟡 |
| **Kraken**（2408.07802） | 为多设备推理设计的固有并行 Transformer | 同属"为并行硬件改架构"的方向 | ⚪（仅见标题） |
| **FFN Fusion**（NVIDIA, 2503.18908） | 把连续多层 FFN 并行化；指出**整块并行**比 FFN 并行更难，因为块间依赖更强 | 跨层并行，与块内并行是不同问题，可作讨论 | 🟡 |

---

## E. 机制分析与方法学（支撑 E2）

- **Heimersheim & Nanda, "How to use and interpret activation patching"**（2404.15255）✅
  - Zero ablation 把激活替换成真实输入下不会出现的值，会把模型**推离分布**；建议"In most situations, use activation patching instead of ablations"。
  - **对我们的含义**：E2 的 α=0 本质是一种 zero ablation（MLP 只看 `norm2(x)`），ΔNLL 中混有分布外效应。应补一个 resample 对照（用另一条序列的 `a`）或均值对照，并对 Parallel 模型做反向注入作为 OOD 基线。
- **Sonkar & Baraniuk v2**（2305.13297）🟡：认为 FFN 的主要作用是维持 token 表示的各向同性、防止退化；并假设 attention 残差的范数远小于输入 embedding。可与我们 Block 0 的观察对照讨论。
- **FAL** 的第一层梯度观察（见 D）🟡。
- 其他提案中已有的参考：⚪
  - Press et al. 2019, *Improving Transformer Models by Reordering their Sublayers*（1911.03864）
  - Sanford et al. ICML 2024, *Transformers, Parallel Computation, and Logarithmic Depth*（2402.09268）
  - Petty et al. NAACL 2024, *The Impact of Depth on Compositional Generalization*（2310.19956）

---

## F. 现代软件栈背景（支撑 E3 的"收益随环境变化"论点）⚪

- Megatron-LM（Shoeybi et al., 2019, 1909.08053）：张量并行中每个子层一次 all-reduce 的来源。
- FlashAttention（Dao et al., 2022, 2205.14135）：Attention 融合，对应我们 E3 的 SDPA 对照（+51.3%）。⚠️ 它只加速 `softmax(QKᵀ)V` 内核，与并行块**互补而非替代**（Falcon/Cohere 同时使用两者）；Attention 变快后，投影矩阵乘占比上升，融合投影的相对收益可能反而变大。由 Slurm 11（eager vs SDPA 下的融合提速）检验。
- MQA（Shazeer, 2019, 1911.02150）/ GQA（Ainslie et al., 2023, 2305.13245）：自回归解码受显存带宽限制。
- Llama（Touvron et al., 2023, 2302.13971）：串行 pre-norm + RMSNorm + SwiGLU + RoPE，成为之后开源模型的模板。

---

## G. 对故事主线的修正（供讨论）

1. **"质量代价是内生的"这一说法要弱化**：Falcon（1–3B）和 Command A（111B）都报告无损，FAL（0.8–1.5B）和 PaLM（8B）报告有损。我们的 30M 结果只是一个受控数据点。
2. **MoE 论点需要修正**：MoE 确实使"QKV + FFN 输入投影融合"不可行，但 Command A+ 证明并行块可以与 MoE 共存，此时收益来自通信重叠，而不是融合。
3. **单卡实验只能检验"融合"收益**；"通信"收益是 NeoX/Falcon/Command A 的主要论据，且已有 Ladder Residual 等更好的替代方案。
4. **E2 与 FAL 相互印证**：第一层 Attention→MLP 连接最关键。这可能是我们最有价值的机制发现，也提示朴素并行块的问题可能集中在第一层（FAL 正是只保留了第一层的信息）。
5. **Cohere 坚持并行的原因没有公开解释**，不要替其编造理由。

---

## H. 主流"收敛"现象与方法学争议（2026-12-09 补充）

| 工作 | 内容 | 与我们的关系 | 状态 |
| :--- | :--- | :--- | :---: |
| **Narang et al., EMNLP 2021**（2102.11972，Raffel 等 T5 团队） | 在 T5-base（约 220M）上，用统一代码库和统一配方复现了 40 多种 Transformer 改进：**大多数改进没有带来有意义的提升**；有效的改进多数出自同一代码库，或本身是小改动；推测收益强烈依赖实现细节。曾以 Universal Transformer 为例做过逐方法调参，25 次扫描中有 23 次仍然不如基线 | 支持"社区收敛到少数稳妥设计"的解释（用户提出的"求稳"假说）。是否包含并行块：据我所知不包含（2021 年初发表，早于 PaLM），⚠️ 需核实 | ✅ 结论 / ⚪ 列表 |
| **Zhao et al. 2026**（2605.20798，"Most Transformer Modifications Still Do Not Transfer at 1-3B"） | 在 1.2B 和 3B 上用**统一配方（iso-recipe）**测试了 20 种 2021 年以后的改进（lr 3e-4，warmup 2000），用 3 个 seed 估计噪声基线，并做下游评测：20 种里只有 2 种通过 Bonferroni 校正，其中 1 种在 3B 上训练发散。作者**有意不做逐方法调参**（"per-method tuning reintroduces the confound we are trying to remove"），同时承认有些失败可能来自"在为恒等残差调好的固定配方下，新分支训练得更慢"（LayerScale 的例子） | **全文检索没有出现并行块**。它代表了"统一配方"派的方法学；而**我们的结果正好说明统一配方可能误判架构**：在共用 6e-4 时 Serial 赢，各自调参后 Parallel 赢。这是我们可以对话的方法学争议点 | ✅（全文已检索） |
| **Hymba**（NVIDIA，ICLR 2025 spotlight，2411.13676） | 小模型（125M–1.5B）**同一层内 Attention 头和 SSM 头并行**处理同一输入；消融显示**并行融合优于顺序堆叠**；Hymba-1.5B 对比 Llama-3.2-3B，缓存小 11.67 倍、吞吐高 3.49 倍（ICLR 版本数字略有不同） | "层内并行"的思想在小模型混合架构中活跃，支持"小模型场景仍有价值" | 🟡 |
| **FFN Fusion**（NVIDIA，2503.18908） | 在预训练好的 Llama-3.1-405B-Instruct 上识别连续的 FFN 层并改为并行，得到 Llama-Nemotron-Ultra-253B-Base；推理延迟快 1.71 倍；**规模越大效果越好**；作者指出"包含 Attention 和 FFN 的完整块有时也能并行化" | 并行思想以"训练后改造、面向大模型推理"的形式回归；它减少的是**层间**串行深度（有利于多卡推理），与块内并行不同 | 🟡（摘要已核实） |

### Cohere Command 系列（并行块的主要现役使用者）

| 模型 | 时间 | 规模 | 块结构 | 定位 | 状态 |
| :--- | :--- | :--- | :--- | :--- | :---: |
| Command R / R+ | 2024 | 35B / 104B 稠密 | 并行 | 企业 RAG 和工具调用 | ✅ 结构 / ⚪ 规模 |
| Command R7B | 2024 年底 | 7B 稠密 | 并行（`cohere2`） | 低成本部署 | ✅ 结构 / ⚪ 时间 |
| Command A | 2025 年 3 月（技术报告 2025 年 4 月） | 约 111B 稠密 | 并行 | 企业智能体，23 种语言，RAG 和工具调用；权重仅限研究用途 | ✅ |
| Command A+ | 2026-05-20 | 218B MoE，约 25B 激活 | 并行（Attention 与 MoE 并行） | Apache 2.0 开源，支持图像输入，48 种语言，128K 上下文；W4A4 量化后可在 2 张 H100 上运行；第三方评测结果不一 | 🟡 |

**解读（推测）**：Cohere 以"少量 GPU 部署企业模型"为卖点，重视推理吞吐和多卡通信；而并行块的主要收益正是张量并行下每层少一次 all-reduce。两者在逻辑上吻合，但 Cohere 没有公开说明原因。

---

## I. 与"每参数训练 token 数（D/N）"相关的文献（2026-12-11 补充，配合 Slurm 16）

| 来源 | 要点 | 与我们的关系 | 状态 |
| :--- | :--- | :--- | :--- |
| **PaLM**（2204.02311） | 8B 上并行块有小幅质量下降，62B 上没有；作者归因于**模型规模** | 两者都训练了 780B tokens，所以 D/N 分别约为 97（8B）和 13（62B）。**按 D/N 重新解读**，方向与我们的观察一致：D/N 越高，Serial 越占优。这种重新解读是我们自己提出的，PaLM 原文并没有这样讲 | ✅ 原结论 / 重新解读为我们的推断 |
| **MABViT**（2312.01324，视觉 Transformer） | 在图像分类上，并行块明显变差；作者推测大规模下两者表现接近，是因为"表示坍缩" | 同样从"规模"角度解释，没有讨论数据量 | 🟡 |
| **Efficiently Scaling Transformer Inference**（2211.05102） | 把 PaLM 540B 改成串行块后，每步推理延迟高 14%，主要来自多卡通信；在 prefill 阶段差距缩小 | 系统层面的证据，与我们在 A30 上的通信测量相互印证 | 🟡（检索摘要） |
| **Epoch AI**（training tokens per parameter） | 开源模型的平均 D/N 从 2022 年的约 10 上升到 2025 年的约 300 | 时间上与并行块从流行到淡出吻合，**但只是相关**：同一时期还有 Llama 生态、FlashAttention 等因素；也有反例，如 GPT-J 6B 的 D/N 约为 67，用的却是并行块 | 🟡 |

**检索结论**：据我们检索，**没有找到**在不同 D/N 下对并行块与串行块做受控比较的研究。Loop / Hyperloop Transformer 等工作研究过 D/N 或过度训练，但对象是循环结构，不是块内并行。报告中应写作"据我们检索尚未见到"，而不是"首次发现"。

**我们的结果（Slurm 16，`results/phase4/SUMMARY.md`）**：预注册的"单调上升"形式**没有得到支持**（H3.1 不成立）。探索性地看，D/N ≳ 10 时 Serial 稳定小幅领先（+0.01～+0.03），但没有随 D/N 继续扩大；Parallel 的大幅优势只出现在训练不充分时。

---

## Sources

- PaLM: https://arxiv.org/abs/2204.02311
- GPT-NeoX-20B: https://arxiv.org/abs/2204.06745
- Falcon: https://arxiv.org/abs/2311.16867
- ViT-22B: https://arxiv.org/abs/2302.05442
- Command A tech report: https://arxiv.org/abs/2504.00698
- FAL: https://arxiv.org/abs/2510.14614 （code: https://github.com/CASL-KU/FAL）
- Ladder Residual: https://arxiv.org/abs/2501.06589
- Simplifying Transformer Blocks: https://arxiv.org/abs/2311.01906
- PAF (Sonkar & Baraniuk): https://arxiv.org/abs/2305.13297
- CQIL: https://arxiv.org/abs/2404.06709
- Kraken: https://arxiv.org/abs/2408.07802
- FFN Fusion: https://arxiv.org/abs/2503.18908
- Activation patching: https://arxiv.org/abs/2404.15255
- HF transformers: `models/cohere/modeling_cohere.py`, `models/cohere2/modeling_cohere2.py`, `models/falcon/configuration_falcon.py`, `models/gpt_oss/modeling_gpt_oss.py`
- Raschka LLM Architecture Gallery: https://sebastianraschka.com/llm-architecture-gallery/
- CS336 Lecture 3 slides (original): https://github.com/stanford-cs336/lectures/blob/main/lecture_03.pdf
- CS336 Lecture 3 third-party notes: https://blog.rakeshraushan.org/CS336/03-architectures
- Narang et al. 2021: https://arxiv.org/abs/2102.11972 （ACL Anthology: https://aclanthology.org/2021.emnlp-main.465/）
- Zhao et al. 2026: https://arxiv.org/abs/2605.20798
- Hymba: https://arxiv.org/abs/2411.13676 （code: https://github.com/NVlabs/hymba）
- Command A+ coverage: https://ai-tldr.dev/models/command-a-plus-05-2026/ ; https://theaibench.ai/changes/drops/2026-05-20-command-a-plus/
- MABViT: https://arxiv.org/abs/2312.01324
- Efficiently Scaling Transformer Inference: https://arxiv.org/abs/2211.05102
- Epoch AI, training tokens per parameter: https://epoch.ai/data-insights/training-tokens-per-parameter
- How to Loop Your Transformer: https://arxiv.org/abs/2610.40325
- Hyperloop Transformers: https://arxiv.org/abs/2604.21254
