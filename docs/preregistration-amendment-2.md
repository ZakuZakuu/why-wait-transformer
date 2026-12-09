# 预注册补充说明 2（2026-12-09）

**背景（如实披露）**：本说明写于**看到**以下结果之后：
- Slurm 13：500M 重跑，各自使用调优后的配方，结论为 Serial 好 0.014；
- Slurm 11：100M 上的 E2 对照与 fusion benchmark。

其中，hybrid 选择哪些层保持串行（第 0、1、7 层），是根据 E2 结果决定的，属于**事后、由数据驱动**的选择。

原预注册（`docs/preregistration.md`）和补充说明 1 均不做任何修改。

**这是最后一批实验。** 无论结果如何都会如实报告，之后不再追加新的 run。唯一例外是：作业因故障中断时，按原设置重跑。

全部实验放在一个双卡作业（Slurm 14）中执行。

## 0. 系统测量（两张卡空闲时先跑，不与训练同时进行）

### 0a. Fusion benchmark v2

设置与 Slurm 11 相同：
- 模型 d512，训练配置 `mb16_ga2`；
- 测 batch=1 前向延迟，seq ∈ {128, 512}；
- 每个变体 3 次重复，轮换运行顺序；
- eager 和 SDPA 各测一遍。

变体：

| 变体 | 含义 |
| :--- | :--- |
| `serial` / `parallel` | 未融合（Q、K、V、W1、W3 为 5 个独立 matmul） |
| `serial_fused` | **新增**。Serial 做 QKV 融合和 W1/W3 融合；RMSNorm 的增益折叠进权重。这是 Serial 也能拿到的标准融合 |
| `parallel_grouped` | **新增**。Parallel 只做与 `serial_fused` 相同的分组融合，用于把"分组融合"和"并行独有的跨组融合"分开 |
| `parallel_fused_in` / `parallel_fused_inout` | 与 Slurm 11 相同 |
| `hybrid017` / `hybrid017_fused` | **新增**。第 0、1、7 层为串行，其余为并行。融合版中，串行层做分组融合，并行层做全融合 |

**预测：**

| 编号 | 预测内容 |
| :--- | :--- |
| A2.3 | `serial_fused` 相对 `serial` 的训练吞吐提升 ≥ +5%（eager） |
| A2.4 | `parallel_fused_inout` 相对 `serial_fused`：训练吞吐提升 ≤ +5%（eager），≤ +8%（SDPA）；batch=1 延迟（seq 128）至少低 10% |
| A2.5 | `parallel_grouped` 与 `serial_fused` 的吞吐相差在 ±2% 以内 |
| A2.6 | `hybrid017_fused` 的吞吐介于 `serial_fused` 和 `parallel_fused_inout` 之间 |

### 0b. 双卡 all-reduce 通信微基准（只测通信，不做分布式训练）

- 用 NCCL all-reduce 测三种激活大小，均为 bf16、d = 512：
  - 解码：1×1×d；
  - 预填充：1×512×d；
  - 训练 micro-batch：16×512×d。
- 同时记录 `nvidia-smi topo -m`。
- 在 2 路张量并行下，Serial 每层需要 2 次 all-reduce，Parallel 只需 1 次。我们报告 Parallel 每次前向能省下的 n_layers 次 all-reduce 的时间，并与 0a 中单卡前向时间作比较。
- 这一项为**描述性测量**，不做预测。

## 1. 500M：Parallel 换用 lr 1.2e-3（区分"配方问题"与"规模问题"）

**设置**：Parallel，`lr = 1.2e-3`，`warmup = 300`，500M tokens，seed 42 与 123，与已有 run 共享初始化。

**比较方式**：
- Parallel 的 500M 最优，从 {6e-4（已有）、1.2e-3（新增）、2.4e-3（已有）} 中按两个 seed 的平均 prefix NLL 选出；
- Serial 的 500M 最优，从 {6e-4、1.2e-3}（均已有）中选出；
- 定义 Δ = P_best − S_best（两个 seed 的平均尾部 NLL）。
- 需披露：Serial 在 500M 下没有测试 2.4e-3。原因是在 100M 网格中 2.4e-3 对 Serial 已经偏高，而训练越长，最优 lr 通常越低。

**解读规则**：
- Δ ≤ 0 → 500M 下 Serial 的领先来自配方；
- Δ ≥ +0.010 且两个 seed 均为正 → 训练更长时，Serial 确实有小幅优势；
- 其他情况 → 无可靠差异。

**预测：**

| 编号 | 预测内容 |
| :--- | :--- |
| A2.1 | Parallel 在 lr 1.2e-3 下的两 seed 平均尾部 NLL 低于 lr 2.4e-3 下的（3.1939） |
| A2.2 | \|Δ\| < 0.010 |

## 2. 模型尺寸扫描（100M tokens）

**模型**：深度固定为 8 层，`d_ff = 2.75 · d`，head_dim 固定为 64。

| 尺寸 | d_model | n_heads | d_ff | 参数量（约） | 每参数 token 数（约） |
| :---: | :---: | :---: | :---: | :---: | :---: |
| d256 | 256 | 4 | 704 | 8M | 12 |
| d512（已有） | 512 | 8 | 1408 | 30M | 3.3 |
| d768 | 768 | 12 | 2112 | 64M | 1.6 |

**调参规则**：
- `warmup = 300`，`min_lr = lr / 10`；
- seed 42 网格：d256 的 lr ∈ {1.2e-3, 2.4e-3, 4.8e-3}，d768 的 lr ∈ {6e-4, 1.2e-3, 2.4e-3}；两种结构都跑；
- 每个 (尺寸, 结构) 按 seed-42 的 prefix NLL 选出最优格。若最优格在网格边缘，则向外扩展一档 lr（×2 或 ÷2），最多扩展一次；
- 每个 (尺寸, 结构) 的最优格再补跑 seed 123。主结果为两个 seed 的平均尾部 NLL；
- 需披露：为节省算力，这里按 seed 42 单独选格，比补充说明 1 中"两 seed 平均"的规则更宽松。

**预测：**

| 编号 | 预测内容 |
| :--- | :--- |
| B1 | 每个尺寸下，Parallel 的最优 lr ≥ Serial 的最优 lr |
| B2 | 调优后 P − S 随每参数 token 数单调变化：d768 ≤ d512（−0.075）≤ d256。即模型越大、每参数 token 越少，Parallel 越占优 |

## 3. 首尾串行的 hybrid（第 0、1、7 层串行）

**设置**：
- 100M 下，lr ∈ {1.2e-3, 2.4e-3}，`warmup = 300`，seed 42 与 123；
- 按两个 seed 的平均 prefix NLL 选格；
- 在选出的格上跑 500M，seed 42 与 123。

**预测：**

| 编号 | 预测内容 |
| :--- | :--- |
| C1 | 500M 下 hybrid 的两 seed 平均尾部 NLL ≤ Serial（3.1799）+ 0.005 |
| C2 | 100M 下 hybrid 的两 seed 平均尾部 NLL ≤ Parallel（3.536）+ 0.020 |

## 4. 稳健性检查（100M，各自最优配方，不重新调参）

- **第 3 个 seed（seed 7）**：Serial `(1.2e-3, 300)` 与 Parallel `(2.4e-3, 300)`。
  - **C3**：seed 7 上 Parallel 仍然更好。
- **残差缩放初始化**：将 `wo` 和 `w2` 的初始化标准差设为 0.02 / √(2 · n_layers)，其余保持不变。设置为 seed 42 与 123，lr 沿用原最优，不重新调。
  - **C4**：两个 seed 上 Parallel 仍然更好。

## 执行记录（2026-12-09，提交作业时补充；以上内容未做修改）

- 提交双卡作业时被拒绝：`gpu` 分区规定每个作业最多 1 张卡（`partition gpu allows only 1 GPU(s) per job`），且每个用户同一时间只能提交一个作业。
- 因此 **0b 双卡 all-reduce 通信微基准未执行**。报告中关于张量并行通信的论点只引用文献和原理分析，不提供实测数据。
- 其余实验不变，改为在单卡上依次运行：先跑第 1 节（500M）、第 3 节（hybrid）、第 4 节（残差初始化），再跑第 2 节（尺寸扫描），最后跑 seed 7。实验设计、选格规则和预测均未改动。
