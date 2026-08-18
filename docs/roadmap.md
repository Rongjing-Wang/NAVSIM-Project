# VAR 提分路线（讨论总结）

## 0. 现状

| 项目 | 状态 |
|---|---|
| Stage 1 VLA | BLOCKED（`internvl_finetune.json` 全是 `/path/to/...` 占位符），改用 ReCogDrive released VLM cache |
| Stage 1.5 cache | 只在自己训 VLA 后才需要（navtrain ~863 GB） |
| Stage 2 AE | 在跑，AR + DiT + scorer from scratch |
| Stage 3 RL | SKELETON，`losses/grpo_loss.py` 不存在，脚本自己拒绝启动 |

navtest 实测（`stage2_navtrainval_9485.ckpt`）：

- 64 proposal 组内均值 **0.8243**
- scorer 选中 **0.9485**
- oracle（组内最优） **0.9947**
- **gap = 0.046**

关键含义：0.9485 ≈ 94.85 ≈ SimWAM 报的 Human Agent 94.8。**已经追平人类参考**，而且 pool 里 99.5% 的场景已经存在一条近乎完美的轨迹。所以瓶颈不是"看得更清楚"，是**选择 / 兜底**。

## 1. 为什么暂缓 VLA + WM 路径

- SimWAM 的 +3.7（86.6 → 90.3）来自一个视觉贫乏的 baseline：单前视 384×672、无 lidar、无 VLM、无 proposal pool。VAR 已经有 4 camera DINOv2 + lidar BEV + 2B VLM hidden states，这份信息大概率已经在了。
- 注意无效推理：**"SimWAM 只有 91.5 分所以帮不了我" 是错的**——一个技术的边际价值不由它所在论文的绝对分决定。真正的理由是上一条：baseline 不缺信息。
- SimWAM 的 video expert 是**辅助监督**，不是 world model；它能在推理时丢掉，只因为 Isolated mask 让 action token 只看第一帧（干净、永远可得）的 video token。
- Table 3 已证明改 mask 无收益：Bidirectional 90.2 / Action→video 90.1 / **Isolated 90.3**。三者同噪声内 ⇒ Isolated 是免费午餐，不是取舍。想让 action-conditioned world modelling 真起作用，需要干净条件 + 没有未来帧泄漏 ego 轨迹 + 反事实负样本，这三条 SimWAM 都不满足。
- CoWorld-VLA 的做法是**把冻结 teacher（Wan2.2 / V-JEPA2 / VGGT / GT traj）蒸馏进 VLM 的 token 空间**，不是注意力混合。但它的插入点是 VLM——VAR 的 VLA 是冻结 + 缓存的，这个点不可达。可达的类比是往 AE 的 `scene_features` 上蒸馏，所以排在最后（Step 4）。

## 2. 0.046 的两个竞争假设

- **(a)** scorer 到了信息 / 容量上限。
- **(b)** 目标函数错了：前四次 RL 分别错在跨条件归一化、hinge、RWR 收缩。

四次失败的数字：selector 0.9326 / 0.9442 / 0.9460；pool RWR 0.9348（`rwr_loss` 0.026→0.031，navtest 只动 −0.0002）。

(b) 的诊断本身是对的，但 **"之前的目标函数错了" ≠ "换对了就能吃回 0.046"**。两者不互斥，判据是 **0.046 的形状**：PDMS 是乘法的（`NC × DAC × weighted-avg(EP, TTC, C)`），一次碰撞或压线直接归零，所以损失很可能集中在几百个灾难 token 上，而不是均匀摊开。

- 集中 → 不是排序问题，是兜底问题，**任何** RL 目标都碰不到；一个监督式 collision/DAC **拒绝过滤器**放在 argmax 之前就能拿走。
- 均匀 → (b) 成立，上 DDPO。

## 3. 怎么做

### Step 0 — 离线诊断（零 GPU，先做完再谈别的）

数据源已经有了：`tools/run_diag_oracle.sh` 写出的
`<output>/navsim1_pdm_scores/<exp>/<ts>_proposal_scores.pkl`
= `{token: {true_scores [64], proposal_logits [64], true_subscores [64, 6]}}`

四个数字：

1. `oracle@k`，k = 1..64 —— 曲线在哪里饱和，决定 pool 该多大。
2. 每 token 的 `oracle − selected` 直方图 —— 均匀 0.046，还是 95% 为 0 / 5% ≈ 0.9？
3. 对 gap > 0 的 token 做子分数归因（用 `true_subscores`）—— 丢在 NC / DAC / EP / TTC 哪一项？
4. scorer 排第 2 / 3 / 5 的 proposal 的**真实**分数。

**判据（Step 0 的 gate）**

- rank-2 均值 ≈ 0.945（和 selected 差不多）→ scorer 基本排对了，损失来自罕见灾难性误选 → 走**安全过滤器**，不碰 RL。
- rank-2 均值 ≈ 0.97（明显高于 selected）→ scorer 系统性排错 → 走 **DDPO / 重训 scorer**。

### Step 1 — `diffusion_delta_scale` sweep

DiT 扩散的是 residual：`Δ = GT − proposal`，解码为 `proposals + pred_normed * delta_scale`（`decoders/decoder_traj/dit.py:339-343`）。`delta_scale` 固定 1.0，**它才是真正限制可达集的东西**，不是 AR head。扫 0.5 / 1.0 / 2.0。

### Step 2 — Stage 3 写成 DDPO（仅当 Step 0 gate 指向它）

- 算法名要说对：`diffusion_type: "ddim"` 对应的是 **DDPO**（Black et al. 2023, arXiv 2305.13301），需要设 η > 0 让每步变成可处理的高斯。**FlowGRPO 只在切到 flow matching 后才适用**。
- **group 定义要改**：64 个 proposal 是 64 个不同的**条件（mode）**，不是一个 policy 的 64 个样本。跨 proposal 归一化会把"模式好坏"混进"精修好坏"——这就是前几次失败的根因。正确做法是 **within-proposal group**：每个 proposal 采 K 次，组内归一化 ⇒ 每个场景 64×K 个 reward 样本（SimWAM 只有 8 个）。
- 损失照 SimWAM 的形状：`policy_loss + 0.1 * bc_loss`，没有 IL 项，没有显式 KL（`approx_kl` 只做诊断）。`bc_loss = -E_{x~ref}[log π_θ(x)]` 是 forward-KL 的 MC 估计，mode-covering，因此保守。
- **联合训 DiT + scorer**。只训 DiT 会让冻结 scorer 在一个漂移了的 pool 上选，这正是 RWR 那次"pool 涨了、navtest −0.0002"的成因。
- **gate 只看 `selected`，不看 pool 均值也不看 oracle**。部署指标是 `selected`，适度的 pool 收缩可以接受。
- Hard subset 要自筛：照 SimWAM 的做法，用 Stage 2 checkpoint 跑一遍 navtrain，取 PDM score 落在 `[0, 0.9)` 的 token 做一个新 yaml（SimWAM 的 `navtrain_hardsub.yaml` 就是这么来的，17389 个 token）。目的是让组内 reward 方差非零，否则 advantage 恒为 0。

### Step 3 — `use_vlm_feature_cache: false` 消融（可与 Step 2 并行）

这一个实验决定整个 VLA / WM 分支值不值得做：把 VLM 特征关掉，看掉多少分。掉得少 ⇒ VLM 的信息是冗余的 ⇒ Step 4 和自训 VLA 都不用做。

### Step 4 — 往 `scene_features` 上挂辅助头（最后做）

条件未来预测 / V-JEPA 特征蒸馏。这是 CoWorld-VLA 思想在 VAR 上唯一可达的形式。VAR 其实已经有同类机制（`losses/task_loss.py` 里 Hungarian-matched agent detection + BEV semantic），只是在当前帧的 BEV 空间。

## 4. 明确不要做

- **不要删 AR head**。64 个满足运动学的 mode 是 oracle 0.9947 的来源；diffusion 是 mode-seeking 的，删了会塌到单模。正确的重构是：AR 免费提供 64 个条件，让 within-proposal group 拿到 64×K 个 reward 样本。
- **不要搬 MoT + video expert**。架构不匹配、算力不划算、视觉通路重复，而且 Table 3 已证明 mask 改动无收益。
- **不要联合训 VLA**。SimWAM 的免费午餐不能迁移：那里的 video expert 推理时可丢，而 VAR 的 VLA 是推理时必需的编码器。
- **Step 0 的数字出来之前，不要再直接攻 selection**。四次已经证明盲攻的代价。
