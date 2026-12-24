# `deeph-metal` 课题重构执行任务书（Claude Code 专用规范）

> **目标读者**：在本仓库自动执行代码重构、DFT 数据生产、等变模型训练与物理评测的 Claude Code 智能体。
> **核心定位**：彻底砍掉前期过度工程化的集群调度器与已被证伪的“无真值挑错”支线，将项目重构为一篇冲击 **PRB / PRL / npj Computational Materials** 或 **NeurIPS / ICLR AI4Science** 的硬核凝聚态物理 + 机器学习方法论文：
> **《Fermi-Surface-Consistent Machine Learning Hamiltonians for Metals: Lindhard-Screened Nonlocal Equivariance and Debiased Stochastic Response Training》**

---

## 0. 最高纪律红线（违反任一条即视为任务失败）

1. **严禁过度工程（Anti-Overengineering）**：
   - **禁止**编写任何自定义作业调度器、SQLite 租约库、GPU 计费账本、守护进程或故障注入框架。
   - 所有集群提交脚本（`w003` 的 PBS 脚本、`sczd420` 的 Slurm 数组脚本）单文件不得超过 **60 行**。
2. **严禁破坏物理对称性（Symmetry & Gauge First）**：
   - 任何新增或修改的神经网络模块，在启动训练前**必须**通过严格的三维正常旋转 + 空间反演 $O(3)$ 等变单测（FP64 相对误差 $\le 10^{-10}$，FP32 相对误差 $\le 10^{-5}$）以及全局规范协变单测（$\Phi_i \to \Phi_i + c \implies H \to H + cS$）。
3. **算力与数据合规边界（Data & Cluster Governance）**：
   - **彻底禁用 `papp-gpu-bz`**：严禁 SSH 连接 `papp-gpu-bz`，严禁读取、拷贝或引用 `/small_file/home/deeph/` 下的任何组内私有数据或权重。
   - **100% 自产公开数据**：所有训练与评测数据统一由 **24 个 CPU 节点（`w003`）** 基于公开晶体结构（基本晶体构型 / Materials Project / JARVIS-DFT）通过 OpenMX 3.9 自算生成，确保可合法打包上传至 **Colab Pro+（2000 CU，A100 80GB）** 并在论文发表时完整开源。
   - **`sczd420`（5 × RTX 4090 24GB）共享集群铁律**：sbatch 脚本必须使用 `#SBATCH --gpus=1`（严禁写 `--gres=gpu:1`），**严禁包含 `--mem=` 参数**（会被集群 Lua 插件拒绝），**严禁触碰或取消任何 `jyt_*` 或非本人提交的作业**。
4. **科学防泄漏底线（Scientific Hygiene）**：
   - 所有数据集必须按**母结构（parent structure / composition-prototype）**分组划分 `train / val / locked_test`，生成 `split.json` 并记录 SHA-256。
   - 在 Phase 5 冻结全部超参数、模型架构与随机种子之前，任何训练、选模或消融脚本读取 `locked_test` 必须直接抛出 `PermissionError`。

---

## 1. 仓库外科手术：瘦身与目标目录架构（Phase 0）

### 1.1 立即归档冻结的旧代码
使用 `git mv` 将以下与新主线无关的历史包袱统一移入 `archive/v1_legacy/`（保留 Git 历史与 `reports/` 下的历史报告备查，但不再导入或维护）：
- 调度与账本系统：`src/deeph_metal/campaign/`、`tests/test_campaign.py`、`tools/campaign.py`、`configs/campaign.yaml`
- 已证伪的非等变网络：`src/deeph_metal/models/`、`tests/test_models.py`、`tools/run_p1_experiments.py`、`runs/p1_jax/`
- 已停止扩展的无真值双模型挑错支线：`src/deeph_metal/experiments/`、`src/deeph_metal/physics/pair_response.py`、`src/deeph_metal/physics/pair_response_gpu.py`、`tests/test_bc_*.py`、`tools/run_bc.py`、`tools/bc_*.py`、`configs/bc_v1.yaml`

### 1.2 重构后的精简代码树（核心代码控制在 2,000 行以内）
```text
deeph-metal-github/
├── CLAUDE_RESEARCH_SPEC.md          # 本任务书
├── pyproject.toml
├── configs/
│   ├── datasets.yaml                # 三大金属数据集生成参数与母结构划分规则
│   └── experiments.yaml             # 架构四级消融 + 损失五臂对比固定超参
├── src/deeph_metal/
│   ├── io/
│   │   └── openmx.py                # 多元素 OpenMX 输入生成与 overlap.h5 / H0.h5 / H_scf.h5 读写
│   ├── equiv/
│   │   ├── blocks.py                # 多元素变维度轨道块 (Z_i, Z_j) <-> e3nn irreps 正交映射
│   │   ├── lindhard.py              # 周期性超胞解析 Lindhard / Yukawa / QEq 非局域金属屏蔽层
│   │   ├── model.py                 # MetalDeepHE3 = H^(0) + 局域 DeepH-E3 + Lindhard 屏蔽头
│   │   └── losses.py                # memmap 流式双独立 k 批抽样无偏占据响应损失 + 基线损失
│   └── physics/
│       ├── spectral.py              # 保留现有 FP64 Löwdin 广义本征求解与费米能级二分求解器
│       └── observables.py           # 既有 5 项指标 + 解析电导率 σ/τ0、等离子体频率 ω_p、χ0(q)、径向势 ΔV(r)
├── scripts/
│   ├── dft_w003/                    # w003 (24 CPU 节点 PBS) OpenMX 数据生成与 SCF 初猜回代测速脚本
│   ├── train_sczd/                  # sczd420 (5 × RTX 4090) 单纯形 Slurm 数组训练脚本 (<= 50 行)
│   └── colab_a100/                  # Colab A100 80GB 自包含训练/大超胞推断导出包构建脚本
└── tests/
    ├── test_multispecies_equiv.py   # 多元素 + Lindhard 层的 O(3) 旋转/反演等变与规范协变单测
    ├── test_debiased_kloss.py       # 双抽样随机 k 损失梯度无偏性 (对比全 k 网格精确梯度) 蒙特卡洛单测
    └── test_transport_observables.py# 解析能带群速度 vs 中心有限差分 (< 1e-7) 与自由电子气等离子体频率单测
```

---

## 2. 三大真金属物理数据集生产（Phase 1 · `w003` 24 个 CPU 节点）

放弃仅含单质小应变的玩具设定。在 `w003`（PBS 队列 `cmt`）上用 OpenMX 3.9（PBE 泛函，与 DeepH-v1 兼容的 PAO 基组，关闭自旋极化与 SOC 以聚焦巡游电子屏蔽与费米面耦合本质）并行构建以下三个数据集。

**关键要求**：每个结构必须输出**三份矩阵**——重叠矩阵 `overlap.h5`（$S$）、**单步非自洽中性原子叠加哈密顿量 `hamiltonian_0.h5`（$H^{(0)}$，`scf.maxIter=1`，耗时不足完整 DFT 的 3%）**、以及完全自洽收敛的 `hamiltonian.h5`（$H^{\text{SCF}}$，能量收敛阈值 $10^{-7}\text{ Ha}$）。

### 2.1 数据集 A：`Metal-Defect-Screening`（实空间金属屏蔽与 Friedel 振荡试金石）
- **物理目的**：直接证明纯局域 `DeepH-E3` 在截断半径 $R_c$ 外归零、未屏蔽 $1/r$ 静电头在金属中过屏蔽，而 Lindhard 屏蔽头能跨越截断半径复现 Friedel 振荡。
- **体系设计**（覆盖典型 $sp$ 自由电子金属与 $d$ 带过渡金属：**Al、Cu、Nb**）：
  - **训练集与验证集**：$2\times 2\times 2$ 与 $3\times 3\times 3$ 超胞（16–108 原子），包含完美晶格应变 + 热微扰、单空位（vacancy）、以及典型替位杂质（Al 中掺 Mg/Si，Cu 中掺 Ni/Zn，Nb 中掺 Zr/Mo）加局域弛豫微扰；每种主体金属约 180 个构型（共约 540 个构型，按缺陷类型+应变母结构分组）。
  - **锁定大超胞外推测试集（`locked_test`）**：$4\times 4\times 4$ 与 $5\times 5\times 5$ 大超胞（108–250 原子，晶胞边长 $14\text{--}20\text{ \AA}$，远超局域消息传递半径 $R_c \approx 7\text{ \AA}$），含孤立单空位、孤立替位杂质及双金属平面界面（Al/Cu），共 45 个大超胞构型，用于评测距缺陷中心 $r \in [0, 15\text{ \AA}]$ 的实空间在位能偏移曲线 $\Delta V_i(r)$。

### 2.2 数据集 B：`Kagome-CsV3Sb5`（费米面范霍夫奇点与 CDW 畸变试金石）
- **物理目的**：$\text{CsV}_3\text{Sb}_5$ 在费米能级附近存在多个尖锐的鞍点范霍夫奇点（vHS），且发生 $2\times 2\times 2$ 电荷密度波（Star-of-David 与 Tri-hexagonal）畸变时会打开数个至数十 meV 的部分费米面能隙。传统实空间 H-MAE 哪怕低至 2 meV，也会算错 vHS 峰值位置与嵌套极化率 $\chi_0(\mathbf{Q}_M)$。
- **体系设计**：
  - 采集原胞应变/声子微扰构型（80 个）、$2\times 2\times 1$ 与 $2\times 2\times 2$ 超胞从正常态到 Star-of-David / Tri-hexagonal 连续插值路径及随机热声子叠加构型（240 个，按畸变振幅与母相分组为 `train / val / locked_test`）。

### 2.3 数据集 C：`Alloy-5Elem`（多元素过渡金属合金泛化集）
- **物理目的**：验证多元素变轨道维度下跨化学组分的迁移精度与电导率预测可靠性。
- **体系设计**：在 `Al-Cu-Ti-V-Nb` 五元素空间内，从 Materials Project / JARVIS 选取全部稳定及亚稳金属间化合物原胞/超胞（约 120 个母晶体），每个母晶体生成 6 个应变 + 随机热位移微扰构型（共约 720 个构型，按母晶体化学式与空间群严格分组划分 `train / val / locked_test`）。

---

## 3. 核心算法与架构实现规范（Phase 2 & Phase 3）

### 3.1 多元素变维度适配器与 $H^{(0)}$ 残差主干（`equiv/blocks.py` & `equiv/model.py`）
现有 `equiv/io.py` 与 `equiv/model.py` 硬编码了 `num_species=1`。必须按如下方式扩展为通用多元素架构：
1. **多元素对 Wigner-3j 映射**：给定数据集中各元素的角动量列表字典 `orbital_map: dict[int, list[int]]`（键为原子序数 $Z$），对任意有序元素对 $(Z_a, Z_b)$ 构造正交 Clebsch–Gordan 投影矩阵 $C^{(Z_a, Z_b)} \in \mathbb{R}^{(n_a n_b) \times d_{ab}}$。
2. **统一等变读出通道**：取所有有序元素对所需不可约表示在每个 $(l, p)$ 上的最大重数作为 `DeepH-E3` 的 `irreps_out_edge`，传入 `num_species=len(species_set)` 与节点种类索引 `x`。前向输出后按每条边 $e=(i \to j, \mathbf{R})$ 的种类对 $(Z_i, Z_j)$ 切片并右乘 $(C^{(Z_i, Z_j)})^\top$ 还原为形状 `(no_i, no_j)` 的矩阵块（使用扁平偏移数组 `block_ptr` 存储变长块，避免无谓零填充显存浪费）。
3. **厄米性与初猜残差分解**：
   $$H_e = H_e^{(0)} + \Delta H_e^{\text{SR-E3}} + \Delta H_e^{\text{LR}}, \qquad H_e \leftarrow \frac{1}{2}\left(H_e + H_{\text{rev}(e)}^\top\right)$$
   保留开关 `--prior {h0, spline2c, none}` 以便干净消融 $H^{(0)}$ 的独立贡献。

### 3.2 解析 Lindhard 非局域金属屏蔽等变层（`equiv/lindhard.py`）
这是架构层面的核心原创模块，必须在同一套代码内通过配置开关支持 **4 级严格物理消融**（`none` / `coulomb_qeq` / `yukawa_tf` / `lindhard`）：

1. **等变节点标量预测**：从 `DeepH-E3` 最后一层的节点标量不变特征 $h_i^{(0e)}$ 通过轻量 MLP 预测：
   - 原子有效电负性驱动 $\chi_i \in \mathbb{R}$；
   - 局域化学硬度（逆局域态密度压缩率）$u_i = \operatorname{softplus}(\tilde{u}_i) + u_{\min} > 0$（默认 $u_{\min} = 0.05\text{ Ha}$）；
   - 按元素与角动量壳层 $(Z, \ell)$ 索引的轨道屏蔽耦合系数 $\alpha_{Z, \ell} = 1 + \tanh(\tilde{\alpha}_{Z, \ell})$（同一壳层内所有磁量子数 $m = -\ell \dots \ell$ 共享同一标量 $\alpha_{Z,\ell}$，由 Schur 引理严格保证 $O(3)$ 等变性！）；
   - 晶胞级平均不变特征预测有效 Thomas–Fermi 屏蔽波矢 $k_{\text{TF}} = \operatorname{softplus}(\tilde{k}_{\text{TF}})$ 与有效费米波矢 $k_F = \operatorname{softplus}(\tilde{k}_F) + 0.2\text{ \AA}^{-1}$。
2. **高斯展宽倒空间 Lindhard 格林函数核**：
   为赋予局域原子轨道有限空间展宽 $\sigma_{Z_i}$（可学习或初始化为共价半径尺度 $\approx 0.9\text{ \AA}$）并保证倒格矢求和指数收敛，在晶胞体积 $\Omega$、非零倒格矢 $0 < |\mathbf{G}| \le G_{\max}$（默认 $G_{\max} = 4.5\text{ \AA}^{-1}$）上构造对称核矩阵：
   $$J_{ij}^{\text{LR}} = \frac{1}{\Omega} \sum_{0 < |\mathbf{G}| \le G_{\max}} \frac{4\pi \, \exp\!\left[-\frac{1}{2}(\sigma_{Z_i}^2 + \sigma_{Z_j}^2) G^2\right]}{G^2 + k_{\text{TF}}^2 \, \Pi_\gamma\!\left(\frac{G}{2k_F}\right)} \cos\!\left(\mathbf{G} \cdot (\mathbf{r}_i - \mathbf{r}_j)\right)$$
   其中平滑化三维 Lindhard 静态极化函数（含有限温度/Dingle 阻尼正则项 $\gamma = 0.015$ 以保证在 $x = 1$ 处对 $k_F$ 一阶导数连续有界，同时完整保留 $q = 2k_F$ Kohn 奇异折点以产生实空间 $\cos(2k_F r)/r^3$ Friedel 振荡）定义为：
   $$\Pi_\gamma(x) = \frac{1}{2} + \frac{1 - x^2}{8x} \ln\!\left(\frac{(1 + x)^2 + \gamma^2}{(1 - x)^2 + \gamma^2}\right)$$
   - 当模式为 `coulomb_qeq` 时：强制 $k_{\text{TF}} = 0$（退化为绝缘体未屏蔽 $1/r$ 高斯 Ewald 静电平衡）；
   - 当模式为 `yukawa_tf` 时：强制 $\Pi_\gamma(x) \equiv 1$（退化为单调指数衰减的 Thomas–Fermi 屏蔽，无 Friedel 振荡）；
   - 当模式为 `lindhard` 时：启用完整 $\Pi_\gamma(G / 2k_F)$。
3. **总电荷守恒 KKT 求解与非正交基投影**：
   在全胞电中性约束 $\sum_{i=1}^{N_{\text{atom}}} \delta q_i = 0$ 下最小化二次型能量 $\sum_i \chi_i \delta q_i + \frac{1}{2}\sum_i u_i \delta q_i^2 + \frac{1}{2}\delta\mathbf{q}^\top J^{\text{LR}} \delta\mathbf{q}$，即用 FP64 `torch.linalg.solve` 解 $(N_{\text{atom}}+1)$ 维对称线性方程组：
   $$\begin{pmatrix} \operatorname{diag}(\mathbf{u}) + J^{\text{LR}} & \mathbf{1} \\ \mathbf{1}^\top & 0 \end{pmatrix} \begin{pmatrix} \delta\mathbf{q} \\ \mu_{\text{LR}} \end{pmatrix} = \begin{pmatrix} -\boldsymbol{\chi} \\ 0 \end{pmatrix}$$
   求得长程屏蔽在位电势 $\boldsymbol{\Phi} = J^{\text{LR}} \delta\mathbf{q}$，最后对称投影至每条边的重叠矩阵块：
   $$\left(\Delta H_e^{\text{LR}}\right)_{\mu\nu} = \frac{1}{2}\left(\alpha_{Z_i, \ell_\mu} \Phi_i + \alpha_{Z_j, \ell_\nu} \Phi_j\right) \left(S_e\right)_{\mu\nu}$$

### 3.3 双独立抽样无偏随机 $k$ 点线性响应损失（`equiv/losses.py`）
彻底废弃将全 $k$ 网格本征向量全部塞入 GPU 显存的旧 `Ref` 实现，改为**离线磁盘 `memmap` 预处理 + 训练时每结构仅流式读取 $2m$ 个 $k$ 点（默认 $m=4$）的无偏估计器**：

1. **离线预处理缓存（磁盘存储，不占常驻显存）**：
   对每个训练结构在密集 $k$ 网格（如按晶胞大小自适应选取使等效超胞边长 $\ge 35\text{ \AA}$ 的半布里渊区网格）做一次 FP64 广义本征分解 $H_k^* V_k = S_k V_k \operatorname{diag}(\varepsilon_k^*)$，求得真值费米能 $\mu^*$，将 `V_k`（`complex64`）、相对能级 `e_k = eps_k - mu*`（`float32`）存入磁盘 `.npy`（`mmap_mode="r"`），并额外保存两个精确全局标量与每个 $k$ 点的核范数采样权重：
   $$D^* = \sum_{k=1}^{N_k} w_k \sum_n f'_{k,n}, \qquad M_2^* = \sum_{k=1}^{N_k} w_k \sum_n (f'_{k,n})^2, \qquad p_k = 0.9 \, \frac{w_k \|G_k\|_F}{\sum_q w_q \|G_q\|_F} + 0.1 \, w_k$$
   其中 $G_{k,mn} = f[\varepsilon_{k,m}^* - \mu^*, \varepsilon_{k,n}^* - \mu^*]$ 为连续跨简并差商核，防御性混合权重 `0.1` 保证重要性比率 $w_k / p_k \le 10$ 严格有界。
2. **双独立小批量无偏损失公式（核心算法原创点）**：
   每个训练步对结构独立抽取两个大小为 $m$ 的 $k$ 点索引批次 $\mathcal{K}_1, \mathcal{K}_2 \stackrel{\text{i.i.d.}}{\sim} p$，仅将这 $2m$ 个 $k$ 点的 $V_k$ 传上 GPU，计算正交基残差 $B_k(\theta) = V_k^\dagger (H_k(\theta) - H_k^*) V_k$。对 $b \in \{1, 2\}$ 分别定义三个单批无偏统计量：
   $$\widehat{S}_b^{(2)} = \frac{1}{m} \sum_{k \in \mathcal{K}_b} \frac{w_k}{p_k} \|G_k \circ B_k\|_F^2, \qquad \widehat{\Delta\mu}_b = \frac{1}{m D^*} \sum_{k \in \mathcal{K}_b} \frac{w_k}{p_k} \sum_n f'_{k,n} \operatorname{Re} B_{k,nn}, \qquad \widehat{C}_b = \frac{1}{m} \sum_{k \in \mathcal{K}_b} \frac{w_k}{p_k} \sum_n (f'_{k,n})^2 \operatorname{Re} B_{k,nn}$$
   构造**严格无偏双抽样响应损失**：
   $$\widehat{\mathcal{L}}_{\text{resp}}^{\text{unbiased}}(\theta) = \frac{1}{N_{\text{orb}}} \left[ \frac{\widehat{S}_1^{(2)} + \widehat{S}_2^{(2)}}{2} - \left(\widehat{\Delta\mu}_1 \widehat{C}_2 + \widehat{\Delta\mu}_2 \widehat{C}_1\right) + M_2^* \, \widehat{\Delta\mu}_1 \widehat{\Delta\mu}_2 \right]$$
   - **必过数学单测（`tests/test_debiased_kloss.py`）**：由于 $\mathcal{K}_1 \perp \mathcal{K}_2$，必须用随机扰动哈密顿量在 $m=2$ 下跑 $10^4$ 次蒙特卡洛采样，验证 $\mathbb{E}[\nabla_H \widehat{\mathcal{L}}_{\text{resp}}^{\text{unbiased}}]$ 与全网格精确梯度 $\nabla_H \mathcal{L}_{\text{resp}}^{\text{full}}$ 的误差随 $T^{-1/2}$ 收敛至 $0$（$< 5\times 10^{-4}$），同时对比证明单批直接代入 $(B_{k,nn} - \widehat{\Delta\mu}_1)^2$ 存在不可消除的常数偏差，以及朴素 $|f'_k|$ 重要性采样的梯度方差显著高于 $\|G_k\|_F$ 采样。

---

## 4. 下游真物理可观测量评估器（Phase 2 · `physics/observables.py`）

彻底告别“用占据近似训练、只拿占据误差 `E_occ` 报喜”的同义反复。在保留现有 5 项基础谱指标（`E_W`、`E_occ`、`E_sub`、`E_pop`、`E_DOS`）的同时，必须在 `physics/observables.py` 中实现以下四类凝聚态物理硬指标：

1. **非正交基解析能带群速度与玻尔兹曼输运张量**：
   在广义本征问题 $H_{\mathbf{k}} \psi_{n\mathbf{k}} = \varepsilon_{n\mathbf{k}} S_{\mathbf{k}} \psi_{n\mathbf{k}}$（满足 $\psi_{n\mathbf{k}}^\dagger S_{\mathbf{k}} \psi_{m\mathbf{k}} = \delta_{nm}$，即 $\psi_{n\mathbf{k}} = S_{\mathbf{k}}^{-1/2} u_{n\mathbf{k}}$）下，计入重叠矩阵 Pulay 导数项的解析群速度为：
   $$\hbar v_{n\mathbf{k},\alpha} = \frac{\partial \varepsilon_{n\mathbf{k}}}{\partial k_{\text{cart},\alpha}} = \operatorname{Re}\!\left[ \psi_{n\mathbf{k}}^\dagger \left( \frac{\partial H_{\mathbf{k}}}{\partial k_{\text{cart},\alpha}} - \varepsilon_{n\mathbf{k}} \frac{\partial S_{\mathbf{k}}}{\partial k_{\text{cart},\alpha}} \right) \psi_{n\mathbf{k}} \right]$$
   其中 $\frac{\partial M_{\mathbf{k}}}{\partial k_{\text{cart},\alpha}} = i \sum_{\mathbf{R}} (\mathbf{R}_{\text{lat}}\mathbf{A})_\alpha e^{i 2\pi \mathbf{k}_{\text{frac}} \cdot \mathbf{R}_{\text{lat}}} M(\mathbf{R})$（与 Bloch 组装相位约定严格一致，**必须在单测中与中心有限差分 $\delta k = 10^{-5}\text{ \AA}^{-1}$ 对照误差 $\le 10^{-7}\text{ eV}\cdot\text{\AA}$**）。由此计算：
   - **Drude 等离子体频率张量** $\hbar^2 \omega_{p,\alpha\beta}^2 = \frac{4\pi e^2}{\Omega} \sum_{\mathbf{k}, n} w_{\mathbf{k}} g_s (-f'_{n\mathbf{k}}) (\hbar v_{n\mathbf{k},\alpha})(\hbar v_{n\mathbf{k},\beta})$（单位 $\text{eV}^2$，不依赖弛豫时间假设）相对误差；
   - **化学势扫描电导率曲线** $(\sigma_{\alpha\beta}/\tau_0)(\mu + \delta\mu)$（$\delta\mu \in [-0.25, +0.25]\text{ eV}$）的曲线 $L_1$ 相对误差（专门捕捉 $\text{CsV}_3\text{Sb}_5$ 范霍夫奇点输运反常）。
2. **静态电子极化率 / 费米面嵌套函数 $\chi_0(\mathbf{q})$**：
   在规则 $k$ 网格上对高对称波矢路径（特别是 Kagome 布里渊区边界 CDW 波矢 $\mathbf{Q}_M$）计算：
   $$\chi_0(\mathbf{q}) = -\frac{g_s}{\Omega} \sum_{\mathbf{k}, m, n} w_{\mathbf{k}} \frac{f(\varepsilon_{m, \mathbf{k}+\mathbf{q}} - \mu) - f(\varepsilon_{n, \mathbf{k}} - \mu)}{\varepsilon_{m, \mathbf{k}+\mathbf{q}} - \varepsilon_{n, \mathbf{k}}}$$
   简并处自动回退至差商公式 `divided`，避免 $0/0$ 数值发散。
3. **缺陷远场径向实空间在位势曲线 $\Delta V_i(r)$**：
   对 `Metal-Defect-Screening` 大超胞，提取每个原子 $i$ 的净在位能偏移 $\Delta V_i = \frac{\operatorname{Tr}((H_{ii} - H_{ii}^{\text{bulk}}) S_{ii})}{\operatorname{Tr}(S_{ii}^2)}$（扣除距缺陷最远壳层的体相均值以对齐全局零点），统计局域截断外区域（$r > R_c$）的包络 RMSE 与 Friedel 振荡相位相关系数。
4. **DFT 自洽场（SCF）热启动加速比（`scripts/dft_w003/scf_restart_bench.py`）**：
   将模型预测的实空间哈密顿量或对应密度矩阵导回 OpenMX 作为初猜，在 `w003` 上实测 20 个测试集大超胞达到 $10^{-7}\text{ Ha}$ 收敛所需的 SCF 迭代步数与挂钟时间，对比默认中性原子初猜的加速倍数。

---

## 5. 实验矩阵与三大算力池调度方案（Phase 4 & Phase 5）

### 5.1 核心对照实验矩阵（全部采用等墙钟时间预算 + 梯度范数自动对齐初始权重 $\lambda$）
1. **实验组 I（训练算法对比，固定主干为 `MetalDeepHE3`）**：
   - `L0`：纯实空间矩阵损失（`MAE + RMSE`）；
   - `L1`：实空间 + NextHAM 风格倒空间 $P/Q/PQ$ 分块损失（抽样 $2m=8$ 个 $k$ 点）；
   - `L2`：实空间 + 单批有偏响应损失 + 朴素 $|f'_k|$ 采样（复现方差爆炸与偏差反例）；
   - `L3`：**实空间 + 双独立抽样无偏随机 $k$ 响应损失 + $\|G_k\|_F$ 采样（本文算法）**；
   - `L4`（Colab A100 80GB 专跑理论上限）：实空间 + 全 $k$ 网格精确占据损失 / 全网格响应损失。
2. **实验组 II（物理屏蔽架构四级消融，固定最佳训练损失 `L3`）**：
   - `A0`：纯局域 `DeepH-E3`（`--lr-mode none`）；
   - `A1`：局域 + 未屏蔽 $1/r$ 高斯 Ewald 电荷平衡（`--lr-mode coulomb_qeq`，代表绝缘体静电范式）；
   - `A2`：局域 + 单调指数 Thomas–Fermi / Yukawa 屏蔽（`--lr-mode yukawa_tf`）；
   - `A3`：**局域 + 解析 Lindhard 金属屏蔽核（`--lr-mode lindhard`，本文完整架构）**；
   - 外加 $H^{(0)}$ 初猜消融（`--prior h0` vs `--prior spline2c`）。

### 5.2 三大算力池精准分工
- **`w003`（24 个 CPU 节点）**：Phase 1 全力生产三大 OpenMX 数据集与离线 `memmap` 缓存；Phase 5 跑高密 $24\times 24\times 24$（或超胞折合高密网格）参考输运指标与 OpenMX SCF 热启动加速测试。
- **`sczd420`（5 张 RTX 4090 24GB）**：主力跑完实验组 I（`L0–L3`）与实验组 II（`A0–A3`）的开发集筛选及胜出方案的 **3 随机种子确认**（5 张卡刚好一次并行跑完 5 个对比臂）。
- **Colab Pro+（2000 CU，A100 80GB）**：通过 `scripts/colab_a100/build_bundle.py` 将脱敏自算缓存打包为单个 `.tar.zst`（只含 `train` 与 `val`，测试集解锁前严禁打包 `locked_test`），在 A100 80GB 上运行显存密集的 `L4` 全网格精确谱损失上限基准，以及 Phase 5 解锁后的 250+ 原子大缺陷超胞与 $\text{CsV}_3\text{Sb}_5$ CDW 大体系推断。

---

## 6. Claude Code 分步交付里程碑与自检门禁（Gate Checklist）

请严格按以下顺序逐步推进，**每完成一步必须运行对应单测并把结果写入 `reports/v2_progress.md`，未过门禁严禁跳到下一步**：

- [ ] **Milestone 1（代码库瘦身与目录初始化）**：完成 `archive/v1_legacy/` 归档，清理失效导入，确保 `pytest -q` 在保留的 `tests/test_physics_eval.py` 与 `tests/test_prop_metrics.py` 上 100% 绿灯。
- [ ] **Milestone 2（多元素 `MetalDeepHE3` + Lindhard 层 + 对称性门禁）**：完成 `io/openmx.py`、`equiv/blocks.py`、`equiv/lindhard.py`、`equiv/model.py`，运行 `pytest -q tests/test_multispecies_equiv.py`：
  - 门禁：双元素（如 Al-Cu、Cs-V-Sb）随机图在任意三维正常旋转、空间反演（$\det R = -1$）下全模型（含 `lindhard` 头）FP64 等变误差 $\le 10^{-10}$、FP32 误差 $\le 10^{-5}$；单结构与 8 结构过拟合 H-MAE 分别 $\le 1.0\text{ meV}$ 与 $\le 2.5\text{ meV}$。
- [ ] **Milestone 3（双抽样无偏随机 $k$ 损失 + 解析输运评估器门禁）**：完成 `equiv/losses.py` 与 `physics/observables.py`，运行 `pytest -q tests/test_debiased_kloss.py tests/test_transport_observables.py`：
  - 门禁：蒙特卡洛梯度无偏性收敛斜率符合 $-0.5$（对数坐标）、单步峰值显存较全网格缓存下降 $\ge 85\%$；解析群速度与有限差分最大绝对偏差 $\le 10^{-7}\text{ eV}\cdot\text{\AA}$。
- [ ] **Milestone 4（`w003` 数据生产与质量审计）**：提交 PBS 批量脚本生成三大数据集（含 $S, H^{(0)}, H^{\text{SCF}}$），完成电子数守恒、重叠矩阵正定性与母结构防泄漏哈希审计（冻结 `split.json` 与 `split.sha256`）。
- [ ] **Milestone 5（开发集双实验组消融与 3 种子冻结）**：在 `sczd420` 5 × 4090 与 Colab A100 上完成实验组 I & II，仅根据 `val` 集配对 Bootstrap 统计冻结最终模型配置与超参。
- [ ] **Milestone 6（解锁 `locked_test` 与论文主图生成）**：显式解锁测试集，一次性跑出全部测试集表格与 5 张论文核心主图：
  1. **Fig. 1**：337 金属费米面误差传播机制图（证伪小能级间距论，展示 $R_{PQ}$ 跨带耦合与全局 $\Delta\mu$ 效应）；
  2. **Fig. 2**：随机 $k$ 采样梯度偏差-方差缩放定律与显存/吞吐量对比图（双抽样无偏 + $\|G_k\|_F$ vs 单批有偏 / $|f'_k|$ / 全网格上限）；
  3. **Fig. 3**：250 原子大金属缺陷超胞实空间在位势 $\Delta V(r)$ 随距离衰减与 **Friedel 振荡** 四级架构消融图（局域 vs $1/r$ QEq vs Yukawa vs Lindhard）；
  4. **Fig. 4**：Kagome 金属 $\text{CsV}_3\text{Sb}_5$ 在 CDW 畸变下的范霍夫奇点态密度、电导率谱 $\sigma(\mu)/\tau_0$ 与嵌套极化率 $\chi_0(\mathbf{Q}_M)$ 保真度对比图；
  5. **Fig. 5**：多元素合金跨组分泛化与回代 OpenMX 的 DFT SCF 收敛步数加速柱状图。
