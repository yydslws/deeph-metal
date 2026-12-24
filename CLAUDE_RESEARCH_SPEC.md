# `deeph-metal` 研究与代码执行规范（极简无门禁版）

> **研究主题**：面向金属体系的费米面自洽机器学习哈密顿量——解析 Lindhard 非局域金属屏蔽层 + 双独立抽样无偏随机 $k$ 点占据响应训练（`L3gg`）。
> **代码准则**：保持当前约 1,100 行核心代码的极简风格。**不设任何人为百分比放行门禁、不写 `PermissionError` 文件锁、不校验 `split.sha256`、不造 `pilot` 过渡数据集、不补写空 YAML 配置层**。只靠 `pytest` 保证数学与物理公式零 Bug，然后直接生产数据、跑对照实验、如实呈现物理结果。

---

## 1. 集群与数据底线（仅保留真实硬件与合规约束）

1. **只用自算公开数据，彻底不碰 `papp-gpu-bz`**：所有结构均基于 ASE / Alexandria PBE（CC-BY 4.0）在 `w003`（24 个 CPU 节点，PBS `cmt` 队列）用 OpenMX 3.9 自算生成（同步保存 `overlap.h5`、`hamiltonian_0.h5`、`hamiltonian.h5`），可自由打包至 Colab A100 80GB 并在发表时开源。
2. **`sczd420`（5 × RTX 4090 24GB）提交铁律**：Slurm 脚本必须用 `#SBATCH --gpus=1`（禁用 `--gres`），**不写 `--mem=`**，不触碰任何 `jyt_*` 或他人作业。
3. **划分原则**：所有数据集按母结构分组生成 `train.pt`、`val.pt`、`test.pt`（统一把 `locked_test` 改名为普通 `test`）。日常调参与消融只跑 `val`，所有模型训练完毕后统一在 `test` 上出最终图表。

---

## 2. 立即执行的四项代码修复与清理（在跑正式 DFT 与训练前完成）

### 2.1 修复 `src/deeph_metal/equiv/lindhard.py` 的两个数学与优化硬伤
1. **解除零初始化死梯度鞍点**：
   当前 `ScreeningHead.__init__` 将 `self.node[-1].weight` 与 `bias[0]` 全置零，导致初始 $\chi_i \equiv 0 \implies \delta\mathbf{q} \equiv \mathbf{0}, \boldsymbol{\Phi} \equiv \mathbf{0}$，第 0 步时第一层隐藏层 `self.node[0]` 以及 $k_{\text{TF}}, k_F, \sigma, \alpha$ 的梯度全部严格为零。
   - **改法**：将 `self.node[-1].weight` 改为小随机初始化 `nn.init.normal_(self.node[-1].weight, std=1e-2)`（初始电荷涨落仅 $10^{-3} e$ 量级，所有参数从第 1 步即可获得非零梯度）；同时将 $u_i$ 初始偏置从 `5.0 eV` 调至 `1.5 eV`（`u_min = 0.5 eV`），因为对角元 $J_{ii}$ 已自带约 $20\text{ eV}$ 的静电自硬度。
   - 在 `lindhard_pi(x, gamma)` 中为 $x < 10^{-3}$ 增加与 $\gamma$ 连续匹配的泰勒分支：
     `0.5 + 0.5 * (1 - x**2) * (1 / (1 + gamma**2) + (1 - 3 * gamma**2) / (3 * (1 + gamma**2)**3) * x**2)`，消除极小波矢下的 `0/0` 数值抵消。
2. **从非局域电势 $\Phi_i$ 中扣除 $r=0$ 孤立高斯自能（避免 20 eV 局域自能淹没毫电子伏特级跨原子屏蔽信号）**：
   当前 `kernel()` 的对角元 $J_{ii} \approx \frac{e^2}{\sqrt{\pi}\sigma_i} \approx 20\text{ eV}$ 主要由大波矢 $G \in [3, 9]\text{ \AA}^{-1}$ 贡献（该区间内 `coulomb_qeq`、`yukawa_tf`、`lindhard` 几乎无差别），直接用 `Phi = J @ q` 会使 $\Phi_i$ 中 80% 以上退化为单原子局域自能项 $J_{ii}\delta q_i$（这部分已由短程 `DeepH-E3` 拟合）。
   - **改法**：
     - 在 `solve_charges(J, chi, u)` 的 KKT 方程组 `K[:n, :n] = J + torch.diag(u)` 中**保留完整半正定矩阵 `J`**，确保方程严格正定可逆；
     - 用固定 64 点 Gauss–Legendre 求积在 $[0, G_{\max}]$ 上计算孤立高斯电荷的精确一维自能积分（`coulomb_qeq`、`yukawa_tf`、`lindhard` 三种模式共用同一分母 $D(G)$）：
       $$J_{\text{self}}(\sigma_i, k_{\text{TF}}, k_F) = \frac{2 e^2}{\pi} \int_0^{G_{\max}} \frac{G^2 \exp(-\sigma_i^2 G^2)}{D(G; k_{\text{TF}}, k_F)} \, dG$$
     - 返回非局域电势 `phi = J @ q - j_self * q`。该式严格保持 $O(3)$ 不变性，精确剥离 $r=0$ 自相互作用，同时完整保留所有跨原子屏蔽势与有限晶胞周期性镜像的 Madelung 修正。

### 2.2 修复 `scripts/train_sczd/train.py` 每步重复建图与 CUDA 同步开销
- 当前 `forward(ix)` 在每个训练 step 内对每个样本重复调用两次 `graph(tr[i], ..., dev)` 并重建 `L.Bloch(...)`（触发 GPU 上的 `torch.unique(R)` 同步阻塞），严重拖慢固定秒数预算下的有效步数。
- **改法**：在训练主循环开始前一次性在 CPU 内存预构建 `tr_graphs = [graph(s, net.map, NUMBER) for s in tr]`，并为每个训练结构预构建好缓存了唯一晶格矢量索引的 `Bloch` 对象；step 内仅做 `to(collate([tr_graphs[i] for i in ix]), dev)` 与前向反传。

### 2.3 重构 `scripts/dft_w003/gen_structures.py` 中的 Dataset A（解决 $5\times 5\times 5$ 原胞感受野穿透与信号过弱问题）
试点 DFT 已证实：3 层 `DeepH-E3` 局域感受野约 $20\text{ \AA}$，而 $5\times 5\times 5$ FCC 原胞晶胞边长仅 $13\text{--}14\text{ \AA}$（半盒最大距离仅 $6.4\text{--}7.1\text{ \AA}$），既未超出局域感受野，三维点缺陷 $1/r^3$ 衰减后的 Friedel 起伏也仅 2–4 meV。
- **删掉 `pilot()` 函数**。
- **升级 `dataset_a()` 为“平面掺杂与双金属异质结长轴超胞集”**（主体仍为 **Al、Cu、Nb** 及杂质 **Mg/Si、Ni/Zn、Zr/Mo**）：
  1. **`train` 与 `val`（短/中尺度混合构型，共约 450 个结构，按母结构分组）**：包含 $2\times 2\times 2$ 常规胞体相热应变/点缺陷构型，以及沿 $z$ 轴拉长的短周期 $1\times 1\times N_z$（常规立方胞 $N_z \in \{3, 4, 5\}$，$L_z \approx 11\text{--}20\text{ \AA}$）平面单层/半单层替位掺杂（$\delta$-doping）与短周期双金属异质结（Al/Cu、Nb/Mo、Al/$\text{Al}_{0.75}\text{Mg}_{0.25}$）。
  2. **`test`（真正跨越局域感受野的长程屏蔽测试集，共约 48 个长柱超胞）**：采用常规立方胞沿 $z$ 轴拉长的 **$1\times 1\times N_z$（$N_z \in \{10, 12, 14\}$，$L_z = 36\text{--}56\text{ \AA}$，距界面/掺杂面半盒无重叠距离达 $18\text{--}28\text{ \AA}$，原子数仅 40–112 个！）**：
     - **平面 $\delta$ 掺杂超胞**（Al(001) 嵌 Si/Mg 层、Cu(001) 嵌 Zn/Ni 层、Nb(001) 嵌 Mo/Zr 层）：平面积分使实空间 Friedel 振荡由 $1/r^3$ 提升为慢衰减的 $\cos(2k_F z)/z^2$，振幅提升一个数量级，且 $z$ 轴仅需 $k_z = 1$（如 $12\times 12\times 1$ $k$ 网格），OpenMX 计算极快；
     - **长周期双金属功函数异质结**（Al/Cu(001)、Nb/Mo(001)，$L_z = 36\text{--}56\text{ \AA}$）：具有 $100\text{--}500\text{ meV}$ 的界面电荷转移与 Thomas–Fermi 偶极屏蔽阶跃，可直接暴露未屏蔽 $1/r$ `coulomb_qeq` 在金属体相内的宏观电容电场谬误，以及固定层数局域网络（测试 `blocks=2` 与 `blocks=3`）在远场电势对齐上的失效。
- `dataset_b()`（Kagome $\text{CsV}_3\text{Sb}_5$ 原胞与 $2\times 2\times 1$ / $2\times 2\times 2$ Star-of-David & Tri-hexagonal CDW 畸变集）与 `dataset_c()`（基于 Alexandria PBE 的 `Al-Cu-Ti-V-Nb` 五元素低凸包距离非磁合金集）设计合理，保持不变（仅把 `locked_test` 字段统一改为 `test`）。

### 2.4 清理残余门禁与最后 3,000 行旧遗留代码
1. 删除 `io/openmx.py`、`scripts/pack.py`、`scripts/train_sczd/train.py`、`scripts/colab_a100/build_bundle.py` 中的 `Locked` 异常、`--unlock-test` 开关、`split.sha256` 读写与 `PermissionError` 拦截；`build_bundle.py` 支持按需打包指定 split（默认 `train val`，加 `--with-test` 时连同 `test` 一起打包用于大体系推断）。
2. 用 `git mv` 将仅服务于旧版测试的 `src/deeph_metal/physics/io.py`、`src/deeph_metal/physics/evaluator.py`、`src/deeph_metal/plotting.py`、`tests/test_physics_eval.py` 移入 `archive/v1_legacy/`；精简 `src/deeph_metal/physics/__init__.py` 只导出 `spectral` 与 `observables`；删除空的 `configs/` 与 `tools/` 目录。
3. 运行 `python -m pytest -q`，确保现存 4 个精干测试文件（`test_multispecies_equiv.py`、`test_debiased_kloss.py`、`test_transport_observables.py`、`test_prop_metrics.py`）在修完 `lindhard.py` 自能扣除后全部通过。

---

## 3. 实验矩阵与算力分工（无审批流，直接拿数据说话）

### 3.1 两组核心对照实验
1. **损失函数对比（固定 `MetalDeepHE3` 主干，等训练秒数预算）**：
   - `L0`：纯实空间矩阵损失（`MAE + RMSE`）；
   - `L1`：实空间 + NextHAM 风格倒空间 $P/Q/PQ$ 分块损失（每步 $2m=8$ 个 $k$ 点）；
   - `L2`：实空间 + 单批有偏代入响应损失 + 朴素 $|f'_k|$ 采样（展示无界重要性权重与单批平方偏差问题）；
   - `L3gg`：**实空间 + 双独立抽样无偏随机 $k$ 响应损失 + 梯度核范数 $\|G_k \circ G_k\|_F$ 防御性采样（主力方法，辅以 `L3` $\|G_k\|_F$ 对比）**；
   - `L4occ` / `L4resp`（Colab A100 80GB 运行）：全 $k$ 网格精确占据损失与全网格响应损失参考标尺。
2. **非局域屏蔽架构四级消融（固定主力损失 `L3gg`，重点在 Dataset A 长柱超胞上对比 `blocks=2` 与 `blocks=3`）**：
   - `A0`：纯局域 `DeepH-E3`（`--lr-mode none`，严格单原子归一化 `norm_scope="atom"`）；
   - `A1`：局域 + 未屏蔽 $1/r$ 高斯静电平衡（`--lr-mode coulomb_qeq`）；
   - `A2`：局域 + 单调指数 Thomas–Fermi 屏蔽（`--lr-mode yukawa_tf`）；
   - `A3`：**局域 + 解析 Lindhard 金属屏蔽核（`--lr-mode lindhard`）**；
   - 另在 Dataset C 上做一次 `--prior h0` vs `--prior spline2c` 对照，量化零步初猜 $H^{(0)}$ 的收益。

### 3.2 算力使用
- **`w003`（24 个 CPU 节点）**：直接提交 PBS 数组生成 Dataset A、B、C 的三份矩阵（$S, H^{(0)}, H^{\text{SCF}}$），构建 `kcache`，并在训练完成后抽取 20 个测试集结构测 OpenMX SCF 热启动收敛步数缩减比。
- **`sczd420`（5 张 RTX 4090）**：5 卡并行跑完损失组与架构组的 `val` 集对比及核心方案的 3 随机种子训练。
- **Colab A100 80GB（2000 CU）**：专跑全 $k$ 网格 `L4occ / L4resp` 重型对照与长超胞高密 $k$ 网格输运/极化率评估。

---

## 4. 论文五张核心图表清单（实事求是按实测绘制）

1. **Fig. 1（金属哈密顿量误差传播的“相关性 vs 因果干预”反转）**：整合已有 337 金属与 Al/Nb 因果干预数据（`pq_v1` + `prop_v1`），展示为何观测偏相关指向 $R_{PQ}$、但精确分块干预下近费米能带误差由 $PP$ 主导而占据误差由 $QQ+PP$ 经化学势漂移共同决定——直接引出为何静态分块加权不如定电子数占据响应核 $G_{mn}^2 (B - \Delta\mu I)$。
2. **Fig. 2（双抽样无偏随机 $k$ 响应训练的偏差、方差与显存效率）**：展示单批有偏代入的系统误差、朴素 $|f'_k|$ 权重的无界方差尾部，以及 `L3gg`（双抽样 + $\|G\circ G\|_F$）如何以极低显存逼近全网格 `L4` 并在等时间下击败昂贵的每步 `eigh` 精确占据监督。
3. **Fig. 3（长周期金属异质结与平面掺杂超胞的非局域屏蔽与 Friedel 振荡）**：在 $L_z = 36\text{--}56\text{ \AA}$ 测试超胞上对比 `A0`（局域）、`A1`（$1/r$ 库仑）、`A2`（Yukawa）与 `A3`（Lindhard）沿 $z$ 轴的在位电势曲线 $\Delta V(z)$，直观呈现功函数偶极屏蔽与远场平面 Friedel 振荡相位保真度。
4. **Fig. 4（Kagome 金属 $\text{CsV}_3\text{Sb}_5$ 范霍夫奇点与 CDW 相变物性）**：对比各方法在正常态与 $2\times 2\times 2$ CDW 畸变态下的近费米能带、态密度 vHS 峰、电导率谱 $\sigma(\mu)/\tau_0$ 以及嵌套极化率 $\chi_0(\mathbf{Q}_M)$。
5. **Fig. 5（五元素过渡金属合金泛化与 DFT SCF 热启动加速）**：展示 `Alloy-5Elem` 测试集上的等离子体频率 $\omega_p$ / 电导率误差分布，以及预测哈密顿量回代 OpenMX 后自洽迭代步数与挂钟时间的实际加速倍数。
