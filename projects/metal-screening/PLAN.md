# 金属长程屏蔽：任务与实验方案

任务部分摘自 2026-12-24 任务书（原文存 [archive](../../archive/CLAUDE_RESEARCH_SPEC_20261224.md)）；方案部分写于训练开始前。训练平台、存储和数据集见 [docs/data_and_platform.md](../../docs/data_and_platform.md)。

## 任务
2. **非局域屏蔽架构四级消融（固定主力损失 `L3gg`，重点在 Dataset A 长柱超胞上对比 `blocks=2` 与 `blocks=3`）**：
   - `A0`：纯局域 `DeepH-E3`（`--lr-mode none`，严格单原子归一化 `norm_scope="atom"`）；
   - `A1`：局域 + 未屏蔽 $1/r$ 高斯静电平衡（`--lr-mode coulomb_qeq`）；
   - `A2`：局域 + 单调指数 Thomas–Fermi 屏蔽（`--lr-mode yukawa_tf`）；
   - `A3`：**局域 + 解析 Lindhard 金属屏蔽核（`--lr-mode lindhard`）**；

## 要出的图
3. **Fig. 3（长周期金属异质结与平面掺杂超胞的非局域屏蔽与 Friedel 振荡）**：在 $L_z = 36\text{--}56\text{ \AA}$ 测试超胞上对比 `A0`（局域）、`A1`（$1/r$ 库仑）、`A2`（Yukawa）与 `A3`（Lindhard）沿 $z$ 轴的在位电势曲线 $\Delta V(z)$，直观呈现功函数偶极屏蔽与远场平面 Friedel 振荡相位保真度。

## 对照方案
**通用设置：** 同组各臂使用同一种 GPU、同样的训练秒数（评估和建缓存不计时）、同样的 k 缓存、相同的学习率计划和批次上限；辅助损失按输出梯度范数的滑动平均与矩阵损失对齐，再乘 λ（12-25 更改，见下）。调参与比较只看 `val`，`test` 在所有模型训练完后统一评估一次。

| 组 | 数据 | 比较 | 种子 |
|---|---|---|---|
| 架构组 | A（短周期训练，长周期测试） | A0–A3，各跑 blocks=2 与 3，损失都用 L3gg | A0、A2、A3 补到 3 个 |

- **架构组主指标：** `test` 长柱上每个原子的位势 V_i = Tr[H_ii S_ii] / Tr[S_ii²]。逐结构去掉平均误差后，分别统计界面/掺杂面 7 Å 以内和以外的均方根误差；Al/Cu 与 Nb/Mo 另报两侧体相的台阶误差。
- **统计：** 按母结构配对自举，报告差值和 95% 区间。没有放行门槛。
- **行 "H0"：** 不加任何修正、直接用 H⁰，作为所有表的最低基准。

**第一波（A、C 算完后）：** 单种子、λ=1、每个 2400 秒，清单在 [jobs/wave1.txt](jobs/wave1.txt)。
- A：A0（blocks=2）、A0（blocks=3）、A1、A3，都用 L3gg；A1、A3 用 blocks=3，与 A0（blocks=3）只差屏蔽头。
- 训练结束后自动算 A 测试集的位势剖面，不做对角化。**这会提前看到 A 的测试集。** 它只用来判断图 3 的信号够不够，不用来选超参；第二波的选择仍只看 `val`。

## 已完成的代码与数据准备
以下两项已完成，状态见 [PROGRESS.md](PROGRESS.md)。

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

### 2.3 重构 `scripts/dft_w003/gen_structures.py` 中的 Dataset A（解决 $5\times 5\times 5$ 原胞感受野穿透与信号过弱问题）
试点 DFT 已证实：3 层 `DeepH-E3` 局域感受野约 $20\text{ \AA}$，而 $5\times 5\times 5$ FCC 原胞晶胞边长仅 $13\text{--}14\text{ \AA}$（半盒最大距离仅 $6.4\text{--}7.1\text{ \AA}$），既未超出局域感受野，三维点缺陷 $1/r^3$ 衰减后的 Friedel 起伏也仅 2–4 meV。
- **删掉 `pilot()` 函数**。
- **升级 `dataset_a()` 为“平面掺杂与双金属异质结长轴超胞集”**（主体仍为 **Al、Cu、Nb** 及杂质 **Mg/Si、Ni/Zn、Zr/Mo**）：
  1. **`train` 与 `val`（短/中尺度混合构型，共约 450 个结构，按母结构分组）**：包含 $2\times 2\times 2$ 常规胞体相热应变/点缺陷构型，以及沿 $z$ 轴拉长的短周期 $1\times 1\times N_z$（常规立方胞 $N_z \in \{3, 4, 5\}$，$L_z \approx 11\text{--}20\text{ \AA}$）平面单层/半单层替位掺杂（$\delta$-doping）与短周期双金属异质结（Al/Cu、Nb/Mo、Al/$\text{Al}_{0.75}\text{Mg}_{0.25}$）。
  2. **`test`（真正跨越局域感受野的长程屏蔽测试集，共约 48 个长柱超胞）**：采用常规立方胞沿 $z$ 轴拉长的 **$1\times 1\times N_z$（$N_z \in \{10, 12, 14\}$，$L_z = 36\text{--}56\text{ \AA}$，距界面/掺杂面半盒无重叠距离达 $18\text{--}28\text{ \AA}$，原子数仅 40–112 个！）**：
     - **平面 $\delta$ 掺杂超胞**（Al(001) 嵌 Si/Mg 层、Cu(001) 嵌 Zn/Ni 层、Nb(001) 嵌 Mo/Zr 层）：平面积分使实空间 Friedel 振荡由 $1/r^3$ 提升为慢衰减的 $\cos(2k_F z)/z^2$，振幅提升一个数量级，且 $z$ 轴仅需 $k_z = 1$（如 $12\times 12\times 1$ $k$ 网格），OpenMX 计算极快；
     - **长周期双金属功函数异质结**（Al/Cu(001)、Nb/Mo(001)，$L_z = 36\text{--}56\text{ \AA}$）：具有 $100\text{--}500\text{ meV}$ 的界面电荷转移与 Thomas–Fermi 偶极屏蔽阶跃，可直接暴露未屏蔽 $1/r$ `coulomb_qeq` 在金属体相内的宏观电容电场谬误，以及固定层数局域网络（测试 `blocks=2` 与 `blocks=3`）在远场电势对齐上的失效。
