# `deeph-metal` 共用规范（极简无门禁版）

> **范围**：这里只写所有课题共用的规矩。每个课题的任务、方案和进度各写在 `projects/<课题>/`，课题索引见 [README.md](README.md)。拆分前的完整任务书存 [archive/CLAUDE_RESEARCH_SPEC_20261224.md](archive/CLAUDE_RESEARCH_SPEC_20261224.md)。
> **代码准则**：保持当前约 1,100 行核心代码的极简风格。**不设任何人为百分比放行门禁、不写 `PermissionError` 文件锁、不校验 `split.sha256`、不造 `pilot` 过渡数据集、不补写空 YAML 配置层**。只靠 `pytest` 保证数学与物理公式零 Bug，然后直接生产数据、跑对照实验、如实呈现物理结果。

---

## 1. 集群与数据底线（仅保留真实硬件与合规约束）

1. **只用自算公开数据，彻底不碰 `papp-gpu-bz`**：所有结构均基于 ASE / Alexandria PBE（CC-BY 4.0）在 `w003`（24 个 CPU 节点，PBS `cmt` 队列）用 OpenMX 3.9 自算生成（同步保存 `overlap.h5`、`hamiltonian_0.h5`、`hamiltonian.h5`），可自由打包至 Colab A100 80GB 并在发表时开源。
2. **`sczd420`（5 × RTX 4090 24GB）提交铁律**：Slurm 脚本必须用 `#SBATCH --gpus=1`（禁用 `--gres`），**不写 `--mem=`**，不触碰任何 `jyt_*` 或他人作业。
3. **划分原则**：所有数据集按母结构分组生成 `train.pt`、`val.pt`、`test.pt`（统一把 `locked_test` 改名为普通 `test`）。日常调参与消融只跑 `val`，所有模型训练完毕后统一在 `test` 上出最终图表。

---

## 2. 算力使用
- **`w003`（24 个 CPU 节点）**：直接提交 PBS 数组生成 Dataset A、B、C 的三份矩阵（$S, H^{(0)}, H^{\text{SCF}}$），构建 `kcache`，并在训练完成后抽取 20 个测试集结构测 OpenMX SCF 热启动收敛步数缩减比。
- **`sczd420`（5 张 RTX 4090）**：5 卡并行跑完损失组与架构组的 `val` 集对比及核心方案的 3 随机种子训练。
- **Colab A100 80GB（2000 CU）**：专跑全 $k$ 网格 `L4occ / L4resp` 重型对照与长超胞高密 $k$ 网格输运/极化率评估。

---

## 3. 内容放在哪里
1. **一个 idea 一个目录**：`projects/<课题>/`，至少有 `README.md`，写清回答什么问题、和谁不重叠、现状和下一步。
2. **课题之间不混写**：方案、进度、作业清单、结果和图都放自己的目录；一份作业清单只含一个课题的作业。
3. **共用代码只留一份**：`src/`、`scripts/`、`tests/` 供所有课题使用，不复制到课题目录里；只有一个课题会用的分析脚本放该课题目录。
4. **停掉的路线**移到 `archive/`，不删除。
