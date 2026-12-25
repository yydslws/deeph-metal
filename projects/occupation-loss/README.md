# 占据监督

**问题：** 金属没有能隙，矩阵上的小误差会移动费米能，进而改变所有 k 点的占据。哈密顿量该怎么训练，费米能附近的占据和能带才会准？

**做法：** 在矩阵损失之外，加上电子数固定的占据响应损失，所有 k 点共用一个化学势修正；用两批独立抽样的 k 点估计，训练中不需要反复对角化。

## 和别人的边界
- [FermiScope](https://arxiv.org/abs/2610.37843)：只在有能隙的分子上测过。
- [NextHAM](https://arxiv.org/abs/2509.19877)：按能量分块加权，没有化学势修正。对照里的 L1 是仿照它写的，不是原作的完整复现。
- [UniTB](https://arxiv.org/abs/2610.36135)：推理时去掉假能带，不改训练目标。

## 文件
| 文件 | 内容 |
|---|---|
| [PLAN.md](PLAN.md) | 任务、对照方案和中途的更改 |
| [PROGRESS.md](PROGRESS.md) | 进度与结果 |
| [jobs](jobs) | 作业清单：`wave1` 第一次对照（已被取代）、`c1` 公平重训、`seen` 两档验证集 |
| [reports/al_nb_t50](reports/al_nb_t50/t50_final.md) | Al、Nb 上六种损失的微调对比，含骨干选择和梯度检查 |
| [analysis](analysis) | 样本内诊断与数据重新划分的脚本 |

共用代码里属于本课题的部分：`src/deeph_metal/equiv/losses.py`、`scripts/build_kcache.py`、`tests/test_debiased_kloss.py`，训练时用 `--arm` 选损失。所有对照都带同一个 Lindhard 屏蔽头（`--lr-mode lindhard`），它在这里是固定背景，不是比较对象。
