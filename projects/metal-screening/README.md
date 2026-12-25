# 金属长程屏蔽

**问题：** 局域模型只看得见截断半径内的原子。金属异质结和掺杂面的电势会传到更远处，局域模型漏掉多少，怎么补？

**做法：** 在 DeepH-E3 上加一个解析屏蔽层，比较没有长程项、未屏蔽库仑、Thomas–Fermi 和 Lindhard 四种核，在长轴超胞上看沿 z 方向的电势。

## 和别人的边界
- [UniTB](https://arxiv.org/abs/2610.36135) 和 [DeepH-Polar](https://arxiv.org/abs/2610.36839) 已在做长程静电；本课题只问金属的屏蔽和 Friedel 振荡。

## 现状
- 代码和四种屏蔽核已完成并通过测试。
- 四种核的对照还没开始：数据集 A 的 DFT 只有 368/504，要等 w003 恢复。
- 需要留意：现有估算里 Lindhard 的远场振荡只有约 0.05 meV，DFT 是几个 meV，见 [PROGRESS.md](PROGRESS.md)。

## 文件
| 文件 | 内容 |
|---|---|
| [PLAN.md](PLAN.md) | 任务、对照方案、数据集 A 的设计 |
| [PROGRESS.md](PROGRESS.md) | 进度、已有结果、与任务书的偏离 |
| [jobs/wave1.txt](jobs/wave1.txt) | 第一波作业清单 |

共用代码里属于本课题的部分：`src/deeph_metal/equiv/lindhard.py`、`scripts/dft_w003/gen_structures.py` 的 `dataset_a()`、`scripts/evaluate.py` 的位势剖面、`tests/test_multispecies_equiv.py` 的屏蔽层测试，训练时用 `--lr-mode` 选屏蔽核。
