# deeph-metal

解决 DeepH 类机器学习哈密顿量在金属里的问题。这是一个大仓库：**每个 idea 是 `projects/` 下的一个独立课题**，各有自己的方案、进度、作业清单和结果；代码库和训练流程共用一份。

## 课题
| 目录 | 要回答的问题 | 对应 DeepH 的哪类问题 | 状态（2026-12-25） |
|---|---|---|---|
| [occupation-loss](projects/occupation-loss/README.md) | 金属没有能隙，怎么训练才能让费米能附近的占据和能带准？ | 矩阵误差小，物性不准 | 进行中 |
| [error-sources](projects/error-sources/README.md) | 矩阵误差相近，能带误差为什么能差几十倍？来自哪些态、哪些元素？ | 矩阵误差小，物性不准 | 有初步结果，待细化 |
| [metal-transport](projects/metal-transport/README.md) | 矩阵要准到什么程度，金属的电导才可信？ | 矩阵误差小，物性不准 | 只有评测代码，未开始 |
| [metal-screening](projects/metal-screening/README.md) | 局域模型看不见远处，金属界面的长程电势怎么补？ | 长程效应与金属 | 等数据集 A 补齐 |

储备、还没建目录：电声耦合（矩阵准了，它对原子位移的导数准不准）。

## 共用部分
| 位置 | 内容 |
|---|---|
| [CLAUDE_RESEARCH_SPEC.md](CLAUDE_RESEARCH_SPEC.md) | 所有课题共用的规矩：数据、集群、算力、内容放在哪里 |
| [docs/data_and_platform.md](docs/data_and_platform.md) | 三套数据集、DFT 设置、训练平台与它们的进度 |
| `src/deeph_metal` | `io` OpenMX 读写；`equiv` 模型、屏蔽层、训练损失；`physics` 本征求解与物性 |
| `scripts` | w003（PBS，DFT）、sczd420（Slurm，训练）、Colab A100、打包与评测 |
| `tests` | 共用代码的测试：`python -m pytest -q` |
| [archive](archive) | 停掉的路线和拆分前的任务书，只备查，不导入、不维护 |

训练和评测数据全部用公开晶体结构自算。骨干网络是未改动的 [DeepH-E3](https://github.com/Xiaoxun-Gong/DeepH-E3)（MIT），用 `DEEPHE3_PATH` 指向其代码目录。

## 新增一个课题
1. 建 `projects/<课题>/README.md`，写清回答什么问题、和谁不重叠、现状和下一步，再在上表加一行。
2. 作业清单放 `projects/<课题>/jobs/`，每行是 `数据包 名字 train.py参数`。在服务器的 `metal-v2/` 下提交：
   `sbatch --array=0-N code/scripts/train_sczd/run.sbatch code/projects/<课题>/jobs/<清单>.txt`
3. 部署到 `metal-v2/code` 时，除了 `src`、`scripts`、`tests`，还要带上 `projects/*/jobs`。
