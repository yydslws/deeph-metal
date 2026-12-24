# deeph-metal

面向金属的等变机器学习哈密顿量：Lindhard 屏蔽的非局域等变层，加上双独立抽样的无偏随机 k 点占据响应损失。
任务定义、红线和里程碑见 [CLAUDE_RESEARCH_SPEC.md](CLAUDE_RESEARCH_SPEC.md)，进度见 [reports/v2_progress.md](reports/v2_progress.md)。

| 目录 | 内容 |
|---|---|
| `src/deeph_metal/io` | 多元素 OpenMX 输入与 `overlap / hamiltonian_0 / hamiltonian` 三份矩阵的读写 |
| `src/deeph_metal/equiv` | 变维度轨道块、Lindhard 屏蔽层、`MetalDeepHE3`、训练损失 |
| `src/deeph_metal/physics` | 广义本征求解、费米能级、谱指标与输运可观测量 |
| `scripts` | w003（PBS，DFT）、sczd420（Slurm，训练）、Colab A100（打包）脚本 |
| `archive/v1_legacy` | 旧路线的代码和运行记录，只备查，不导入、不维护 |

训练和评测数据全部用公开晶体结构自算。骨干网络是未改动的 [DeepH-E3](https://github.com/Xiaoxun-Gong/DeepH-E3)（MIT），用 `DEEPHE3_PATH` 指向其代码目录。

```bash
python -m pytest -q
```
