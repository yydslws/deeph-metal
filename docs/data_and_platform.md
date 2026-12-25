# 共用的数据、训练平台与进度

各课题共用的部分只写在这里；某个课题自己的方案和结果写在 `projects/<课题>/`。

## 数据集
| 数据集 | 内容 | 主要用途 |
|---|---|---|
| A | 平面掺杂与双金属异质结的长轴超胞 | [metal-screening](../projects/metal-screening/README.md) |
| B | Kagome CsV₃Sb₅ 原胞与 CDW 畸变 | [occupation-loss](../projects/occupation-loss/README.md) 第二波 |
| C | Al-Cu-Ti-V-Nb 五元素合金 | [occupation-loss](../projects/occupation-loss/README.md) 第一波 |

三套数据都由 `scripts/dft_w003/gen_structures.py` 生成。A 的设计见 [metal-screening/PLAN.md](../projects/metal-screening/PLAN.md)。
- `dataset_b()`（Kagome $\text{CsV}_3\text{Sb}_5$ 原胞与 $2\times 2\times 1$ / $2\times 2\times 2$ Star-of-David & Tri-hexagonal CDW 畸变集）与 `dataset_c()`（基于 Alexandria PBE 的 `Al-Cu-Ti-V-Nb` 五元素低凸包距离非磁合金集）设计合理，保持不变（仅把 `locked_test` 字段统一改为 `test`）。

## 状态（2026-12-25 11:20）
| 项目 | 状态 | 结果 |
|---|---|---|
| 三套数据的 DFT | 暂停 | 09:16 起连不上 w003。C 715/720；A 368/504，133 个未算成功、原因待查；B 219/320 |
| 2.2 训练脚本预建图 | 完成 | 图和 Bloch 索引只建一次；再加大批次后，吞吐从 3.4 提到 8.3 个结构/秒（RTX 4090） |
| 2.4 清理门禁与旧代码 | 完成 | 四个测试文件 62 项通过，2 项需 DFT 数据故跳过（已在 w003 上单独通过） |
| 五张主图 | 未开始 | – |

- **合金集的斜胞：** Alexandria 有些原胞很斜，k 点数最多到 25974。改为先约化原胞再扩胞后最多 2197；母结构和划分不变，合金集已重新提交。
- **SCF 设置：** 72 原子 CsV₃Sb₅，自动 Kerker 因子的 RMM-DIISK 与 RMM-DIISH 都是 52 步；54 原子 Nb-Zr 是 34 步对 45 步。全部采用前者。
- **H⁰ 的耗时** 占小结构自洽计算的约 16%，不是 3%。
- **训练速度：** 每步 0.6 s 的下限来自 CPU 下发算子，GPU 只忙约 22%。按边数组批（每批约 16000 条边），显存约 11 GB；L3gg 每步比 L0 多约 6%，L4occ 多约 60%（14 个 k 点的小网格）。
- **断点续训：** 训练中途强杀后重启，从保存点继续，评估点不重复。

## 训练平台与两波安排（2026-12-24 22:20 更新，训练开始前写定）
**以省钱为先：** 先用 sczd 的 RTX 4090（不花 Colab 额度）。数据送到 sczd 后 6 小时还没有任何作业开跑，才改用 Colab 的 40 GB 版 A100。同一组对照只在一种卡上跑，不拆开。
- 当天的排队实况：11 个作业 16:48 提交，18:33–20:20 陆续开跑，等了 1.7–3.5 小时。
- Colab 不公布单价，下面是用户实测（2026 年）：L4 约 1.5–1.7 CU/小时，A100 40 GB 约 5.3–5.4，A100 80 GB 约 6.8–8.9。第一波按 7 小时算，40 GB 版约 38 CU。
- 不选 L4：双精度很慢，建缓存和评估会拖长；单步速度预计也只有 A100 的几分之一，同样训练量并不更便宜（未实测）。

**时间与用量（粗估）：** 已确定 8 次都跑满 2400 秒。训练 5.3 小时，加上建缓存、评估约 7 小时；在 sczd 上每个作业一张卡，可以并行。

**存储：** k 缓存（A、C 各约 20–30 GB，B 约 20 GB）只在本地盘上随机读取：sczd 先从网络盘拷到节点 `/tmp`，Colab 放 `/content`；Colab 上检查点、日志、评估表写到 Drive。L4 的全网格特征向量训练前一次读入内存。

**Colab 环境（备用）：** 实例上单独装 torch 2.4.1 + e3nn 0.5.1，与 sczd 一致。e3nn 0.5.1 在 PyTorch 2.16 下无法导入。

```
from google.colab import drive; drive.mount('/content/drive')
!mkdir -p /content/deeph && cd /content/deeph && apt-get -qq install -y zstd && zstd -dc /content/drive/MyDrive/deeph_wave1.tar.zst | tar -xf -
!cd /content/deeph && bash code/scripts/colab_a100/run.sh code/projects/occupation-loss/jobs/wave1.txt
```
断连后重新执行同样三行：已完成的跳过，中断的从 `last.pt` 续训，最多损失 10 分钟。
