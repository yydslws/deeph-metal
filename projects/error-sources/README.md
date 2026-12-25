# 误差来源

**问题：** 矩阵误差相近的金属，能带误差为什么能差几十倍？误差来自哪些态、哪些元素？

## 已有结果
- **来自哪些态**（[pq_v1](reports/pq_v1/interim.md)，把误差矩阵分块后逐块去掉）：能带误差 62%–91% 来自费米能附近的态，占据误差 55%–76% 来自远离费米能的态。相关性最强的那一块（近–远耦合），去掉后占据误差平均只降 8.4%，见 [图 1](figures/fig1_error_propagation.png)。图 1 的主旨按新任务书写为“相关性与干预结论相反”。
- **线性近似的范围**（[prop_v1](reports/prop_v1/mechanism_v2.md)）：能带误差小于约 50 meV 时一级响应可靠，超过 100 meV 基本失效。
- **来自哪些元素**（[elements](elements/by_element.py)，公开模型 UMM 对自算 DFT）：放大倍数 = 能带误差 / 矩阵误差，下表是中位数。

| 元素 | 150 个真实金属：含 / 不含 | 139 个生成结构：含 / 不含 |
|---|---|---|
| Sn | 101 / 11（含 Sn 13 个） | 175 / 15（5 个） |
| Rb | 226 / 12（7 个） | 86 / 15（10 个） |

和条件数相近的结构比，Sn 仍高约 9–11 倍，Rb 高约 6 倍，所以不只是重叠矩阵病态。Sn、Rb 是在第一组里挑出来、在第二组里复核的；样本少，而且只来自一个模型。

## 和别人的边界
[NextHAM](https://arxiv.org/abs/2509.19877) 和 [UniTB](https://arxiv.org/abs/2610.36135) 用重叠矩阵病态解释假能带。没查到按元素分析误差放大的工作（只检索了 arXiv 和网页）。

## 下一步
1. 把 Sn、Rb 相关的矩阵块逐块换成 DFT 值，看能带误差由哪些轨道造成。
2. 换一个公开模型，确认不是 UMM 自己的问题。

## 文件
| 文件 | 内容 |
|---|---|
| [reports/pq_v1](reports/pq_v1/interim.md) | 分块干预：去掉某一块误差，物性改善多少 |
| [reports/prop_v1](reports/prop_v1/interim.md) | 误差传播分析。其中“哪种分数能排序”（`risk_matrix.csv`、`paired_differences.csv`、`fig3_risk_matrix.png`）属于已停的旧问题，随原报告保留 |
| [elements](elements) | 按元素统计放大倍数的脚本和数据 |
| [figures.py](figures.py) | 画图 1：`python projects/error-sources/figures.py fig1` |

`prop_v1/interim.md` 的“B 线”是训练实验，结果在 [occupation-loss](../occupation-loss/reports/al_nb_t50/t50_final.md)。分块干预的旧实现在 `archive/v1_legacy/src/deeph_metal/propagation/`。
