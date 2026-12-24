# T27 复现与交接状态（2026-12-24）

- 代码基线：`854ea87`，工作目录 `sczd420:/data/run01/sczd420/work/LiWensheng/deeph-metal`。本轮改动未提交、未推送。
- 环境：`/data/run01/sczd420/env/python_uv/deeph`（Python 3.13.13，jax 0.9.1，deepx-pack 1.2.6）。没有往共用环境里安装任何包。
- 历史表复算与交接文档逐项一致，原始输出见 `replay.txt`，摘要见 `replay.csv`。
- 旧作业一个都没有恢复，没有运行旧 campaign，没有运行 T15，`locked_test` 未读取。
- sczd 只有 P0 MoS₂ 矩阵。P1、P2a 的矩阵与 prefix/lbase/d128 预测在 `papp-gpu-bz`，不得导出；经用户同意，2026-12-24 在 papp 原地用 GPU 打分，只带回聚合结果。
