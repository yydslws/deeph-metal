# 可重复命令（在 sczd 项目目录执行）
```bash
PY=/data/run01/sczd420/env/python_uv/deeph/bin/python
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=2
$PY tools/bc_replay_history.py
PYTHONPATH=runs/bc_v1/_pt:src JAX_PLATFORMS=cpu $PY -m pytest -q -p no:cacheprovider tests/test_bc_response.py tests/test_bc_leakage.py
$PY tools/run_bc.py plan
$PY tools/run_bc.py audit
$PY tools/run_bc.py evaluate
$PY tools/run_bc.py report
sbatch runs/bc_v1/p0_t36.sbatch      # T36 训练诊断 + P0 全量打分，1 张卡
```
gpu 分区不允许纯 CPU 作业，所以打分只能搭在真正用 GPU 的作业里。

## 金属域（已在 papp 用 GPU 完成）
papp 是 GPU 服务器，不得用来跑 CPU 任务。代码隔离在 `papp:/share/lws/projects/deeph-metal/runs/bc_v1/code`，没有改动原项目源码。
```bash
cd /share/lws/projects/deeph-metal/runs/bc_v1
sbatch papp_bc.sbatch pilot     # 每域 12 个
sbatch papp_bc.sbatch full      # 全量打分、统计、出图
sbatch papp_stats.sbatch        # GPU 配对重采样
```
逐结构文件 `runs/bc_v1/*/pair_features.csv` 不外传。sczd 上没有金属特征，`run_bc.py evaluate` 会拒绝覆盖已有的金属结果；`report` 可直接用聚合文件重画图。
