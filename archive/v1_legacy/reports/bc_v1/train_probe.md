# T37 条件训练：跳过
两个准入条件都不满足：

1. **没有合格骨干。** 自写的 `hamiltonian_net` 不满足旋转协变（见 `backbone_gate.md`）。sczd 上的 DeepH-pack（deepx-pack 1.2.6）虽标注 GPL-3、基于 e3nn，但安装包的 Python 文件全部经 Pyarmor 加密，不能修改损失函数。
2. **没有金属验证数据。** 准入误差要在独立金属开发样本上测，本机没有金属矩阵。

按任务书“无合格骨干时跳过，不等待组内私有源码”执行。不假设组内 prefix/lbase/d128 权重可继续训练或外发。
