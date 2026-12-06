# UniVTAC / TacEx 视触觉仿真学习笔记

以 UniVTAC 的 GelSight Mini 任务为例，记录凝胶形变如何变成触觉图像。代码参考 UniVTAC 提交 `0dafa10` 中实际调用的内置 TacEx。 [GelSight Mini 任务配置](https://github.com/univtac/UniVTAC/blob/0dafa10262e22f486f160a55d6f11aeab12d8e7b/envs/sensors/tactile.py#L42-L96)

## 凝胶物理计算

### 1. 凝胶和粘接边界怎么建模

UniVTAC 在 Franka 夹爪左右两侧各装一套 GelSight Mini。Isaac Sim 管理夹爪和刚性外壳，TacEx 将每侧凝胶交给第三方库 `libuipc`。FEM 用四面体网格和材料本构描述凝胶内部的弹性，IPC 处理物体与凝胶之间的接触和摩擦。两者在 `libuipc` 内一起求解。 [夹爪和传感器配置](https://github.com/univtac/UniVTAC/blob/0dafa10262e22f486f160a55d6f11aeab12d8e7b/envs/robot/robot_cfg.py#L27-L60) · [libuipc 官方项目](https://spirimirror.github.io/libuipc-web/)

- **几何。** TacEx 从 USD 读取四面体顶点和单元索引，缺少预生成网格时从表面网格重新四面体化。体网格用于 FEM 求解，边界三角面用于接触和渲染。GelSight Mini 配置中的 `20.75 × 25.25 × 4.5 mm` 是名义尺寸，实际轮廓由 USD 资产决定。 [名义尺寸](https://github.com/univtac/UniVTAC/blob/0dafa10262e22f486f160a55d6f11aeab12d8e7b/third_party/TacEx/source/tacex_assets/tacex_assets/sensors/gelsight_mini/gsmini_cfg.py#L18-L24) · [体网格加载与表面提取](https://github.com/univtac/UniVTAC/blob/0dafa10262e22f486f160a55d6f11aeab12d8e7b/third_party/TacEx/source/tacex_uipc/tacex_uipc/objects/uipc_object.py#L153-L208)
- **材料。** GelSight Mini 任务采用 Stable Neo-Hookean 本构，配置的杨氏模量为 `0.1 MPa`，泊松比为 `0.49`，密度为 `10,000 kg/m³`。接近 0.5 的泊松比用来描述近不可压缩的行为。 [任务材料参数](https://github.com/univtac/UniVTAC/blob/0dafa10262e22f486f160a55d6f11aeab12d8e7b/envs/sensors/tactile.py#L83-L95) · [本构默认参数](https://github.com/univtac/UniVTAC/blob/0dafa10262e22f486f160a55d6f11aeab12d8e7b/third_party/TacEx/source/tacex_uipc/tacex_uipc/objects/uipc_object.py#L76-L88) · [向求解器传入材料参数](https://github.com/univtac/UniVTAC/blob/0dafa10262e22f486f160a55d6f11aeab12d8e7b/third_party/TacEx/source/tacex_uipc/tacex_uipc/objects/uipc_object.py#L457-L485)
- **粘接。** 优先用 USD 的 `tet_att_indices` 选择附着节点。缺少索引时，根据节点离外壳碰撞体的距离选点。每步读取外壳 link 的位姿，把节点相对外壳的偏移变换成目标位置，再通过 `SoftPositionConstraint` 让这些节点跟随外壳。 [节点选择与附着约束](https://github.com/univtac/UniVTAC/blob/0dafa10262e22f486f160a55d6f11aeab12d8e7b/third_party/TacEx/source/tacex_uipc/tacex_uipc/sim/uipc_attachments.py#L119-L171) · [目标位置更新](https://github.com/univtac/UniVTAC/blob/0dafa10262e22f486f160a55d6f11aeab12d8e7b/third_party/TacEx/source/tacex_uipc/tacex_uipc/sim/uipc_attachments.py#L529-L563)

### 2. 从接触求解到凝胶形变

每个时间步，TacEx 更新附着节点的目标位置，并调用 `libuipc` 的 `world.advance()` 和 `world.retrieve()`。在求解器内部，FEM 给出凝胶变形对应的弹性响应，IPC 用随接触间距减小而增大的势能处理法向接触，并结合摩擦项处理切向作用。求解器结合这些项和时间积分，求出新的节点位置。 [TacEx 时间步入口](https://github.com/univtac/UniVTAC/blob/0dafa10262e22f486f160a55d6f11aeab12d8e7b/third_party/TacEx/source/tacex_uipc/tacex_uipc/sim/uipc_sim.py#L274-L276) · [IPC 原论文](https://ipc-sim.github.io/) · [libuipc 刚体与软体接触](https://spirimirror.github.io/libuipc-doc/tutorial/coupled_contact/)

新的节点位置是后续读数的共同输入。TacEx 提取当前表面顶点，写回 Isaac Sim 供内相机读取深度。已绑定的 marker 也从同一片变形表面上插值得到三维位置。 [表面网格更新](https://github.com/univtac/UniVTAC/blob/0dafa10262e22f486f160a55d6f11aeab12d8e7b/third_party/TacEx/source/tacex_uipc/tacex_uipc/sim/uipc_sim.py#L292-L308) · [marker 三维插值](https://github.com/univtac/UniVTAC/blob/0dafa10262e22f486f160a55d6f11aeab12d8e7b/third_party/TacEx/source/tacex/tacex/simulation_approaches/fem_based/sim/tactile_sensor_sapienipc_modified.py#L292-L307)

### 3. 从接触力到力图

**UniVTAC 可读的接触数据。** 内置 `libuipc` 的 `ContactSystemFeature.contact_gradient()` 导出全局网格顶点索引和三分量接触梯度。梯度来自时间离散后的接触势能，提取物理力时要按对应版本核对符号和时间步缩放。GelSight Mini 的常规采集字段是 RGB、深度、marker 和位姿。 [接触梯度导出](https://github.com/univtac/UniVTAC/blob/0dafa10262e22f486f160a55d6f11aeab12d8e7b/third_party/TacEx/source/tacex_uipc/libuipc/src/backends/cuda/contact_system/contact_system_exporter.cu#L30-L51) · [接触项的时间步缩放](https://github.com/univtac/UniVTAC/blob/0dafa10262e22f486f160a55d6f11aeab12d8e7b/third_party/TacEx/source/tacex_uipc/libuipc/src/backends/cuda/contact_system/contact_models/ipc_simplex_normal_contact.cu#L280-L302) · [UniVTAC 采集字段](https://github.com/univtac/UniVTAC/blob/0dafa10262e22f486f160a55d6f11aeab12d8e7b/envs/sensors/tactile.py#L318-L335)

**FEATS 的力图实例。** `24 × 32 × 3` 的例子来自 FEATS 的 CalculiX 仿真。它给定压头位移，做静态接触求解并读取表面单元上的三分量接触力。随后把静止表面单元投影到图像上，按单元与每个格子的重叠面积比例分摊力。每格把贡献相加，就得到一个法向与两个切向分量。`24 × 32` 是力图网格分辨率，每格的值以 N 为单位。 [FEATS 有限元与标签生成](https://arxiv.org/html/2411.03315#S3.SS3) · [面积加权代码](https://github.com/feats-ai/feats/blob/main/src/feats/scripts/label_generation.py#L83-L99)

力图描述表面载荷的空间分布。对全部受力小块求和得到三维合力，再相对于同一参考点累加各小块的力矩，就得到整体的三维合力矩。两者合起来是整体六维力。真实 GelSight Mini 的力读数需要从光学形变推断，FEATS 另外使用六轴力／力矩传感器测整体载荷。 [FEATS 实物采集装置](https://arxiv.org/html/2411.03315#S3.SS1)

## 触觉图像生成

```text
变形后的凝胶网格
├─ 更新 Isaac Sim 渲染网格 → 内相机深度图 → Taxim → 无标记 RGB
└─ 插值标记的三维位置 → 投影到图像 → 绘制灰度标记掩膜
                                               ↓
                              无标记 RGB × 掩膜 → 带标记 RGB
```

### 1. 内相机读取深度

在采样前，UniVTAC 将 UIPC 求出的表面顶点写回 Isaac Sim 的渲染网格，再更新相机。GelSight Mini 配置的内相机分辨率是 `320 × 240`。TacEx 将相机的深度读数从米换成毫米，存为 `height_map`，采集时以 `depth` 字段导出。它记录的是相机深度。要比较相对无接触状态的深度变化，需要先选定无接触参考帧。 [渲染更新顺序](https://github.com/univtac/UniVTAC/blob/0dafa10262e22f486f160a55d6f11aeab12d8e7b/envs/_base_task.py#L471-L480) · [深度读数](https://github.com/univtac/UniVTAC/blob/0dafa10262e22f486f160a55d6f11aeab12d8e7b/third_party/TacEx/source/tacex/tacex/gelsight_sensor.py#L614-L626)

### 2. Taxim 从深度生成无标记 RGB

**离线标定。** Taxim 的作者用已知半径的球在真实 GelSight 的不同位置压入，拍摄接触图像。标定脚本从每张图减去无接触背景，根据球面几何计算接触区各像素的表面倾角和方向。把法线量化为「倾角 × 方向」的分箱，再对每个分箱、每个颜色通道做最小二乘拟合，得到六个多项式系数，保存到 `polycalib.npz`。 [论文的光学模型与标定](https://arxiv.org/html/2109.04027#S3.SS2) · [原版标定脚本](https://github.com/Robo-Touch/Taxim/blob/main/Calibration/polyTableCalib.py#L174-L202)

**逐帧成像。** TacEx 读取内相机深度和由它估算的压入量，交给 Taxim。Taxim 平移深度图，与标定的静止凝胶高度图合并并平滑，再用中心差分计算表面倾角和方向。对于每个像素，先按倾角和方向查出对应的系数，再代入像素位置求 RGB 变化量，最后加上标定背景。UniVTAC 的 GelSight Mini 配置关闭了 Taxim 的阴影分支。 [Taxim 调用入口](https://github.com/univtac/UniVTAC/blob/0dafa10262e22f486f160a55d6f11aeab12d8e7b/third_party/TacEx/source/tacex/tacex/simulation_approaches/gpu_taxim/taxim_sim.py#L80-L111) · [高度图处理](https://github.com/univtac/UniVTAC/blob/0dafa10262e22f486f160a55d6f11aeab12d8e7b/third_party/TacEx/source/tacex/tacex/simulation_approaches/gpu_taxim/sim/taxim_torch.py#L432-L473) · [查表生成 RGB](https://github.com/univtac/UniVTAC/blob/0dafa10262e22f486f160a55d6f11aeab12d8e7b/third_party/TacEx/source/tacex/tacex/simulation_approaches/gpu_taxim/sim/taxim_torch.py#L225-L258)

```python
# 单像素的简化写法。实际实现批量计算整张图。
features = np.array([x**2, y**2, x*y, x, y, 1])
weights = table[:, tilt_bin, direction_bin, :]  # RGB 三个通道，各六个系数
delta_rgb = weights @ features
rgb = np.clip(background[y, x] + delta_rgb, 0, 1)
```

同样的表面倾角和方向出现在画面中央和边缘时，会查到同一组系数，但代入的像素位置不同，因此可以得到不同的颜色。这让模型能拟合近距离 LED 在传感器内部造成的空间光照差异。Taxim 作者给出的实拍对比图中，第二行是真实触觉图，第三行是仿真图。 [Taxim 实拍与仿真样例](https://publish.illinois.edu/robotouch/taxim-an-example-based-simulation-model-for-gelsight-tactile-sensors/)

### 3. 计算 marker 位置并合成

UniVTAC 在 GelSight Mini 任务里选择了 TacEx 的 FEM 标记路径。初始化时，在静止表面的相机平面坐标上做 Delaunay 三角剖分，为每个标记保存三个支撑顶点和重心权重。每帧用同一组权重对当前顶点插值，得到标记中心的三维位置，再投影为像素坐标。实现还会在投影前扣除约束节点的平均平面漂移。 [标记绑定与投影](https://github.com/univtac/UniVTAC/blob/0dafa10262e22f486f160a55d6f11aeab12d8e7b/third_party/TacEx/source/tacex/tacex/simulation_approaches/fem_based/sim/tactile_sensor_sapienipc_modified.py#L253-L307)

合成时，TacEx 在投影中心用固定像素半径绘制圆点，得到灰度掩膜。把掩膜乘到 Taxim 的 RGB 上，得到 `rgb_marker`。这个绘制过程表现的是**标记中心随凝胶移动**。如果把完整的黑点图案和底纹贴在变形网格上，黑点的轮廓也会随表面拉伸和剪切。 [圆点绘制](https://github.com/univtac/UniVTAC/blob/0dafa10262e22f486f160a55d6f11aeab12d8e7b/third_party/TacEx/source/tacex/tacex/simulation_approaches/fem_based/mani_skill_sim.py#L303-L356) · [RGB 合成](https://github.com/univtac/UniVTAC/blob/0dafa10262e22f486f160a55d6f11aeab12d8e7b/third_party/TacEx/source/tacex/tacex/gelsight_sensor.py#L387-L402)

| 采集字段 | 内容 |
| --- | --- |
| `depth` | 内相机深度图，单位为毫米。 |
| `rgb` | Taxim 生成的触觉 RGB，尚未叠加模拟标记。 |
| `marker` | 参考和当前的标记中心像素坐标。 |
| `rgb_marker` | 叠加模拟标记后的触觉 RGB。 |

[采集字段映射](https://github.com/univtac/UniVTAC/blob/0dafa10262e22f486f160a55d6f11aeab12d8e7b/envs/sensors/tactile.py#L318-L335)

## GenTac 后续的光学工作

GenTac 已有随 FEM 网格变形的贴图和基于 FEM 表面的内相机，分别由 `_texture_rgba()` 和 `render_tactile()` 生成。后续可以将底纹和完整的 marker 图案作为同一张贴图，让两者一起随网格变形。成像可进一步建模 LED 的位置和亮度、反光膜的反射特性及相机响应。用相同压头和轨迹采集真实 GelSight 图像，分别核对彩色压痕和标记轮廓。
