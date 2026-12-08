# GenTac 完整流程

在仓库根目录按 [README](../README.md) 安装后运行。每个示例都会执行真实仿真、光学计算、独立视频导出和综合展示。只想处理已有存档时使用 [scripts](../scripts)，不会重复仿真。

每次完整仿真默认导出 5 个物理视频（scene、physics、force、wrench、marker），另有触觉视频和综合检查视频。物理视频和综合检查视频均默认使用 Volume。想观察表面时，在示例的物理渲染命令末尾加上 `"--view", "surface"`，在 Review 命令中加上 `"--physics-view", "surface"`。需要排查问题时，单独运行 `python scripts/render_physics.py 实验目录 --type debug`。

每个示例直接调用 `scripts/` 下的命令。打开示例即可修改传感器、后端、动作和渲染参数。运行前会打印完整命令，加 `--dry-run` 只预览命令，不启动仿真或写入结果。例如 `python examples/02_sliding.py --dry-run`。

| 命令 | 实验 |
| --- | --- |
| `python examples/01_indentation.py` | 球头下压、保持、释放 |
| `python examples/02_sliding.py` | 沿 X 方向滑动 |
| `python examples/03_twisting.py` | 圆柱下压后绕 Z 轴旋转 30° |
| `python examples/04_grasp.py` | Franka 双指抓取、抬升、保持和释放 |
| `python examples/05_compare_backends.py` | 同轨迹 FEM 与 MPM，并排检查 |
| `python examples/06_compare_sensors.py` | 五款传感器分别仿真，按时间对照 |
| `uv run --frozen --extra pathtrace python examples/07_compare_optics.py` | 复用一份物理记录，对照 Raster 与 32 spp 光追 |
| `python examples/08_custom_texture.py --texture ./material.png` | 方形白光传感器，省略贴图使用内置图 |
| `python examples/09_shape_collection.py` | 逐个运行 UniVTAC 14 种接触形状，耗时较长 |
| `python examples/10_force_control.py` | 圆柱法向加载后施加绕 Z 力矩，再卸载 |

程序会打印输出目录。比较实验的各次运行分别存放，综合对照视频在本次实验根目录。长流程建议先跑单组，运行开销取决于接触状态、离散精度和光学分辨率。
