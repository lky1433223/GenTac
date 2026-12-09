# UniVTAC 资产

[原始仓库 assets 目录](https://github.com/univtac/UniVTAC/tree/0dafa10262e22f486f160a55d6f11aeab12d8e7b/assets) 固定在 0dafa10。`source/` 保留 69 个原文件和相对路径，包括 40 个物体 USD、13 个场景文件、5 个纹理文件和 11 个机器人相关文件。Git blob 哈希见 [manifest.json](manifest.json)。随附上游 [LICENSE](LICENSE)，部分原文件含独立的第三方版权与许可声明，再分发前需逐项核实。

## 显示与材质

八项基准使用 19 个物体，运行时读取 `visual/` 里的显示网格和清单中的材质，无需安装 Isaac Sim 或 OpenUSD。纯刚体模式继续使用 Genesis 自带的 Panda，双指采集沿用 GenTac 的传感器和安装。机器人配置及未被任务引用的场景和随机贴图保留在原目录中，不自动替换这些设置。

- 显示数据用 OpenUSD 26.11 从默认 prim 的 Mesh 提取，按 faceVertexIndices 展开顶点，保留逐面角法线和 primvars:st。RoughPrism 原件没有 UV。材质来自 ComputeBoundMaterial 的 glTF MDL 节点，保存线性基色、透明度、粗糙度和金属度，按 sRGB 标准转为 Genesis 光栅着色器接收的 8 位颜色。物体不带图片纹理。显示网格在 Genesis 1.4.6 建场前通过单个 RigidVisGeom 的 desc.vmesh 挂载。
- `plate.usda` 的 1 × 1 × 0.005 m 桌板按原 UV 加载 Cherry 的 BaseColor、法线和 ORM。沿用原 MDL 的零 AO 混合，ORM 的 G、B 通道控制粗糙度和金属度。桌板中心位于 (0.5, 0, −0.0025) m，使顶面吻合已有的 z=0 接触平面，不增加碰撞。
- `base0.exr` 用 OpenEXR 读取。Genesis 光栅预览使用球面平均辐射的一半作环境光，扣除这部分后按上半球三个方位区间、立体角和能量加权得到方向光。结果随清单保存，不能复现 Isaac 的完整穹顶光照或色调映射。新物理存档嵌入显示网格、材质及桌板底色贴图。离线几何回放使用简化明暗，录制的相机 RGB 保留 Genesis 渲染结果。
- 另有 20 个任务外物体提取了显示数据。原版 Bar_Cone.usd 只有空 Xform，Hammer.usd 引用的三个 Image_*.png 不在上游仓库，保留原件和已有数据，不补造缺失内容。这两项不在八个任务内。

## 接触几何

19 个 OBJ 均由同名 USD 转换，单位为米，沿用原资产原点和局部坐标。转换时按 Git blob ID 核验了原件。物理碰撞沿用 OBJ。

一般模型提取三角面、合并重复点并统一绕序。HDMISlot 焊接接缝并修复法向。KeySlot 采用 USD 的 tet_surf_points 与 tet_surf_indices，坐标规整至 1 µm，供 TetGen 重新四面体化。Bottle 和 BottleLift 的原表面在瓶肩有非流形接缝，按 BottleLift 顶点提取的轴对称轮廓旋转 32 段生成闭合表面。依次的半径和高度（mm）为 (18.75, 0)、(25, 6.22)、(25, 93.78)、(18.75, 100)、(12.5, 106.22)、(12.5, 143.78)、(6.25, 150)。Bottle 绕 Y 旋转 −90°。
