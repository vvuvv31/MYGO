# SMK 分子计分

在启用体素计分的 YAML 中加入以下设置即可输出三个分子。

```yaml
enable_voxel_scoring: true
smk_table_file: examples/SMK_table.txt
dose_to_medium: false
```

`dose_to_medium` 独立控制 MYGO 原有的物理剂量输出。需要同时保存物理剂量时，设为 true 并配置 `dose_to_medium_name: dose` 和 `dose_to_medium_type: mhd`。

GPU 按带电粒子的 Z 和步前能量（MeV/u）查表。每个体素分别累加 ΔD × zd、ΔD × zdStar、ΔD × zn，写入 `smk/Ad`、`smk/AdStar`、`smk/An`，单位均为 Gy²，格式为 MHD 和 float32 RAW。三个分子与物理剂量使用相同的体素质量和剂量缩放系数。每批单独保存，合并及后续计算交给后处理。稀疏 Dij 路径只计算物理剂量。

查表遵循 [TOPAS SMK 计分器](https://github.com/vvuvv31/topas_SMK_scorer_extension) 的默认插值方式。直接读取 pyMKM 表。每个 Fragment 段从行首开始，元素从 H 起按原子序数连续排列，每段至少两行，能量递增。程序按表中顺序使用数据，不做校验或排序。按能量对数插值，超界能量取端点，超过表中最大 Z 时使用最后一个元素。忽略 CellType 和 Parameter 表头。MYGO 将电离损失局部沉积，未显式输运 δ 电子。
