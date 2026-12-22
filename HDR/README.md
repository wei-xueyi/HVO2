# HVO₂ HDR 图像识别实验

主线是利用 HVO₂ 的有限振荡与提前停振特性研究 HDR 图像识别。视频是模拟时变光照的一种输入方式。

## 目录与启动方式

本目录为 HDR 项目目录，主入口是 `exposure_whole_process.ipynb`，视频分步流程为 `video_process.ipynb`。支持从 `E:/finate_response`、`HVO2` 或 `HVO2/HDR` 启动这两个 notebook；模块和数据统一从本目录定位，输出写入本目录下的 `outputs/`。

2026-12-22 整理：根目录的 12 个 Python 文件、两个 HDR/video notebook、原 HDR README、预览图以及 `Weizmann_data/`（9 个 AVI）移入本目录。主流程缺失的 `phase_array.py`、`video_process.py` 从本地 Git HEAD 恢复到本目录；已有 `finite_oscillation_model.py` 的用户修改原样保留。迁移前 SHA-256 清单见 `migration_manifest.json`。

`finite_oscillation_model.py` 和 `intrinsic_vo2_model.py` 同时被 OOD/MNIST 实验复用。神经网络及数据现归档在 `HVO2/Sparse NN_backup/`，但 HDR 不导入或读取其中任何文件。HDR 的 Weizmann 数据位于本目录的 `Weizmann_data/`，合成 HDR 输入由 `HDR_create.py` 生成。

## 当前硬件映射架构

Notebook 的板块按信号经过的硬件排列，所有实验参数放在 0.1，全局板块说明位于对应代码单元之前：

| 序号 | 模块 | 输入与输出 |
| --- | --- | --- |
| 0.1 | 全局参数 | 输入来源、起始帧、三档共用快门、积分步长、探测器确认时间、模型参数、增益、CMOS 电荷上下限及映射设置 |
| 0.2 | 合成 HDR 输入 | 生成 PQ 场景、预览图及 Notebook 直方图；不属于硬件 |
| 1 | 快门 | 参数区配置的同一组三档曝光窗口作用于 HVO₂、本征 VO₂ 与 CMOS |
| 2 | 光电探测器阵列（photodetector array） | 裁切场景，映射亮度码到光电流，产生时间分辨电流矩阵 |
| 3.1 | HVO₂ 阵列 | 电流驱动有限振荡，输出相位矩阵；隐变量 `h` 只在阵列仿真内部使用 |
| 3.2 | 本征 VO₂ 阵列 | 共用最长相位轨迹，再按各快门截取；不带 `h`，不会自行停振 |
| 4 | 振荡检测器阵列 | 按参数区检测窗口确认开始与结束，输出逐像素有效时长 |
| 5.1 | 脉冲累积器 | 检测有效区间内累计分数周期，按配置下限和上限饱和 |
| 5.2 | CMOS | 对同一光电流积分并裁剪到 0.1 参数区配置的 CMOS 电荷上下限，使用固定单一增益 |
| 6.1 | 脉冲映射 | 脉冲数除以有效检测时长，保存完整频率图和 HVO₂ 完成度分组图，并显示直方图 |
| 6.2 | 电荷映射 | 按 0.1 参数区配置的固定电荷范围映射到 8-bit，Notebook 展示直方图 |

快门时间、起始帧和检测器窗口以 Notebook 参数区为准；默认积分步长为 0.01 ms（以参数区为准）。时间轴显式加入快门边沿、输入视频帧边界和检测器确认边界，避免事件落在离散步长之间时造成累计误差。

## 当前文件职责

| 文件 | 职责 |
| --- | --- |
| `finite_oscillation_model.py` | HVO₂ 单器件动力学、频率拟合、有限寿命、恢复与相位统计 |
| `intrinsic_vo2_model.py` | 本征 VO₂ 的拟合频率图、整数脉冲累计与截顶、频率图灰度映射 |
| `video_process.py` | HVO₂ 像素仿真、视频输入、电流映射、异常检测及脚本入口 |
| `HDR_create.py` | 合成 HDR 输入与 PQ 编解码，默认仅保存 8-bit 预览 |
| `exposure_whole_process.ipynb` | 实验参数、流程组织、三类曝光比较和直方图展示 |
| `shutter.py` | 共用快门窗口及输入帧裁切 |
| `photodetector_model.py` | 场景到电流映射和经过快门的电流时间轨迹 |
| `phase_array.py` | HVO₂、本征 VO₂ 的相位阵列演化 |
| `oscillation_detector.py` | 从相位变化提取逐像素检测区间 |
| `array_readout.py`、`readout_modules.py` | 窗口读出、脉冲累积与 CMOS 电荷积分 |
| `exposure_mapping.py`、`notebook_viz.py` | 映射、完成度分组、图像和 Notebook 直方图 |
| `validate_exposure_notebook.py` | 不改写实验 Notebook 的干净内核全流程验证 |
| `test_hardware_pipeline.py` | 快门、光电探测、相位阵列、振荡检测与读出边界测试 |

`video_process.py` 仍重新导出本征 VO₂ 的三个旧函数名，现有 Notebook 无需修改导入。新代码可以直接从 `intrinsic_vo2_model` 导入。

## 数据与输出

- 历史拟合依据 `duration-inputcurrent.csv`、`资源 6.svg` 当前工作区不存在；模型使用代码中的拟合函数，运行时不读取它们。
- `PROJECT_CONTEXT.md`、`test_intrinsic_vo2_exposure.py` 在整理前已被删除，未恢复；验证使用现存硬件测试与全流程 notebook。
- `Weizmann_data/`：光照输入视频素材。
- `synthetic_hdr_preview_8bit.png`：合成 HDR 输入预览；完整矩阵在内存中传递。
- `outputs/<时间>-HDR/`：分别保存 `HVO2-output`、`intrinsic-VO2-output` 和 `traditional-output` 的结果图。
- 统计直方图仅在 Notebook 展示。

## 读出定义与 CMOS 校准结果

1. 拟合振荡频率由输入电流决定，是模型内部量。
2. HVO₂ 和本征 VO₂ 的当前读出频率均为按累积器配置范围裁剪后的脉冲数除以检测器有效时长；本征 VO₂ 检测时长等于快门时长，HVO₂ 时长由有限振荡轨迹决定。
4. 频率灰度映射按各图自身的最小值与最大值归一化；不能凭灰度级数直接认定器件物理动态范围。

CMOS 补偿系数和电荷下限、上限直接放在 Notebook 0.1 参数区，不再读取旧转换参考式或按快门计算增益。5.2 按配置边界裁剪电荷，6.2 按相同边界映射到 8-bit，并保留重构前普通曝光的向下取整量化方式。

## 后续整理顺序

后续整理优先继续拆分仍留在 Notebook 的图像输出逻辑；实验参数和三档输出已经集中在硬件流程中。

## 验证

在安装了 `numpy`、`opencv-python`、`IPython`、`nbformat`、`nbclient` 和 `ipykernel` 的 Python 环境中，于此目录下运行。本机已验证环境为 `E:/Anaconda/envs/gnn_vo2/python.exe`：

```powershell
python -B -m unittest -v test_hardware_pipeline
```

运行全尺寸 notebook：

```powershell
python -B validate_exposure_notebook.py
```

验证器默认用当前 Python 创建临时内核从头执行（可用 `--kernel-python` 指定其他解释器），将带输出副本与统计写入 `validation/`，不把执行输出写回实验 Notebook。

2026-12-22 迁移后全尺寸 HDR 验证通过：25,920 像素，显示 17 张预览/直方图图片并生成 11 张硬件结果图。快门为 0.5/1/50 ms，累积器范围为 0–1070，详情见 `validation/report.json`。现存 16 项硬件测试全部通过。

迁移专项检查见 `validation/relocation_checks.json`：两个 HDR notebook 从工作区、HVO2 和 HDR 启动均能定位依赖；三个 OOD/对照 notebook 从四个目录启动的路径定位、共享模块导入和 MNIST 数据目录检查通过（未重新训练网络）。9 个 AVI 均成功解码；视频 notebook 完整读取 43 帧、144×180 视频，并在 3×3 像素抽样上执行后续全部单元，生成 5 张结果图，未执行全尺寸逐像素视频仿真。

源 notebook 保留了历史执行输出，其中可能显示旧机器路径；它们不参与路径计算。最新 HDR 执行副本为 `validation/exposure_whole_process.executed.ipynb`。

独立性验证见 `validation/isolation_validation.json`：只复制 HDR 代码、notebook 和 Weizmann 数据到独立临时目录，不复制 Sparse NN_backup 或 MNIST 数据，在该目录执行 16 项硬件测试和完整 HDR 主流程。将 Sparse NN_backup 压缩或移走不会影响 HDR。
