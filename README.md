# HVO₂ 实验项目

当前工作目录：`E:\finate_response\HVO2`。目录整理与验证日期：2026-12-22。

本项目分为 HDR 图像曝光实验和稀疏神经网络实验两部分；进一步的 OOD（分布外检测）实验归入神经网络备份目录。

**HDR 可以独立运行，不依赖 `Sparse NN_backup/` 中的代码、数据或结果。将 SparseNN 压缩、移走后，HDR 仍可运行。** 神经网络实验会反向复用 `HDR/` 内的器件模型，因此 SparseNN 备份目前还需要同级 `HDR/` 才能恢复运行。

## 1. 当前目录结构

```text
HVO2/
├── README.md
├── HDR/                                      # 当前 HDR 项目
│   ├── README.md
│   ├── exposure_whole_process.ipynb          # HDR 主入口
│   ├── video_process.ipynb                   # 视频分步流程
│   ├── HDR_create.py                        # 合成 HDR 输入、PQ 编解码
│   ├── finite_oscillation_model.py           # HVO₂ 单器件模型，供神经网络复用
│   ├── intrinsic_vo2_model.py               # 本征 VO₂ 模型，供神经网络复用
│   ├── video_process.py                     # 视频读取、像素仿真与脚本入口
│   ├── shutter.py                           # 快门窗口
│   ├── photodetector_model.py               # 光电流映射与时间轨迹
│   ├── phase_array.py                       # 相位阵列演化
│   ├── oscillation_detector.py              # 振荡区间检测
│   ├── array_readout.py                     # 窗口读出
│   ├── readout_modules.py                   # 脉冲累计、CMOS 电荷积分
│   ├── exposure_mapping.py                  # 图像映射与完成度分组
│   ├── notebook_viz.py                      # Notebook 可视化
│   ├── test_hardware_pipeline.py            # 硬件流程测试
│   ├── validate_exposure_notebook.py        # 干净内核执行主流程
│   ├── Weizmann_data/                       # 9 个输入视频
│   ├── synthetic_hdr_preview_8bit.png        # 合成 HDR 预览
│   ├── outputs/                             # HDR、视频运行结果
│   └── validation/                          # 执行副本、报告与验证日志
├── Sparse NN_backup/                        # 神经网络实验与数据
│   ├── README.md
│   ├── translated_mnist_sparse_hvo2_vo2_experiment.ipynb
│   ├── translated_mnist_hvo2_vo2_experiment.ipynb
│   ├── translated_mnist_full_network_device_pipeline.ipynb
│   ├── translated_mnist_full_network_device_pipeline (1).ipynb
│   ├── translated_mnist_full_network_device_pipeline (2).ipynb
│   ├── hvo2_hidden_neuron_single_layer.ipynb
│   ├── data/                                # 原 HVO2/data，已整体迁入
│   │   ├── MNIST/raw/                       # MNIST 原始数据
│   │   ├── fixed_budget_one_epoch_check/
│   │   ├── fixed_budget_runs/
│   │   └── sparse_budget_runs/              # 既有权重、统计和训练结果
│   ├── project_paths.py                     # 共享路径与历史快照适配
│   ├── validate_layout.py                   # 无训练的布局检查
│   ├── layout_validation.json               # 布局检查报告
│   ├── HDR-legacy/                          # 历史 HDR 文件，原样归档
│   └── OOD-backup/
│       ├── README.md
│       ├── Spare_NN_OOD.ipynb               # 此备份原有的 MNIST OOD 版本
│       ├── Intrinsic_NN_Compare.ipynb        # 此备份原有的 VO₂ 对照版本
│       ├── MNIST-current/                   # 整理前位于 SparseNN 根目录的版本
│       ├── ODD/                             # 原 ODD 子目录，保留历史版本
│       ├── heartbeats_OOD_mainline.ipynb     # 心拍 OOD 主入口
│       ├── heartbeats_current_sweep/         # 电流扫描
│       ├── heartbeats_depth_comparison/      # 网络深度对照
│       ├── heartbeats_step_guard/            # 训练步保护对照
│       ├── linear_mapper_experiment/        # 电流映射实验
│       ├── response_mechanism/               # 响应机制实验
│       ├── ECG-data/                        # 原始心电数据、清点和审计脚本
│       └── heartbeats_data/                 # 心拍处理结果、ID/OOD 池、本地依赖
├── .git/                                    # 版本管理
├── .gitignore
└── __pycache__/                             # 运行缓存，不是源码入口
```

以上展示主要入口；各子目录还保留了上下文、历史结果、迁移清单和辅助脚本。根目录已不再存放 `data/`、OOD notebook 或散落的业务 Python 文件。

## 2. 依赖与数据归属

箭头表示左侧运行时使用右侧文件：

```text
HDR 主流程 / 视频流程 ──→ HDR 内部模块、Weizmann_data
稀疏网络 / MNIST OOD ──→ HDR 中的共享器件模型 + Sparse NN_backup/data
心拍 OOD            ──→ HDR 中的共享器件模型 + OOD-backup/heartbeats_data
心拍预处理与审计      ──→ OOD-backup/ECG-data + OOD-backup/heartbeats_data
```

| 数据或模块 | 当前路径 | 使用范围 |
| --- | --- | --- |
| HVO₂、本征 VO₂ 共享模型 | `HDR/finite_oscillation_model.py`、`HDR/intrinsic_vo2_model.py` | HDR 与神经网络实验 |
| HDR 合成输入 | 由 `HDR/HDR_create.py` 在内存中生成 | HDR |
| Weizmann 视频 | `HDR/Weizmann_data/` | HDR 视频输入 |
| MNIST 与训练结果 | `Sparse NN_backup/data/` | 神经网络与 MNIST OOD；HDR 不使用 |
| MIT-BIH 原始心电数据 | `Sparse NN_backup/OOD-backup/ECG-data/mit-bih-arrhythmia-database-1.0.0/` | 心拍预处理、审计 |
| 心拍处理结果与样本池 | `Sparse NN_backup/OOD-backup/heartbeats_data/` | 心拍 OOD |

`project_paths.py` 统一声明神经网络的模型和数据位置，并对需要执行的历史源码快照做内存中的路径适配。HDR 不导入该文件。

## 3. 运行 HDR

主要依赖包括 `numpy`、`opencv-python`、`IPython`、`nbformat`、`nbclient`、`jupyter_client` 和 `ipykernel`。本机已验证的解释器是 `E:\Anaconda\envs\gnn_vo2\python.exe`。

### 交互运行

打开 [HDR 主流程](HDR/exposure_whole_process.ipynb)，选择具有上述依赖的 Python 内核，从头执行。输入来源、快门时间、积分步长、器件参数、增益与映射设置集中在 **0.1 参数区**；实际配置以 notebook 为准。

需要视频分步实验时，打开 [video_process.ipynb](HDR/video_process.ipynb)。两个 notebook 支持从工作区根目录、`HVO2` 或 `HDR` 启动；数据与输出均定位到 `HDR/`。视频逐像素仿真与主流程是不同的运行入口，耗时取决于输入和仿真配置。

### 命令行验证

以下 PowerShell 命令均从 `HVO2` 目录执行：

```powershell
Set-Location "E:\finate_response\HVO2"

# 硬件流程测试
& "E:\Anaconda\envs\gnn_vo2\python.exe" -B -m unittest discover -s ".\HDR" -p "test_*.py" -v

# 用干净内核完整执行 HDR 主流程
& "E:\Anaconda\envs\gnn_vo2\python.exe" -B ".\HDR\validate_exposure_notebook.py"
```

验证器默认用启动它的 Python 作为 notebook 内核；若要指定其他环境，可追加 `--kernel-python "其他环境的python.exe"`，该环境也需具备 notebook 运行依赖。

HDR 主流程结果写入 `HDR/outputs/<时间>-HDR/`，包括 `HVO2-output`、`intrinsic-VO2-output`、`traditional-output`。验证器将带输出副本和统计写入 `HDR/validation/`，不会把执行输出写回源 notebook。合成输入预览可能在运行时重新生成。

## 4. 运行稀疏网络与 OOD

神经网络实验除基础科学计算依赖外，还会使用 `torch`、`torchvision`、`scipy`、`scikit-learn`、`matplotlib` 等；具体以各入口的导入单元为准。部分心拍处理脚本通过 `heartbeats_data/.python_deps/` 加载 `wfdb`，部分报告渲染脚本另需 `PyQt5`。本机已执行配置检查的环境是 `E:\Anaconda\envs\mybrian\python.exe`。

| 任务 | 入口 |
| --- | --- |
| 稀疏空间网络对照 | `Sparse NN_backup/translated_mnist_sparse_hvo2_vo2_experiment.ipynb` |
| 其他器件网络实验 | SparseNN 根目录的其余 5 个 notebook，职责见子目录 README |
| MNIST OOD 与 VO₂ 对照 | `Sparse NN_backup/OOD-backup/` 内的两个主线 notebook |
| 其他保留版本 | `OOD-backup/MNIST-current/`、`OOD-backup/ODD/` |
| 心拍 OOD | `Sparse NN_backup/OOD-backup/heartbeats_OOD_mainline.ipynb` |

同名 notebook 属于不同时间或实验版本，整理时未相互覆盖。机制实验继续引用 `OOD-backup` 根目录原有版本；比较结果时应记录实际使用的文件路径和参数。

神经网络 notebook 已检查从工作区、`HVO2`、`Sparse NN_backup`、`OOD-backup` 及其子目录定位依赖。运行前仍需选择正确的 Python 内核，并从头执行配置和定义单元。

从 `HVO2` 目录执行无训练布局检查：

```powershell
& "E:\Anaconda\envs\mybrian\python.exe" -B ".\Sparse NN_backup\validate_layout.py"
```

该命令检查语法、路径、共享模型导入和快照适配，报告写入 `Sparse NN_backup/layout_validation.json`，不会训练模型或重建数据。实际训练、参数扫描、数据预处理脚本会产生或更新各自的输出，执行前应阅读相应脚本和参数。

## 5. 运行与备份注意事项

- **路径中的空格要加引号。** PowerShell 调用完整解释器路径时使用 `& "...python.exe"`，`Sparse NN_backup` 下的脚本路径也应加引号。
- **保留当前相对层级。** 神经网络路径定位依靠同级 `HDR/` 和 `Sparse NN_backup/project_paths.py`；随意更名或拆散目录后，需要同步修改定位逻辑。
- **SparseNN 可压缩归档，HDR 无需随之更改。** 如果以后只解压 SparseNN 并运行神经网络，仍需恢复同级 `HDR/` 中的共享模型；当前 zip 不能视为脱离 HDR 的独立运行包。
- **不要使用 `HDR-legacy` 作为当前 HDR 入口。** 其中是历史源码、测试和上下文，不是完整可独立运行的项目；当前代码位于 `HDR/`。
- **旧输出中的路径属于历史记录。** 源 notebook、结果 JSON 和上下文可能仍显示旧机器或迁移前的绝对路径；当前运行位置以活动代码和本 README 为准，最新执行结果应查看验证副本及报告。
- **重跑训练与预处理会影响结果目录。** 布局检查不代表重新训练。心拍数据构建、替换、恢复等参数的行为应按脚本帮助确认；此次整理未重建数据，也未重新训练网络。

## 6. 已完成的验证与范围

2026-12-22 整理后的验证记录：

| 验证项 | 结果与范围 | 记录 |
| --- | --- | --- |
| HDR 硬件测试 | 16 项通过 | `HDR/validation/isolation_validation.log` |
| 完整 HDR 主流程 | 25,920 像素，17 张内嵌预览/直方图，11 张结果图 | `HDR/validation/report.json` |
| HDR 独立性 | 只复制 HDR 代码、notebook 与 Weizmann 数据到临时目录，测试与完整主流程通过 | `HDR/validation/isolation_validation.json` |
| 视频依赖 | 9 个 AVI 均可解码；视频 notebook 完整读取输入，并在 3×3 像素抽样上执行后续流程；未执行全尺寸逐像素视频仿真 | `HDR/validation/relocation_checks.json` |
| SparseNN/OOD 布局 | 51 份源码语法检查、14 个 notebook 的 5 种启动目录检查、39 项脚本输入路径检查通过 | `Sparse NN_backup/layout_validation.json` |
| 神经网络配置单元 | 14 个 notebook 的实际配置单元执行通过；未重新训练或验证历史训练指标 | 同上，`actual_configuration_execution` 字段 |
| MNIST 与结果迁移 | 87 个文件迁移前后 SHA-256 一致 | `Sparse NN_backup/data_migration_manifest.json` |

更早的迁移报告记录的是当时的布局；当前路径以本 README 和最新的 `layout_validation.json` 为准。重新运行布局检查会更新该报告，实际配置单元的单独执行记录可能被新的报告替换。

## 7. 详细说明

- [HDR 实验、模块职责与验证说明](HDR/README.md)
- [稀疏网络备份说明](<Sparse NN_backup/README.md>)
- [OOD 实验与数据说明](<Sparse NN_backup/OOD-backup/README.md>)
