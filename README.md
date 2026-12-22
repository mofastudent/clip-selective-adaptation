# CLIP 在 ImageNet-A 与 ImageNet-R 上的选择性适应

本项目复现 Jiang 等人提出的 [选择性适应方法](https://arxiv.org/abs/2609.08367)，使用 OpenAI CLIP ViT-B/16 和 ResNet-50（RN50），比较 CAS、Random、Energy、MCM 在 **10%、30%、50%、70%** 适应预算下的 Top-1 准确率。每个模型对每张图先做零样本预测，再用测试时提示调优（TPT）得到适应后的预测。四种策略共享这些预测，分别决定哪些图片采用适应后的结果。

[双架构对比 PDF](published/imagenet-a/comparison.pdf) · [实验报告 PDF](published/imagenet-a/report.pdf) · [完整结果 CSV](published/imagenet-a/ImageNet-A_CAS_Top1.csv) · [数据目录与格式](#数据目录与格式)

## 已有结果

### ImageNet-A

两种架构均完成 200 类、7,500 张图片的完整评测。下表是 CAS + TPT 的实测 Top-1，每个模型在四档预算内的最高值用粗体标出。

| CLIP 架构 | 零样本 | 10% | 30% | 50% | 70% | 全量 TPT |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| ViT-B/16 | 47.85% | 50.77% | 54.81% | **54.89%** | 54.87% | 54.67% |
| RN50 | 21.83% | 23.37% | 26.03% | 26.72% | **26.73%** | 26.64% |

以 ViT-B/16 的 50% 预算为例，3,750 张使用 TPT，另外 3,750 张保留零样本预测，总计答对 4,117 张。只运行了一个随机种子，RN50 的 50% 和 70% 仅相差一张答对的图片。

### ImageNet-R

[ViT-B/16 断点](published/imagenet-r/ViT-B-16/)已保存 **11,250 / 30,000 张（37.5%）**。使用匹配的数据与环境，可[从第 11,251 张继续](#从第-11251-张继续)。[进度记录](published/imagenet-r/progress.json)中 RN50 尚未开始。图片按类别顺序读取，前 11,250 张不能代表完整测试集，因此暂不报告 ImageNet-R 的准确率。ImageNet-V2 尚未运行，当前脚本覆盖 A 和 R。

## 快速复核已有结果

无需 GPU、图片、模型权重或作者源码。以下命令使用 **Windows PowerShell 和 Python 3.11**。克隆后从仓库根目录执行后续命令。

```powershell
git clone https://github.com/mofastudent/clip-selective-adaptation.git
cd clip-selective-adaptation
py -3.11 -m venv .cas-metrics
.\.cas-metrics\Scripts\python.exe -m pip install -r requirements-metrics.txt
.\.cas-metrics\Scripts\python.exe verify_results.py
```

看到 `Verified 32 budget points and 4 baselines.` 即为复核通过。脚本用 [ViT-B/16 评分表](published/imagenet-a/ViT-B-16_scores.csv) 和 [RN50 评分表](published/imagenet-a/RN50_scores.csv) 重新排序、分配预算并统计正确数。表中只保留行号、适应前后是否答对、四种选择分数和数值诊断标记。复核覆盖汇总计算，模型前向与适应需要按下文重跑。

如需与作者的评测函数交叉检查，可再运行以下两条命令。这一步只下载固定版本的作者源码，同时核验全部预算及 [AUC 和 AEP](published/imagenet-a/selector_metrics.csv)。

```powershell
.\.cas-metrics\Scripts\python.exe fetch_assets.py --source-only
.\.cas-metrics\Scripts\python.exe verify_results.py --official
```

## 准备推理环境

使用带 NVIDIA GPU 的计算机。原实验使用 RTX 4060 Laptop GPU、Python 3.11、PyTorch 2.5.1 + CUDA 12.1 与 torchvision 0.20.1。先完成上方 `.cas-metrics` 环境的创建和依赖安装。另建 `.venv` 用于推理，避免推理依赖改变预算边界的同分排序。

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu121
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -c "import torch; assert torch.cuda.is_available(); print(torch.cuda.get_device_name(0))"
.\.venv\Scripts\python.exe fetch_assets.py
```

[PyTorch 安装说明](https://pytorch.org/get-started/previous-versions/)列出了其他 CUDA 版本。`fetch_assets.py` 下载并校验[作者源码 370f4e4](https://github.com/sirujiang/selective-adaptation/tree/370f4e4a4280d7e345e44a1e0f125db9bc6687e3)、[OpenAI CLIP](https://github.com/openai/CLIP) 的分词词表和两份权重，图片需单独准备。只跑一个模型时可加 `--models ViT-B-16` 或 `--models RN50`。

离线环境可在联网机器执行上述下载，然后复制完整的 `upstream/` 和 `weights/` 文件夹，再用 `fetch_assets.py --offline` 核对文件。保留 `upstream/selective-adaptation.zip`，校验脚本会将解压后的代码与原包逐项比对。

## 数据目录与格式

从发布方下载 [ImageNet-A](https://github.com/hendrycks/natural-adv-examples) 或 [ImageNet-R](https://github.com/hendrycks/imagenet-r) 的原始 `.tar` 归档。只需下载本次要评测的数据集。请保留官方归档及原文件名，脚本会验证 SHA-256 和类别顺序。

```text
clip-selective-adaptation/
├── data/
│   ├── imagenet-a.tar
│   ├── imagenet-a/
│   │   ├── n01498041/
│   │   │   └── <原始文件名>.jpg
│   │   └── ...                 # 共 200 个类别目录，7,500 张图
│   ├── imagenet-r.tar
│   └── imagenet-r/
│       ├── n01443537/
│       │   ├── art_0.jpg
│       │   └── art_1.jpg
│       └── ...                 # 共 200 个类别目录，30,000 张图
├── weights/
│   ├── ViT-B-16.pt
│   └── RN50.pt
└── upstream/
    ├── selective-adaptation.zip
    └── selective-adaptation-370f4e4a4280d7e345e44a1e0f125db9bc6687e3/
        └── clip/
            └── bpe_simple_vocab_16e6.txt.gz
```

- 两套数据都采用 `ImageFolder` 格式，每个一级子目录是一个 WordNet 类别 ID（WNID），其下直接放原图。保留扩展名及大小写，不用手工制作标签文件。
- 不要增加 `train/`、`val/` 或同名的嵌套目录，也不要把所有图放在同一个文件夹。A 和 R 的类别集合不同，程序会分别核对作者的类别表。
- A 在下方通过 `tar.exe` 解压。R 由 `prepare_cas_r.py` 自动解压并核对。若已解压，也请把对应的原始归档放在 `data/` 下。只有特征缓存无法重现 64 个视图。

## 运行 ImageNet-A

把发布方的 `imagenet-a.tar` 放进 `data/`。如果已有符合上面结构的解压目录，可以跳过第一行。每一步成功后再执行下一步。

```powershell
tar.exe -xf .\data\imagenet-a.tar -C .\data
.\.venv\Scripts\python.exe audit_cas_a.py
.\.venv\Scripts\python.exe cas_imagenet_a.py --models ViT-B-16 RN50
.\.cas-metrics\Scripts\python.exe report_cas_a.py
```

- 两种模型顺序运行。完成后，`output/cas_imagenet_a/ImageNet-A_CAS_Top1.csv` 会列出所有策略、预算和基线。
- 若只运行 ViT-B/16，推理时只传 `--models ViT-B-16`，汇总时使用 `report_cas_a.py --one ViT-B-16`。结果在 `results/cas_imagenet_a/ViT-B-16/top1.csv`。RN50 同理。
- 两种模型都完成并汇总后，可选做混合精度复核，再生成中文版实验报告。PDF 渲染使用 Windows 的等线和 Arial 字体。

```powershell
.\.venv\Scripts\python.exe replay_cas_a.py
.\.venv\Scripts\python.exe render_cas_a.py
```

## 运行 ImageNet-R

### 从第 11251 张继续

克隆后按上面的步骤配置 `.cas-metrics` 和 `.venv`，执行 `fetch_assets.py` 下载两种模型的权重。把官方归档放在 `data/imagenet-r.tar`，或者让 Windows 队列自动下载约 2.19 GB。无需复制断点文件。

```powershell
.\.venv\Scripts\python.exe run_cas_r.py --resume-published
```

该命令先校验并解压本地归档，接着恢复 ViT-B/16 的前 11,250 条预测和四路增强随机状态，继续处理剩余 **18,750 张**。核验完成后，RN50 从第一张开始。已有本地 `results/cas_imagenet_r/ViT-B-16/resume.npz` 时优先使用它，避免回退到仓库版本。

**兼容性**　恢复时严格检查[原始配置](published/imagenet-r/ViT-B-16/progress.json)，包括 GPU 名称 `NVIDIA GeForce RTX 4060 Laptop GPU`、PyTorch `2.5.1+cu121`、torchvision `0.20.1+cu121`、NumPy `1.26.4`、随机种子、权重和数据顺序。不匹配时会停止并列出差异。若设备或版本不同，请在新工作目录按下文从头运行。

**只检查断点**　第一条命令无需数据集或 GPU。若本地已有原始归档，可接着运行后两条，在内存中还原断点并比对原始 SHA-256，不启动模型推理。

```powershell
.\.venv\Scripts\python.exe published_cas_r.py
.\.venv\Scripts\python.exe prepare_cas_r.py
.\.venv\Scripts\python.exe published_cas_r.py --check-data
```

发布版 `resume.npz` 将标签列设为 `-1`，由使用者本地核验过的类别目录恢复。还原后的文件必须与原始断点逐字节一致。另附 28 份 `amp_rng/` 随机状态用于复核混合精度跳过的更新。请使用上面的命令恢复，勿把发布版直接复制到 `results/`。若只想续跑 ViT-B/16，在数据准备完成后运行 `cas_imagenet_r.py --models ViT-B-16 --resume-published`。

### 从头运行或继续本地进度

不带参数时，队列会继续已有的本地运行。若没有本地断点，两种模型都从第一张开始。队列依次执行数据校验、ViT-B/16、RN50、统计核对和报告生成。

```powershell
.\.venv\Scripts\python.exe run_cas_r.py
```

在 `output/cas_imagenet_r/ImageNet-R_实验进度.txt` 查看进度。两种架构均完成后，汇总文件为 `output/cas_imagenet_r/ImageNet-R_CAS_Top1.csv`。PDF 默认写入 `output/pdf/`。

如果只想运行一个架构，可以改为分步执行。下面以 RN50 为例。已有官方归档时跳过下载步骤。

```powershell
.\.venv\Scripts\python.exe get_imagenet_r.py
.\.venv\Scripts\python.exe prepare_cas_r.py
.\.venv\Scripts\python.exe cas_imagenet_r.py --models RN50
.\.cas-metrics\Scripts\python.exe report_cas_r.py --one RN50
```

## 断点、输出与统计口径

推理在第 1、8、20 张后保存初始进度，之后每 50 张保存一次。保留 `results/cas_imagenet_a/` 或 `results/cas_imagenet_r/` 中的本地文件，以同样的环境、设备、权重和数据顺序再次运行原命令即可续跑。全新实验建议使用独立工作目录。请用普通 Python 模式运行完整性检查，避免 `-O` 关闭断言。

| 位置 | 用途 |
| --- | --- |
| [published/imagenet-a/](published/imagenet-a/) | 已核验的报告、基线、评分表和诊断数据 |
| [published/imagenet-r/](published/imagenet-r/) | 进度快照、ViT-B/16 可恢复断点、校验清单与混合精度复核状态 |
| `results/cas_imagenet_{a,r}/` | 本机生成的校验清单、检查点、逐图预测和每个模型的结果 |
| `output/` | 本机重新运行得到的 CSV 和 PDF |

- **预算**等于 `1 - skip_rate`。按作者的[评测函数](https://github.com/sirujiang/selective-adaptation/blob/370f4e4a4280d7e345e44a1e0f125db9bc6687e3/utils/metric.py)对每个策略的分数降序排列，优先跳过高分图片。四档预算下，A 分别适应 750、2,250、3,750、5,250 张，R 分别适应 3,000、9,000、15,000、21,000 张。评测先收集所有图片的两种预测，再离线组合。预算比例不能直接换算为本次运行节省的时间。
- **推理设置**采用作者 A、R 分支的 1 个中心裁剪与 63 个随机缩放裁剪及水平翻转视图，分辨率 224 × 224，`augmix=False`。每张图从初始提示词 `a photo of a` 重新开始，对熵最低的 6 个视图做一步 AdamW 更新，学习率 0.005。主随机种子为 1，Random 排序使用 `RandomState(0)`。
- **数值核对**使用 NumPy 1.24.3 的排序顺序。请参阅[边界同分检查](published/imagenet-a/score_ties.csv)、[环境及校验记录](published/imagenet-a/verification.json)和[混合精度复核](published/imagenet-a/amp_sensitivity.csv)。原始运行保留混合精度保护跳过的更新，ViT-B/16 为 28 次，RN50 为 3 次。降低缩放倍数重试后，八个 CAS 准确率最大变化约 0.027 个百分点。
- **结果列**中 `top1_pct` 表示正确率百分数，`delta_zs_pp` 和 `delta_full_pp` 分别表示相对零样本和全量 TPT 的变化，单位是百分点。`adapted` 是分配给 TPT 的图片数，`amp_skips_in_budget` 记录其中因数值保护跳过更新的次数。

## 来源

这是对 Jiang 等人论文 *[To Adapt or Not to Adapt? Selective Adaptation for Vision-Language Models](https://arxiv.org/abs/2609.08367)* 的独立复现实验。相关方法及评测函数来自[作者项目](https://github.com/sirujiang/selective-adaptation/tree/370f4e4a4280d7e345e44a1e0f125db9bc6687e3)，模型与分词词表来自 [OpenAI CLIP](https://github.com/openai/CLIP)。

仓库只发布上文列出的 ImageNet-R 断点。数据集、逐图真实标签、模型权重、第三方源码、运行环境以及后续生成的本地断点均不随仓库分发。下载和使用外部资源时请遵循各发布方的使用条件。
