# WasteVision — 基于深度学习的生活垃圾图像分类系统

面向本科毕业设计的六分类原型。v1.1.0 将真实训练的轻量 CNN 权重直接内置到 APK，在 Android 手机/平板端执行图像分类；相册、摄像头、置信度、投放建议及历史记录全部离线可用。原 Python 推理服务与四种网络训练代码继续保留，用于论文研究与可选部署。

**版本：1.1.0 · 完全离线测试版。** 无需网络、登录、电脑或 Python 服务，APK 内置经过真实训练的六分类权重。测试集准确率 75.84%，宏 F1 0.7656（712 张测试集图像），不等同于论文最终指标。

## APK 下载

- **[直接下载 WasteVision-1.1.0.apk](https://github.com/fanyiwei233/WasteVision/releases/download/v1.1.0/WasteVision-1.1.0.apk)**（完全离线版）
- [Release 发布页](https://github.com/fanyiwei233/WasteVision/releases/tag/v1.1.0)
- [旧版联网客户端 v1.0.0](https://github.com/fanyiwei233/WasteVision/releases/tag/v1.0.0)
- [离线模型技术说明与实测指标](docs/OFFLINE.md)
- [SHA-256 校验值](dist/SHA256SUMS)
- Android 6.0（API 23）及以上；编译 SDK 35，target SDK 34。支持 Android 手机、兼容 Android APK 的鸿蒙 4.x 平板；鸿蒙 NEXT 不属于 Android 兼容范围。实际设备兼容性仍需真机验证。
- APK 内置 TinyCNN 模型文件；Manifest 不申请 INTERNET 权限，图片不会上传。安装后即可识别。
- 这是供毕设演示的测试签名 APK，不适合直接发布应用商店。

## 1. 需求及当前实现状态

| 开题任务 | 代码/方案 | 当前状态 |
|---|---|---|
| 塑料、纸张、金属、玻璃、厨余、其他六类 | `ml/labels.py`，固定标签顺序 | 已实现 |
| TrashNet/TACO/自采合并、去重、清洗 | `ml/import_datasets.py`、`ml/prepare.py` | 导入处理脚本已实现；需实际数据与人工复核 |
| 7:1.5:1.5 划分与 224×224 | 分组分层划分、统一预处理 | 已实现，分组会使比例略有偏差 |
| 随机翻转、裁剪、亮度对比度、Mixup | `ml/data.py`、`ml/train.py` | 已实现 |
| ResNet-50 / VGG16 基线 | torchvision ImageNet 迁移学习 | 训练代码已实现，权重待训练 |
| MobileNetV3 / EfficientNet-B0 | 同一数据划分下的对照实验 | 训练代码已实现，指标待实测 |
| 类别权重 / AdamW / 余弦退火 / 早停 | `ml/train.py` | 已实现 |
| 混淆矩阵、错误图像清单、参数量、FLOPs、推理时间 | `ml/evaluate.py` + `ml/compare.py` | 代码已实现，指标待实测 |
| 注意力、难例挖掘、Focal Loss | 空间注意力 + 通道注意力；高错误概率重采样 | 已实现可选实验 |
| 复杂场景增强 | 随机擦除、裁剪、色彩变化、真实 TACO 图像 | 可用；背景替换与 Mosaic 拼接未实现，留作扩展 |
| 通道剪枝、蒸馏、INT8 | 轻量模型末端投影物理剪枝、蒸馏训练、ORT 静态 QDQ 量化 | 代码已实现，训练与压缩质量待验证 |
| PyTorch / ONNX 服务 | `backend/app.py` | 接口测试已通过，正式模型待训练（可选后端） |
| Android 端侧推理 | TinyCNN + 内置真实权重 | 已训练及验证；完全离线，无 INTERNET 权限 |
| 相册上传、摄像头实时识别 | Android Java 客户端，约每 1.2 秒尝试取帧 | APK 编译成功，待真机联调 |
| 置信度/投放建议/记录统计 | Android 本地 SQLite + 服务端 SQLite | 已实现，接口测试已通过 |
| ≥5000 张、准确率 ≥92%、宏 F1≥0.90 等 | 实际验收标准 | **尚未验证，不是当前成绩** |

这里的六类按图像材质/对象分类，不等于各城市的四分类投放标准。建议结合当地规定，危险品等特殊垃圾不得仅凭模型决定投放。

## 2. 系统架构

```mermaid
flowchart LR
    D[TrashNet / TACO / 自采图像] --> P[人工标注与清洗]
    P --> S[分组分层划分]
    S --> T[PyTorch 迁移学习]
    T --> E[模型评估与比较]
    E --> C[蒸馏 / 剪枝 / INT8]
    C --> O[ONNX 权重]
    O --> I[Python 推理服务]
    A[Android 相册 / 摄像头] --> M[本机 TinyCNN]
    M -->|类别 / 置信度 / 建议| A
    T --> M
    I --> DB[(服务端 SQLite)]
    A --> L[(本机 SQLite)]
```

**识别原理：** APK 内置 TinyCNN 的输入为 64×64 RGB，归一化至 [-1,1]，四层卷积与两层全连接输出六类 logits，经 softmax 得到概率。论文正式实验与可选 Python/ONNX 后端仍使用 224×224、ImageNet 均值标准差。最大概率的类别作为输出；置信度低于 60% 会提示人工复核。此阈值是工程默认值，需在验证集上调整；softmax 概率不等同于真实正确率。

## 3. 从零开始运行（Windows 11）

### 3.1 环境安装

安装 Git、Python 3.10 或 3.11、JDK 17 与 Android Studio。使用 GPU 训练时，先按照 PyTorch 官方安装指导选择与驱动兼容的 CUDA 版本；没有 NVIDIA GPU 也可以 CPU 运行，但训练较慢。

```powershell
git clone https://github.com/fanyiwei233/WasteVision.git
cd WasteVision
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements-train.txt -r requirements-server.txt
```

Linux / macOS 改为 `python3 -m venv .venv`、`source .venv/bin/activate`。如果仅部署已导出的 ONNX 模型，安装 `requirements-server.txt` 即可。

### 3.2 数据来源与标注

- TrashNet：<https://github.com/garythung/trashnet>；纸板并入纸张，原 trash 类需逐张核查。
- TACO：<https://github.com/pedropro/TACO>；使用场景图及 COCO 标注，脚本仅映射明确材质/类别，从实例边界框裁出单目标，不直接把整张多物体图片标为某一种垃圾。
- 自采数据：补齐厨余及其他垃圾，覆盖自然光、暗光、复杂背景、透明反光、遮挡和变形。不要采集含隐私信息或不具备使用权的图像。
- 原始图片及其授权由操作者取得并维护，不将第三方数据集直接打包进仓库。

建议目录：
```text
data/
  trashnet/
    cardboard/ glass/ metal/ paper/ plastic/ trash/
  taco/
    annotations.json
    batch_1/ ...
  custom/
    plastic/ paper/ metal/ glass/ food/ other/
```

```powershell
python -m ml.import_datasets --trashnet data/trashnet --taco data/taco --custom data/custom --output data/review.csv
```

人工打开 `review.csv` 逐张检查：修正模糊类别、删去有争议/多对象样本、统一同一实物或连拍序列的 `group`。如果同一个场景确实包含多个类别，应手动在场景层划分，避免测试泄漏；当前分组脚本拒绝冲突标签，不自动解决多标签分组。标注表样例（路径仅为格式示范）：

```csv
path,label,group
custom/plastic/bottle01.jpg,plastic,session01-bottle01
custom/food/apple01.jpg,food,session02-apple01
```

```powershell
python -m ml.prepare --input data/review.csv --output data/split.csv --seed 42 --blur-threshold 25
```

去除像素级重复、过小或无法读取的图片，并用拉普拉斯方差作模糊初筛。不同压缩或裁剪的近重复仍需人工核对。分组前确保同一个物体的相关照片在同一 split。检查控制台各类计数，至少 5000 张是**采集目标**，不是本仓库的既成数据量。

### 3.3 四种模型的训练

```powershell
python -m ml.train --manifest data/split.csv --model resnet50 --out runs/resnet50 --epochs 40
python -m ml.train --manifest data/split.csv --model vgg16 --out runs/vgg16 --epochs 40 --batch 8
python -m ml.train --manifest data/split.csv --model mobilenet_v3 --out runs/mobilenet --epochs 40
python -m ml.train --manifest data/split.csv --model efficientnet_b0 --out runs/efficientnet --epochs 40
```

初次使用会下载 ImageNet 预训练权重（联网）。离线可使用 `--no-pretrained`，但这意味着从头训练，不能称为迁移学习。默认批量 32、AdamW、初始学习率 3e-4、余弦退火、类别加权交叉熵、Mixup 0.2；验证宏 F1 连续 8 轮不改善即早停。每次运行输出 `best.pt`、`curves.csv` 和 `config.json`。

进阶实验（与默认 MobileNetV3 在相同划分下比较）：

```powershell
python -m ml.train --manifest data/split.csv --model mobilenet_v3 --out runs/optimized --attention --hard-mining --focal 2
python -m ml.train --manifest data/split.csv --model mobilenet_v3 --out runs/distilled --teacher runs/resnet50/best.pt
python -m ml.plot_curves runs/optimized/curves.csv
```

注意力包含最后特征图空间注意力与分类头通道注意力；难例采样通过近期低正确类概率增加抽样权重；蒸馏使用温度 2 的 KL 散度与监督损失混合，系数分别为 0.3 和 0.7。建议逐项做消融实验，不把所有改动合并后归因给单个模块。

### 3.4 实验评估

```powershell
python -m ml.evaluate --manifest data/split.csv --weights runs/resnet50/best.pt --output runs/eval-resnet --device cpu
python -m ml.evaluate --manifest data/split.csv --weights runs/vgg16/best.pt --output runs/eval-vgg --device cpu
python -m ml.evaluate --manifest data/split.csv --weights runs/mobilenet/best.pt --output runs/eval-mobile --device cpu
python -m ml.evaluate --manifest data/split.csv --weights runs/efficientnet/best.pt --output runs/eval-efficient --device cpu
python -m ml.compare runs/eval-resnet/metrics.json runs/eval-vgg/metrics.json runs/eval-mobile/metrics.json runs/eval-efficient/metrics.json --out runs/comparison.csv
```

输出准确率、macro F1、各类 precision/recall/F1、混淆矩阵 CSV/PNG、错分类样本 CSV、参数量、估计 FLOPs（按 2 FLOPs/MAC）、推理平均值和 P95。计时预热 10 次、batch=1，不含图片读取、网络与界面延迟；GPU 需要真实 CUDA 设备。实际训练、评估和准确率不在 APK 编译过程中自动发生。

### 3.5 导出、剪枝、量化

```powershell
python -m ml.export --weights runs/distilled/best.pt --out runs/model.onnx
python -m ml.export --weights runs/distilled/best.pt --out runs/pruned.onnx --prune 0.2 --int8 runs/model-int8.onnx --manifest data/split.csv
python -m ml.evaluate --manifest data/split.csv --weights runs/distilled/best.pt --onnx runs/model.onnx --output runs/eval-onnx
python -m ml.evaluate --manifest data/split.csv --weights runs/distilled/best.pt --onnx runs/model-int8.onnx --output runs/eval-int8
```

剪枝按卷积权重和 BN 通道缩放量评分，实际缩小 MobileNetV3 / 非注意力 EfficientNet-B0 末端投影、BN 和第一分类层；目前不支持任意层自动剪枝。剪枝可能需要重新微调，脚本当前直接导出并评估精度。INT8 用训练集最多 200 张图像标定，采用 QDQ 格式，不用测试集标定；是否提速取决于执行算子与设备。导出附带类别顺序元数据。模型选定前比较精度下降是否 ≤2 个百分点。

### 3.6 启动可选研究用推理服务（v1.1.0 APK 无需此步骤）

```powershell
$env:WASTE_MODEL = "runs/model.onnx"
python -m uvicorn backend.app:app --host 0.0.0.0 --port 8000
```

Linux:
```bash
WASTE_MODEL=runs/model.onnx python -m uvicorn backend.app:app --host 0.0.0.0 --port 8000
```

浏览器访问 `http://127.0.0.1:8000/docs` 打开 API 交互文档，`/health` 中 `ready=true` 表示六分类模型已加载。缺失模型时返回 503，不输出随机结果。也可将 `WASTE_MODEL` 指向训练产生的 .pt（需安装训练依赖），PyTorch GPU 推理另设 `WASTE_DEVICE=cuda`。

测试单图（Windows 用 curl.exe）：
```powershell
curl.exe -H "Content-Type: image/jpeg" --data-binary "@data/custom/plastic/bottle01.jpg" http://127.0.0.1:8000/predict
```

上述服务用于独立 Python/ONNX 研究实验或历史联网版 v1.0.0，当前 v1.1.0 APK 已取消服务地址和网络访问。若部署研究用后端，请限制在可信局域网；公网部署需 HTTPS 和身份认证。

## 4. Android 操作（无需服务器）

1. 从 Release 安装 v1.1.0 APK。
2. 「本地模型」可查看本机模型是否已加载，无需连接设置。
3. 「识别」选择相册中单件垃圾图片，纯本地执行六分类 CNN。
4. 授权摄像头，开启实时识别；APP 每约 1.2 秒尝试抽取一帧，仅允许一条推理在途。
5. 查看类别、置信度、建议及本机推理延迟；低于 60% 提示复核。
6. 「记录」查看本机 SQLite 记录与各类统计。不保存原图，不连接后台。

飞行模式下仍可执行第 2–6 步；真机飞行模式实际操作尚待实测。离线训练复现步骤及真实测试指标参见 [OFFLINE.md](docs/OFFLINE.md)。

### 自己编译 APK

Android Studio 打开仓库根目录，等待 Gradle sync。安装 SDK Platform 35、Build Tools 35.0.0 与 JDK 17。
```powershell
.\gradlew.bat :app:assembleDebug
```
Linux / macOS：`./gradlew :app:assembleDebug`。
生成路径 `app/build/outputs/apk/debug/app-debug.apk`。GitHub Actions 工作流（若启用且拥有 Actions 权限）也可以重复构建。在不同机器上 debug 签名可能不同，安装新构建时如签名冲突需卸载旧测试版（会清除本机历史）。

## 5. 可选研究用后端 API 协议（非离线 APK 所需）

请求：
| 方法 | 路径 | 含义 |
|---|---|---|
| GET | /health | 模型状态、模型名及固定类别顺序 |
| POST | /predict | 原始 JPEG/PNG/WebP 字节（最大 8 MiB） |
| GET | /history?limit=100 | 服务器识别历史，最多 500 条 |
| GET | /stats | 服务器按类别聚合的记录数量 |

成功响应字段（实际值由训练权重推理计算）：
| 字段 | 含义 |
|---|---|
| class_id | plastic/paper/metal/glass/food/other |
| category | 对应中文名称 |
| confidence | 0~1 的 softmax 最大值 |
| suggestion | 投放建议 |
| uncertain | 是否低于 60% 阈值 |
| inference_ms | 模型推理与 softmax 毫秒数 |
| model | 当前权重文件名 |
| probabilities | 六类完整概率 |

异常码：400 无效图像，413 图像过大，415 类型不支持，503 未加载模型，500 推理错误。服务器 SQLite 默认 `wastevision.db`；APP 本地数据库与服务器数据库相互独立。

## 6. 文件结构

```text
app/                  Android 原生 Java 客户端、TinyCNN 推理与内置训练权重
ml/train_offline.py    RealWaste 轻量测试模型训练与权重导出
ml/offline/Parity.java PyTorch/Java 推理结果对照验证
backend/app.py        FastAPI + ONNX Runtime / PyTorch 推理
ml/labels.py          固定六类别、归一化与建议
ml/import_datasets.py TrashNet/TACO/自采标注表生成
ml/prepare.py         图像清洗与分组分层划分
ml/models.py          四种 CNN + 注意力
ml/data.py            PyTorch Dataset 与增强
ml/train.py           迁移学习、加权、Focal、Mixup 与蒸馏
ml/evaluate.py        指标、错分样本、混淆矩阵、延迟
ml/export.py          ONNX、末端物理通道剪枝与 INT8
ml/plot_curves.py      训练曲线
ml/compare.py          实验表汇总
tests/                后端契约和数据划分单元测试
docs/                 详细实验计划、测试记录及排障
dist/                 实际编译的 APK 与校验值
```

更多：[实验方案与论文验收](docs/EXPERIMENTS.md) · [测试报告与排障](docs/TESTING.md)。

## 7. 当前已验证与未验证

- 已验证：v1.1.0 Android 构建、APK 签名及模型内置核验；本地 Java 与 PyTorch 12 个输入的概率对照全部通过；RealWaste 4752 张图像训练与 712 张独立留出测试图像评估真实完成；v1.0 后端测试仍保留。
- 尚未验证：Android 真机相机/图库、飞行模式操作与真实手机推理时延；论文正式 5000 张/92% 等性能目标、树莓派延迟仍待完整正式实验。
- 不包含开题报告原始 Word、个人信息、私有图像或伪造实验结果。内置权重来自公开数据集真实训练，授权与归并规则见离线模型说明。

