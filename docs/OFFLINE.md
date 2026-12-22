# WasteVision 1.1.0 完全本地化测试模型

## 1. 使用方式

下载 v1.1.0 APK 后直接安装，打开「本地模型」确认权重已加载。关闭 Wi-Fi、移动数据或开启飞行模式也可执行图片识别。选择相册图片或开启实时摄像头即可获得类别、置信度、投放建议及本机推理时间。没有服务器地址、登录、网络接口和联网权限；图像不上传、不保存原图，SQLite 历史记录存储在本机。

## 2. 训练来源和许可

使用 UCI RealWaste 官方数据集 **4,752** 张图像，源标签 9 类按如下规则归并至六类。数据集由 Single, S., Iranmanesh, S., & Raad, R. (2023) 提供，DOI [10.24432/C5SS4G](https://doi.org/10.24432/C5SS4G)，[UCI 数据页](https://archive.ics.uci.edu/dataset/908/realwaste)，许可 [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)。

| 源标签 | 客户端标签 |
|---|---|
| Plastic | 塑料 |
| Paper、Cardboard | 纸张 |
| Metal | 金属 |
| Glass | 玻璃 |
| Food Organics | 厨余 |
| Miscellaneous Trash、Textile Trash、Vegetation | 其他垃圾 |

Vegetation 归为其他类仅为测试模型的标注口径，不是现实投放规范；请依当地规定。训练数据没有打包进 APK。64×64 RGB 像素去重后本次仍为 4752 张。固定种子 42，分层划分 3328/712/712（对应约 70/15/15）；图像级划分，不保证拍摄场次隔离，因此不替代正式论文分组实验。

## 3. 结构和推理

```text
64×64×3 RGB
    ↓ RGB / 255 × 2 - 1
Conv 3×3 stride2, 16 channels + BN + ReLU
Conv 3×3 stride2, 24 channels + BN + ReLU
Conv 3×3 stride2, 40 channels + BN + ReLU
Conv 3×3 stride2, 64 channels + BN + ReLU
Flatten 1024 → Dense 96 + ReLU → Dense 6
Softmax → six probabilities
```

PyTorch 训练时按类别平衡损失，使用 AdamW 与余弦退火、随机翻转及亮度扰动。卷积和 BN 在导出时折叠为等效浮点权重，所有参数按固定大端序 float32 写入 `offline_model.wvcnn`（含格式头），随 APK 内置。Android 使用纯 Java CPU 前向计算，不使用网络或依赖下载模型，也无需 GPU 或 TensorFlow Lite。帮助用户验证端侧与训练框架一致性。

| 指标 | 实测 |
|---|---:|
| 数据总量 | 4752 |
| 训练/验证/测试 | 3328/712/712 |
| 训练轮次 | 16 |
| 测试准确率 | 75.8427% |
| 宏平均 F1 | 0.7655745 |
| 模型参数数（含 BN 训练参数） | 134,982 |
| 权重大小 | 538,784 bytes |
| Java/PyTorch 概率对照 | 12/12 类别一致 |
| 最大概率绝对误差 | 0.00000077 |

[实际指标 JSON](offline_metrics.json)、[一致性测试](offline_parity.txt)、[GitHub Actions 训练记录](https://github.com/fanyiwei233/WasteVision/actions/runs/51026831321) 均可查看实测证据。测试图片不属于训练/验证集合，但本次未按拍摄场次分组。精度不能假定适用于不同现场环境，本机 UI 的 60% 阈值需正式实验校准。

## 4. 复现训练、导出和编译

训练环境需要网络获取公共数据及 PyTorch 安装包，训练完成后 APK 推理完全离线。

```bash
python -m pip install numpy Pillow
python -m pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cpu
curl -fL https://archive.ics.uci.edu/static/public/908/realwaste.zip -o realwaste.zip
python -m ml.train_offline --data realwaste.zip --out offline-output --epochs 16 --threads 4
javac -d offline-output/java app/src/main/java/com/wastevision/app/TinyCnn.java ml/offline/Parity.java
java -cp offline-output/java Parity offline-output/offline_model.wvcnn offline-output/parity.bin
cp offline-output/offline_model.wvcnn app/src/main/assets/
./gradlew :app:assembleDebug
```

Windows 使用 PowerShell 的 Copy-Item 与 gradlew.bat。仓库已包含权重，因此仅编译 APK 不需再次训练。若替换为另一网络结构，应同步更改 Java 前向计算与权重格式，不能直接把任意 `.pt` 或 ONNX 文件改名复制进去。

## 5. 当前限制

这是 64×64 轻量 CNN 测试模型，准确率未达到 Word 预期的 92%，样本数也未达到 5000。原有四模型对比、PyTorch、ONNX、压缩实验代码用于后续正式研究。当前已验证模型训练、评估、Java 数值一致性、编译、签名及 Manifest 权限；仍需真机实测摄像头、图库、飞行模式和实际时延，再进行机型兼容性测试。
