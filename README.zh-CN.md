[English](README.md) | **简体中文**

# 换一位评分者，分割模型的名次为什么会变

论文的代码和结果：Zexin Lin. Size and Position, More Than Shape: Why Segmentation Models of Compact Targets Trade Places
When the Rater Changes. 2026。

分割模型按 Dice 排名，参照是某位评分者画的轮廓。换一位评分者，同一批预测的名次就可能变。我们把一位评分者的轮廓分两步变成另一位的，先换大小和位置，再换形状，每一步都给同一批预测重新打分。

- **大小和位置最要紧**：在视盘和视杯上，两个模型的 806 次名次对调里，97% 在第一步之后就已经出现。如果第一步留下不换的不是形状，而是随机抽的同样多的像素，这个比例是 81%。
- **一条简单的规律**：大小不合损失的 Dice 随差距的平方增长，没有拟合任何参数。在我们的数据上，两边面积之比在 1.5 倍以内成立。
- **怎么用**：榜单可以加报两个数，即大小和位置对齐以后的 Dice，和每个模型的相对大小。换一位画视杯的评分者时，用他标的五张图缩放模型的输出，平均提高 0.6 到 4.7 个百分点，主要来自画得特别大或特别小的评分者。
- **局限**：胰腺肿瘤的大小之比因病人而异，缩放没有好处。脑白质病灶又多又小，在三台扫描仪中的两台上，体积说明不了多少变化。

![两个模型的分差变化中，来自大小和位置的部分与来自形状的部分](figure.png)

*换评分者时两个模型的分差怎么变。落在对角线上，说明这一步带来了全部变化。绿色是大小和位置，橙色是形状，灰色是把换形状改成随机改同样多的像素。*

## 不用数据先试一下

```bash
pip install -r requirements.txt
python -m pytest
```

需要 Python 3.10 以上。英文版 README 里有一段可以直接运行的示例。

## 用在自己的模型上

```bash
python rater_size.py report --models models --reference rater
python rater_size.py resize --masks models/unet --factor 1.2 --out unet_resized
```

`models/` 里每个模型一个文件夹，`rater/` 放评分者画的掩膜，文件名要对应。大约五张图就能找到缩放倍数。报告里有每个模型的
Dice、大小和位置对齐以后的 Dice、相对大小、空掩膜的比例、缩放倍数，和预计能提高多少。只凭五张图时，预计的提高不太准，常常偏高。不到 1 个百分点就不值得缩放。

## 仓库里有什么

| 路径 | 内容 |
|---|---|
| `rater_size.py` | 上面的小程序，单独一个文件就能用 |
| `redraw/` | 二维和三维掩膜的重画，以及那条规律 |
| `train/` | 数据准备和训练 |
| `analysis/` | 论文的打分、统计、表和图 |
| `results.json` | 表、图和正文用到的全部结果 |
| `data/README.md` | 每个数据集去哪里下载 |

## 复现论文

| 做到哪一步 | 需要什么 | 耗时 |
|---|---|---|
| 全部表格和图 3 到 6 | `results.json` | 几秒 |
| 全部统计 | [v1.0 发布页](https://github.com/oscar030406/rater-size-position/releases/tag/v1.0)的 20 个压缩包，3.4 GB | 约 1 小时，8 GB 内存 |
| 从头训练 | 按 [data/README.md](data/README.md) 下载数据，一块显卡 | 每个数据集 5 到 15 小时 |

命令见英文版 README 的「Reproduce the paper」一节。

## 引用和许可

请引用论文（[CITATION.cff](CITATION.cff)）。代码用 [MIT 许可](LICENSE)，数据集按各自发布方的条款使用。预印本、代码和结果都在
<https://doi.org/10.5281/zenodo.25604484>。
