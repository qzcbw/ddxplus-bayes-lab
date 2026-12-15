# DDXPlus 贝叶斯疾病诊断实验

双击 `index.html` 即可离线运行。网页会加载随项目提供的 `model.js`，可分步录入证据，比较先验与后验，展开查看条件概率和训练计数。可将任一证据设为“是”“否”或“未观测”，也可通过证据编号补充其他二元变量。

项目按课程教程的星形贝叶斯网络从零实现。疾病是唯一的父节点，208 个二元证据在给定疾病的条件下独立。每张条件概率表由训练计数加一平滑得到。给定部分证据时，未观测的叶节点对两个值求和，其因子为 1。实现对保留项的概率取对数相加，再平移和归一化。

## 实验资源

- [实验报告（Word）](docs/experiment-report.docx)
- [只输入首条证据的运行截图](screenshots/01-initial-evidence.jpg)
- [加入复视证据后的运行截图](screenshots/02-two-evidences.jpg)
- [训练和评估脚本](train.py)与[离线模型参数](model.js)

## 从原始压缩包重建

从 [DDXPlus 官方下载页](https://mila-iqia.github.io/ddxplus/#access)下载英文版的 `release_evidences.json`、`release_conditions.json`、`release_train_patients.zip` 和 `release_test_patients.zip`。将两个病例压缩包中的 CSV 分别改名为 `train.csv` 和 `test.csv`，与两份 JSON 一起压缩成 `ddxplus-raw.zip`。运行训练脚本时将该压缩包作为第一个参数。

训练脚本使用 Python 3.9+ 标准库，逐行读取压缩包的 `train.csv` 和 `test.csv`。随附模型的训练集为 1,025,602 条，测试集为 134,529 条，包含全部 49 个疾病标签。仅取证据字典中标为 `B` 的 208 个原始字段。训练时按字段是否出现在 `EVIDENCES` 中计数，查询时将缺省字段边缘化。类别、多选、年龄和性别不参与建模。

病例为 `test.csv` 数据部分按 1 起算的第 324 条，选取规则为测试文件中首个年龄在 18 至 64 岁的重症肌无力记录。首条证据为 E_66（呼吸困难），第二步加入 E_52（复视），最后加入这条记录中其余三项二元阳性。病例标签与评估指标均在训练完成后处理。

| 测试输入 | Top-1 | Top-3 |
| --- | ---: | ---: |
| 仅首条二元证据 | 33.98% | 57.85% |
| 全部已记录的二元阳性证据 | 95.42% | 99.65% |

## 来源

- [人工智能导论知识表达实验教程](https://relumeow.top/AIIntroduceCourse/ch4-kr/tutorial.html)提供条件概率表和变量消元的教学框架。
- 训练计数、英文证据字典及一条合成演示记录来自 Tchango 等人的 [DDXPlus 数据集](https://mila-iqia.github.io/ddxplus/)，以 [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) 发布。此项目对原始数据进行了二元特征筛选、聚合计数和中文标注。

项目用于课程实验，输出为合成数据模型的概率。
