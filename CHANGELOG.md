# 改动对照说明（Changelog）

本文件逐文件说明：**原始开源项目的行为** → **本拓展版的改动** → **改动目的**。

- 上游仓库：<https://github.com/Pranav-Rastogi/Iris-flower-classification>
- 上游作者：Pranav Rastogi
- 获取日期：2026-12-03
- 标注约定：`[保留]` 与原始一致；`[新增]` 本版本新增；`[修改]` 在原始基础上调整；`[修复]` 修正原始问题。

---

## 1. `decision_tree_classifier.py`（原始：`iris_decision_tree_classifier.py`）

| 项 | 原始实现 | 本版本 |
| --- | --- | --- |
| 数据集划分 | 按固定编号取每品种前 20 个为测试集 | `[保留]` 划分方式不变，封装为 `build_dataset()` |
| 模型 | `tree.DecisionTreeClassifier()` | `[保留]` 仍用决策树；补充 `random_state=42` 保证可复现 |
| 预测输入 | `clf.predict(data)`，data 为普通列表 | `[修复]` 包装为二维数组 `np.array([data])`，符合 sklearn 接口 |
| 准确率评估 | 无 | `[新增]` 在测试集上调用 `score()` 打印准确率与样本数 |
| 类别解码 | `decode()` 内部直接 `print` 品种名 | `[修改]` 改为返回品种名字符串，便于复用；类别名集中到 `SPECIES` 常量 |
| 输入校验 | 直接 `float(input(...))`，非法输入会崩溃 | `[新增]` 循环校验数值类型与非负，非法输入提示重输 |
| 代码结构 | 脚本顺序执行 | `[修改]` 拆分为 `build_dataset / train / evaluate / read_user_input / main` 函数 |

## 2. `knn_classifier.py`（原始：`iris_selfmade_KNN.py`）

| 项 | 原始实现 | 本版本 |
| --- | --- | --- |
| 算法思路 | 手写距离比较，不调用 sklearn KNN 模型 | `[保留]` 仍为手写 KNN |
| 数据划分 | `from sklearn.cross_validation import train_test_split`（已废弃/移除） | `[修复]` 改为 `sklearn.model_selection.train_test_split` |
| 近邻数量 | `closest()` 只取距离最近的 1 个样本（实质 K=1） | `[修复]` 实现真正的 K 近邻：取最近 K 个样本，多数投票决定类别 |
| 距离计算 | `scipy.spatial.distance.euclidean` | `[修改]` 改用纯 numpy 计算欧氏距离，去掉 scipy 依赖 |
| K 值 / 测试比例 | 写死，K 固定为 1、测试集 0.2 | `[新增]` 命令行参数 `--k`（默认 3）、`--test_size`（默认 0.2）、`--seed`（默认 42） |
| 评估输出 | 仅打印准确率 | `[新增]` 打印训练/测试样本数、K 值、准确率与混淆矩阵 |
| 代码结构 | 脚本顺序执行 | `[修改]` 封装为 `KNN` 类 + `parse_args / main` 函数 |

## 3. 新增工程文件

| 文件 | 说明 |
| --- | --- |
| `requirements.txt` | 依赖清单：numpy、scikit-learn |
| `.gitignore` | 忽略缓存与虚拟环境目录 |
| `original_source/` | 上游两个原始脚本原样留存，供改动前后对照 |

## 4. 未纳入本次拓展的方向（留作后续练习）

- 对比 KNN、决策树、逻辑回归等多种模型并做交叉验证；
- 特征可视化（散点图、直方图）；
- 保存训练好的模型文件（`.pkl`）并单独加载预测；
- 简单的图形界面或 Web 接口。
