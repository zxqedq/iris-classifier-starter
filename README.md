# 鸢尾花分类入门项目（Iris Classifier Starter）

> 本项目是在 GitHub 开源项目 **Iris-flower-classification** 基础上做的完善与基础功能拓展，
> 面向人工智能 / 机器学习初学者，规模小、依赖轻，包含两个最经典的入门分类算法：
> **决策树（Decision Tree）** 与 **手写 K 近邻（KNN）**。

---

## 一、出处来源（版权信息）

| 项目 | 内容 |
| --- | --- |
| 上游仓库 | [Pranav-Rastogi/Iris-flower-classification](https://github.com/Pranav-Rastogi/Iris-flower-classification) |
| 上游作者 | Pranav Rastogi |
| 原始文件 | `iris_decision_tree_classifier.py`、`iris_selfmade_KNN.py` |
| 获取日期 | 2026-12-03 |
| 数据集 | Fisher's Iris Data，通过 `sklearn.datasets.load_iris` 加载，源自 [UCI 机器学习仓库](https://archive.ics.uci.edu/ml/datasets/Iris) |
| 原始许可 | **上游仓库未附带 LICENSE 文件**。本衍生项目仅用于个人学习与教学，原始代码版权归原作者所有；如需公开发布或商用，请先取得原作者授权。 |

> 原始源码已原样留存于 `original_source/` 目录，便于改动前后对照。

## 二、原始项目做了什么

原始仓库包含两个独立的 Python 脚本：

1. **决策树脚本**：加载 Iris 数据集，按固定样本编号划分训练集，训练决策树；
   运行后由用户输入花萼/花瓣的长宽，程序输出预测的鸢尾花品种。
2. **手写 KNN 脚本**：不调用 sklearn 的 KNN 模型，自己用距离比较实现分类；
   按 8:2 划分训练/测试集，最后打印测试集准确率。

原始实现存在的小问题（本次已修复，详见 `CHANGELOG.md`）：

- KNN 使用了已被移除的 `sklearn.cross_validation`，新版 scikit-learn 无法运行；
- KNN 的 `closest()` 实际只取最近的 1 个样本（K=1），并非真正的 K 近邻；
- 决策树预测时传入普通列表，部分版本 sklearn 要求二维数组；
- 缺少测试集准确率评估、输入合法性校验与结果可读性优化。

## 三、本次完善与拓展内容

| 文件 | 对应原始文件 | 主要改动 |
| --- | --- | --- |
| `decision_tree_classifier.py` | `iris_decision_tree_classifier.py` | 修复预测数组维度；新增测试集准确率评估；输入合法性校验；类别名/特征名常量化；解码函数返回品种名 |
| `knn_classifier.py` | `iris_selfmade_KNN.py` | 修复废弃模块；实现真正的 K 近邻多数投票；支持 `--k`、`--test_size`、`--seed` 参数；新增混淆矩阵；距离计算改用纯 numpy |

**未改动的核心思路**：决策树仍使用 sklearn 实现；KNN 仍为手写实现，不调用 sklearn 的 KNN 模型。

## 四、环境安装

```bash
python -m venv venv
# Windows PowerShell
venv\Scripts\activate
# macOS / Linux
# source venv/bin/activate

pip install -r requirements.txt
```

依赖：`numpy`、`scikit-learn`。

## 五、运行方式

### 1. 决策树分类器（交互式输入）

```bash
python decision_tree_classifier.py
```

程序先在测试集上打印准确率，再依次提示输入 4 项特征（花萼长/宽、花瓣长/宽，单位 cm），
最后输出预测品种（`setosa` / `versicolor` / `virginica`）。

### 2. 手写 KNN 分类器（自动评估）

```bash
python knn_classifier.py
# 可选参数
python knn_classifier.py --k 5 --test_size 0.25 --seed 42
```

程序打印训练/测试集样本数、K 值、准确率与混淆矩阵。

## 六、目录结构

```
iris-classifier-starter/
├── decision_tree_classifier.py   # 决策树分类器（完善 + 拓展）
├── knn_classifier.py             # 手写 KNN 分类器（完善 + 拓展）
├── original_source/              # 上游原始源码留存（改动前对照）
│   ├── iris_decision_tree_classifier.py
│   └── iris_selfmade_KNN.py
├── requirements.txt              # 依赖清单
├── CHANGELOG.md                  # 逐文件改动对照说明
└── README.md                     # 本说明文件
```

## 七、新手学习建议

1. 先运行两个脚本，观察准确率与混淆矩阵；
2. 对照 `original_source/` 与拓展后文件，理解每处改动的原因；
3. 尝试修改 KNN 的 `--k`（1、3、5、7），观察准确率变化；
4. 进阶方向（留作后续练习）：对比 KNN / 决策树 / 逻辑回归等多种模型、绘制特征散点图、交叉验证。
