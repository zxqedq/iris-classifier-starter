"""
    鸢尾花决策树分类器（完善 + 拓展版）

    ───────────────────────── 出处来源 ─────────────────────────
    上游仓库 : Pranav-Rastogi/Iris-flower-classification
    地址     : https://github.com/Pranav-Rastogi/Iris-flower-classification
    原始文件 : iris_decision_tree_classifier.py
    原始作者 : Pranav Rastogi
    获取日期 : 2026-12-03
    许可说明 : 上游仓库未附带 LICENSE 文件; 本文件仅用于个人学习与教学,
              版权归原作者所有, 如需公开发布请先取得原作者授权。
    数据集   : Fisher's Iris Data (sklearn.datasets.load_iris, 源自 UCI)

    ───────────────────────── 相对原始文件的改动 ─────────────────────────
    [保留]  使用 sklearn 决策树, 按固定样本编号划分训练集, 用户输入 4 项特征后预测品种。
    [修复]  原始 predict(data) 传入普通列表, 部分版本 sklearn 要求二维数组, 现改为 [data]。
    [新增]  在预留测试集上计算并打印分类准确率, 便于判断模型效果。
    [新增]  解码函数返回品种名而非直接 print, 同时支持单样本预测结果展示。
    [新增]  对用户输入做合法性校验 (必须为数值、非负), 避免程序崩溃。
    [新增]  类别名与特征名以常量形式集中管理, 可读性更好。
"""

import numpy as np
from sklearn.datasets import load_iris
from sklearn import tree

# 鸢尾花三个品种, 下标与 iris.target 编号一一对应
SPECIES = ["setosa", "versicolor", "virginica"]

# 四个特征名称 (单位: 厘米)
FEATURE_NAMES = ["sepal length", "sepal width", "petal length", "petal width"]


def decode(label):
    """把类别编号解码为品种名 (原始 decode 只打印, 这里改为返回字符串)。"""
    return SPECIES[int(label)]


def build_dataset():
    """
    加载 Iris 数据, 按原始文件的固定编号划分训练集 / 测试集。

    原始划分方式: 每个品种取前 20 个样本作为测试集, 其余作为训练集。
    返回: train_data, train_target, test_data, test_target
    """
    iris = load_iris()

    test_ids = []
    for i in range(0, 20):
        test_ids.append(i)
    for i in range(50, 70):
        test_ids.append(i)
    for i in range(100, 120):
        test_ids.append(i)

    train_data = np.delete(iris.data, test_ids, axis=0)
    train_target = np.delete(iris.target, test_ids)
    test_data = iris.data[test_ids]
    test_target = iris.target[test_ids]

    return train_data, train_target, test_data, test_target


def train_decision_tree(train_data, train_target):
    """训练决策树分类器。"""
    clf = tree.DecisionTreeClassifier(random_state=42)
    clf.fit(train_data, train_target)
    return clf


def evaluate(clf, test_data, test_target):
    """[新增] 在测试集上计算准确率并打印。"""
    accuracy = clf.score(test_data, test_target)
    print(f"测试集样本数: {len(test_target)}")
    print(f"决策树分类准确率: {accuracy * 100:.2f}%")
    return accuracy


def read_user_input():
    """[新增] 读取并校验用户输入的四项特征。"""
    data = []
    for name in FEATURE_NAMES:
        while True:
            raw = input(f"Enter {name} (cm): ").strip()
            try:
                value = float(raw)
                if value < 0:
                    raise ValueError("特征值不能为负数")
                data.append(value)
                break
            except ValueError as exc:
                print(f"  输入无效 ({exc}), 请重新输入数值。")
    return data


def main():
    train_data, train_target, test_data, test_target = build_dataset()
    clf = train_decision_tree(train_data, train_target)
    evaluate(clf, test_data, test_target)

    print("\n请输入待预测鸢尾花的四项特征:")
    data = read_user_input()

    # [修复] 包装成二维数组, 符合 sklearn 预测接口要求
    predicted = clf.predict(np.array([data]))
    print(f"\n预测结果: {decode(predicted[0])}")


if __name__ == "__main__":
    main()
