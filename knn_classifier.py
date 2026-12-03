"""
    手写 K 近邻 (KNN) 鸢尾花分类器（完善 + 拓展版）

    ───────────────────────── 出处来源 ─────────────────────────
    上游仓库 : Pranav-Rastogi/Iris-flower-classification
    地址     : https://github.com/Pranav-Rastogi/Iris-flower-classification
    原始文件 : iris_selfmade_KNN.py
    原始作者 : Pranav Rastogi
    获取日期 : 2026-12-03
    许可说明 : 上游仓库未附带 LICENSE 文件; 本文件仅用于个人学习与教学,
              版权归原作者所有, 如需公开发布请先取得原作者授权。
    数据集   : Fisher's Iris Data (sklearn.datasets.load_iris, 源自 UCI)

    ───────────────────────── 相对原始文件的改动 ─────────────────────────
    [保留]  不调用 sklearn 的 KNN 模型, 自己用距离比较实现分类算法。
    [修复]  原始使用已废弃的 sklearn.cross_validation.train_test_split,
              现改为 sklearn.model_selection.train_test_split。
    [修复]  原始 closest() 只取距离最近的 1 个样本 (实质 K=1); 现实现为
              真正的 K 近邻: 取距离最近的 K 个样本, 按多数投票决定类别。
    [新增]  支持通过命令行参数指定 K 值与测试集比例, 并给出默认值。
    [新增]  打印测试集准确率, 并附混淆矩阵, 方便新手观察分类情况。
    [新增]  距离计算改用纯 numpy 实现, 去掉对 scipy 的依赖。
"""

import argparse
import numpy as np
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, confusion_matrix

SPECIES = ["setosa", "versicolor", "virginica"]


class KNN:
    """手写 K 近邻分类器: 计算欧氏距离, 取最近 K 个样本多数投票。"""

    def __init__(self, k=3):
        self.k = k

    def fit(self, x_train, y_train):
        """记录训练数据 (KNN 属于惰性学习, 训练阶段只保存数据)。"""
        self.x_train = np.asarray(x_train)
        self.y_train = np.asarray(y_train)

    def predict(self, x_test):
        """对测试集逐样本预测类别编号。"""
        return [self._predict_one(row) for row in np.asarray(x_test)]

    def _predict_one(self, row):
        # 计算当前样本与所有训练样本的欧氏距离
        distances = np.sqrt(np.sum((self.x_train - row) ** 2, axis=1))
        # 取距离最小的 K 个样本的下标
        nearest_idx = np.argsort(distances)[: self.k]
        # 多数投票: 统计最近 K 个样本的类别, 取出现次数最多者
        nearest_labels = self.y_train[nearest_idx]
        labels, counts = np.unique(nearest_labels, return_counts=True)
        return labels[np.argmax(counts)]


def parse_args():
    parser = argparse.ArgumentParser(description="手写 KNN 鸢尾花分类器")
    parser.add_argument("--k", type=int, default=3, help="近邻数量, 默认 3")
    parser.add_argument("--test_size", type=float, default=0.2, help="测试集比例, 默认 0.2")
    parser.add_argument("--seed", type=int, default=42, help="随机种子, 默认 42")
    return parser.parse_args()


def main():
    args = parse_args()

    iris = load_iris()
    x, y = iris.data, iris.target

    x_train, x_test, y_train, y_test = train_test_split(
        x, y, test_size=args.test_size, random_state=args.seed
    )

    clf = KNN(k=args.k)
    clf.fit(x_train, y_train)
    prediction = clf.predict(x_test)

    accuracy = accuracy_score(y_test, prediction)
    print(f"训练集样本数: {len(y_train)} | 测试集样本数: {len(y_test)} | K = {args.k}")
    print(f"KNN 分类准确率: {accuracy * 100:.2f}%")

    # [新增] 混淆矩阵: 行是真实类别, 列是预测类别
    matrix = confusion_matrix(y_test, prediction)
    print("\n混淆矩阵 (行=真实, 列=预测):")
    print("            " + "  ".join(f"{s:>10}" for s in SPECIES))
    for i, species in enumerate(SPECIES):
        print(f"{species:>12}  " + "  ".join(f"{matrix[i][j]:>10}" for j in range(len(SPECIES))))


if __name__ == "__main__":
    main()
