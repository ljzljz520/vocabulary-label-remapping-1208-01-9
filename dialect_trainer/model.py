"""softmax 分类器：float64 全批量梯度下降，零初始化，完全确定。"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


def softmax_rows(z: np.ndarray) -> np.ndarray:
    z = z - z.max(axis=1, keepdims=True)
    p = np.exp(z)
    return p / p.sum(axis=1, keepdims=True)


@dataclass
class SoftmaxModel:
    W: np.ndarray
    b: np.ndarray
    mean: np.ndarray
    std: np.ndarray
    n_classes: int

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        Xs = (X - self.mean) / self.std
        return softmax_rows(Xs @ self.W + self.b)

    def predict(self, X: np.ndarray) -> np.ndarray:
        return self.predict_proba(X).argmax(axis=1)


def fit(X: np.ndarray, y: np.ndarray, n_classes: int,
        epochs: int = 300, lr: float = 1.0, l2: float = 1e-4,
        grad_fn=None) -> tuple[SoftmaxModel, list[float]]:
    """全批量梯度下降。grad_fn(W, b, l2, epoch) -> (dW, db, 平均交叉熵)，
    缺省为单机实现；双进程训练注入聚合各训练席梯度的 grad_fn。"""
    X = np.asarray(X, dtype=np.float64)
    y = np.asarray(y, dtype=np.int64)
    mean = X.mean(axis=0)
    std = X.std(axis=0)
    std[std < 1e-12] = 1.0
    Xs = (X - mean) / std
    n, n_feat = Xs.shape
    W = np.zeros((n_feat, n_classes))
    b = np.zeros(n_classes)

    if grad_fn is None:
        arange = np.arange(n)

        def grad_fn(W_, b_, l2_, _epoch):
            P = softmax_rows(Xs @ W_ + b_)
            ce = float(-np.log(P[arange, y] + 1e-300).mean())
            E = P
            E[arange, y] -= 1.0
            return Xs.T @ E / n + l2_ * W_, E.mean(axis=0), ce

    losses = []
    for epoch in range(epochs):
        dW, db, ce = grad_fn(W, b, l2, epoch)
        W -= lr * dW
        b -= lr * db
        losses.append(ce + 0.5 * l2 * float((W * W).sum()))
    return SoftmaxModel(W, b, mean, std, n_classes), losses
