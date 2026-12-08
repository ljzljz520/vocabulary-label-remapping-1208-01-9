"""训练席：单机基准与双进程（两席轮换字表）更新，二者数学上等价。

双进程方案：根进程把标准化后的样本切成 n_seats 个字表分片，
每个训练席一个独立进程，逐轮（epoch）轮换分片；每轮各席计算所分到
字表上的梯度，根进程按分片序号定序求和后更新权重。与单机全批量
梯度下降仅差浮点求和顺序（~1e-13），远小于 0.0002 容差。
"""
from __future__ import annotations

import multiprocessing as mp
import os
import time

import numpy as np

from .features import extract_batch
from .model import fit, softmax_rows
from .wordlist import WordList

DEFAULT_EPOCHS = 300
DEFAULT_LR = 1.0
DEFAULT_L2 = 1e-4
SEAT_CORES = ((0, 1), (2, 3))  # 四核：两个训练席各占两核


def prepare(recordings: list[dict], old: WordList, new: WordList,
            sr: int) -> tuple[np.ndarray, np.ndarray, list[dict], list[dict]]:
    """旧标签录音 + 新标签集 → 训练矩阵。返回 (X, y, 已知词项, 未知词项)。"""
    mapping = old.mapping_to(new)
    known, unknown = [], []
    for rec in recordings:
        label = rec["old_label"]
        word = old.word_at(label) if 0 <= label < len(old) else None
        new_label = mapping.get(label) if word is not None else None
        item = {"name": rec["name"], "old_label": label, "word": word}
        if word is None or new_label is None:
            unknown.append(item)
        else:
            known.append({**item, "new_label": new_label,
                          "samples": rec["samples"]})
    if known:
        X = extract_batch([k["samples"] for k in known], sr)
        y = np.array([k["new_label"] for k in known], dtype=np.int64)
    else:
        X = np.zeros((0, 80))
        y = np.zeros(0, dtype=np.int64)
    for k in known:
        k.pop("samples", None)
    return X, y, known, unknown


def _seat_main(Xs, y, n_shards, cores, q_in, q_out):
    if cores:
        try:
            os.sched_setaffinity(0, set(cores))
        except OSError:
            pass
    idx = np.array_split(np.arange(len(y)), n_shards)
    rows = {s: np.arange(len(ii)) for s, ii in enumerate(idx)}
    while True:
        msg = q_in.get()
        if msg == "stop":
            return
        shard, W, b = msg
        ii = idx[shard]
        Xs_s, y_s = Xs[ii], y[ii]
        r = rows[shard]
        P = softmax_rows(Xs_s @ W + b)
        ce = float(-np.log(P[r, y_s] + 1e-300).sum())
        E = P
        E[r, y_s] -= 1.0
        q_out.put((shard, Xs_s.T @ E, E.sum(axis=0), ce))


class _Seat:
    """一个训练席进程：持有全部字表，按根进程指派的分片计算梯度。"""

    def __init__(self, Xs, y, n_shards, cores):
        ctx = mp.get_context("fork")
        self._in = ctx.Queue()
        self._out = ctx.Queue()
        self._p = ctx.Process(target=_seat_main,
                              args=(Xs, y, n_shards, cores, self._in, self._out))
        self._p.start()

    def assign(self, shard, W, b):
        self._in.put((shard, W, b))

    def collect(self):
        return self._out.get()

    def stop(self):
        self._in.put("stop")
        self._p.join()


def single_machine_update(X, y, n_classes, epochs=DEFAULT_EPOCHS,
                          lr=DEFAULT_LR, l2=DEFAULT_L2):
    """单机同义标签基准：全批量梯度下降。"""
    t0 = time.perf_counter()
    model, losses = fit(X, y, n_classes, epochs=epochs, lr=lr, l2=l2)
    return model, losses, time.perf_counter() - t0


def dual_process_update(X, y, n_classes, epochs=DEFAULT_EPOCHS,
                        lr=DEFAULT_LR, l2=DEFAULT_L2, n_seats=2):
    """双进程更新：两个训练席轮换字表，梯度定序聚合。"""
    t0 = time.perf_counter()
    X = np.asarray(X, dtype=np.float64)
    y = np.asarray(y, dtype=np.int64)
    mean = X.mean(axis=0)
    std = X.std(axis=0)
    std[std < 1e-12] = 1.0
    Xs = (X - mean) / std
    n = len(y)
    seats = [_Seat(Xs, y, n_seats, SEAT_CORES[i % len(SEAT_CORES)])
             for i in range(n_seats)]

    def grad_fn(W, b, l2_, epoch):
        for s, seat in enumerate(seats):
            seat.assign((s + epoch) % n_seats, W, b)  # 轮换字表
        parts = {}
        for seat in seats:
            shard, dW, db, ce = seat.collect()
            parts[shard] = (dW, db, ce)
        dW = sum(parts[k][0] for k in sorted(parts)) / n + l2_ * W
        db = sum(parts[k][1] for k in sorted(parts)) / n
        ce = sum(parts[k][2] for k in sorted(parts)) / n
        return dW, db, ce

    try:
        model, losses = fit(X, y, n_classes, epochs=epochs, lr=lr, l2=l2,
                            grad_fn=grad_fn)
    finally:
        for seat in seats:
            seat.stop()
    return model, losses, time.perf_counter() - t0


def score(model, X, y) -> dict:
    """评分：准确率 + 平均交叉熵。"""
    if len(y) == 0:
        return {"accuracy": 0.0, "n": 0}
    P = model.predict_proba(X)
    pred = P.argmax(axis=1)
    ce = float(-np.log(P[np.arange(len(y)), y] + 1e-300).mean())
    return {"accuracy": float((pred == y).mean()), "n": int(len(y)),
            "cross_entropy": ce}
