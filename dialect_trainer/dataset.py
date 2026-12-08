"""示例数据集：三份词表 + 30 条旧标签录音 + 600 条一秒性能样本。

词表 CSV 提交在 examples/ 下；录音为确定性合成（固定种子），首次使用时
生成到 examples/generated/。
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from . import audio

WORDS = [
    "伢子", "囡囡", "俺", "咱", "侬", "伊", "佢", "乜嘢", "咗", "唔该",
    "係", "噉", "啲", "嘅", "嘞", "啰", "咩", "甭", "孬", "犊子",
    "疙瘩", "旮旯", "胡同", "唠嗑", "忽悠", "得瑟", "磨叽", "膈应", "稀罕",
    "埋汰", "秃噜", "嘎哈", "咋呼", "消停", "利落", "磕碜", "急眼", "岔劈",
    "巴适", "要得",
]

V2_SWAP = (7, 23)      # 乜嘢 ↔ 唠嗑
V3_SWAP = (3, 15)      # 咱 ↔ 啰
V3_DROP = "磨叽"       # v3 移除该词 → 其旧标签录音成为未知词

EXAMPLE30_LABELS = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9,
                    10, 11, 12, 13, 14, 15, 16, 17, 18, 19,
                    20, 23, 26, 26, 26, 28, 30, 33, 37, 39]
BATCH600_PER_CLASS = 15

DATASETS = ("example30", "batch600")


def wordlist_v1() -> list[str]:
    return list(WORDS)


def wordlist_v2() -> list[str]:
    ws = list(WORDS)
    i, j = V2_SWAP
    ws[i], ws[j] = ws[j], ws[i]
    return ws


def wordlist_v3() -> list[str]:
    ws = list(WORDS)
    i, j = V3_SWAP
    ws[i], ws[j] = ws[j], ws[i]
    ws.remove(V3_DROP)
    return ws


def ensure_wordlists(examples_dir: Path) -> None:
    from .wordlist import WordList
    examples_dir = Path(examples_dir)
    examples_dir.mkdir(parents=True, exist_ok=True)
    for name, words in (("wordlist_v1.csv", wordlist_v1()),
                        ("wordlist_v2.csv", wordlist_v2()),
                        ("wordlist_v3.csv", wordlist_v3())):
        path = examples_dir / name
        if not path.exists():
            WordList.from_words(words).save(path)


def ensure_recordings(kind: str, examples_dir: Path) -> Path:
    if kind not in DATASETS:
        raise ValueError(f"未知数据集：{kind}")
    d = Path(examples_dir) / "generated" / kind
    index = d / "index.json"
    if index.exists():
        return d
    d.mkdir(parents=True, exist_ok=True)
    if kind == "example30":
        labels = list(EXAMPLE30_LABELS)
        rng = np.random.default_rng(20261208)
    else:
        rng = np.random.default_rng(20261209)
        labels = list(np.repeat(np.arange(len(WORDS)), BATCH600_PER_CLASS))
        rng.shuffle(labels)
    recs = []
    for n, lab in enumerate(labels):
        name = f"rec_{n:03d}_label{lab:02d}.wav"
        audio.write_wav(d / name, audio.synth_utterance(int(lab), rng))
        recs.append({"name": name, "old_label": int(lab)})
    index.write_text(json.dumps(recs, ensure_ascii=False), encoding="utf-8")
    return d


def load_recordings(kind: str, examples_dir: Path) -> list[dict]:
    d = ensure_recordings(kind, examples_dir)
    recs = json.loads((d / "index.json").read_text(encoding="utf-8"))
    out = []
    for r in recs:
        samples, sr = audio.read_wav(d / r["name"])
        out.append({"name": r["name"], "old_label": r["old_label"],
                    "samples": samples, "sr": sr})
    return out
