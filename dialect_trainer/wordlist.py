"""有序词表：行号即标签，支持跨版本同义标签映射。"""
from __future__ import annotations

import csv
from dataclasses import dataclass


@dataclass(frozen=True)
class WordList:
    words: tuple[str, ...]

    @classmethod
    def from_words(cls, words) -> "WordList":
        words = tuple(str(w).strip() for w in words)
        if any(not w for w in words):
            raise ValueError("词表包含空词")
        if len(set(words)) != len(words):
            raise ValueError("词表存在重复词")
        return cls(words)

    @classmethod
    def load(cls, path) -> "WordList":
        with open(path, newline="", encoding="utf-8") as f:
            rows = [r for r in csv.reader(f) if r and any(c.strip() for c in r)]
        if rows and rows[0][0].strip().lower() in ("label", "标签"):
            rows = rows[1:]
        words = [r[1] if len(r) > 1 else r[0] for r in rows]
        return cls.from_words(words)

    def save(self, path) -> None:
        with open(path, "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["label", "word"])
            for i, word in enumerate(self.words):
                w.writerow([i, word])

    def __len__(self) -> int:
        return len(self.words)

    def word_at(self, label: int) -> str:
        return self.words[label]

    def label_of(self, word: str):
        try:
            return self.words.index(word)
        except ValueError:
            return None

    def swap_rows(self, i: int, j: int) -> "WordList":
        n = len(self.words)
        if not (0 <= i < n and 0 <= j < n):
            raise IndexError(f"行号越界：{i}, {j}（共 {n} 行）")
        ws = list(self.words)
        ws[i], ws[j] = ws[j], ws[i]
        return WordList.from_words(ws)

    def mapping_to(self, new: "WordList") -> dict[int, int | None]:
        """旧标签 → 新标签；新词表中缺失的词（未知词）映射为 None。"""
        pos = {w: i for i, w in enumerate(new.words)}
        return {i: pos.get(w) for i, w in enumerate(self.words)}
