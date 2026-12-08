"""一致性：双进程（两席轮换字表）与单机同义标签基准逐项差 < 0.0002。"""
import unittest
from pathlib import Path

import numpy as np

from dialect_trainer import dataset, trainer
from dialect_trainer.wordlist import WordList

EXAMPLES = Path(__file__).resolve().parent.parent / "examples"
TOL = 2e-4


class TestParity(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.recs = dataset.load_recordings("example30", EXAMPLES)
        cls.sr = cls.recs[0]["sr"]

    def _run(self, new_words):
        old = WordList.from_words(dataset.wordlist_v1())
        new = WordList.from_words(new_words)
        X, y, known, unknown = trainer.prepare(self.recs, old, new, self.sr)
        m1, losses1, _ = trainer.single_machine_update(X, y, len(new))
        m2, losses2, _ = trainer.dual_process_update(X, y, len(new))
        return X, y, known, unknown, m1, m2, losses1, losses2

    def test_parity_after_row_swap(self):
        # 将 v1 第 7、23 两行互换得到新标签集，用 30 条旧标签录音更新一次
        X, y, known, unknown, m1, m2, losses1, losses2 = self._run(
            dataset.wordlist_v2())
        self.assertEqual(len(known), 30)
        self.assertEqual(len(unknown), 0)

        P1 = m1.predict_proba(X)
        P2 = m2.predict_proba(X)
        diffs = np.abs(P1 - P2).max(axis=1)
        self.assertLess(float(diffs.max()), TOL,
                        f"逐项差超限：{diffs.max():.3e}")
        self.assertTrue((P1.argmax(axis=1) == P2.argmax(axis=1)).all())

        # 有效更新：损失下降、准确率提升
        self.assertLess(losses1[-1], losses1[0])
        self.assertLess(losses2[-1], losses2[0])
        acc = trainer.score(m2, X, y)["accuracy"]
        self.assertGreaterEqual(acc, 0.9)

    def test_unknown_words_go_to_undecided(self):
        # v3 缺少“磨叽”（旧标签 26），对应 3 条录音应进入未定栏
        _, _, known, unknown, m1, m2, _, _ = self._run(dataset.wordlist_v3())
        self.assertEqual(len(unknown), 3)
        self.assertTrue(all(u["word"] == "磨叽" for u in unknown))
        self.assertEqual(len(known), 27)

    def test_dual_is_deterministic(self):
        old = WordList.from_words(dataset.wordlist_v1())
        new = WordList.from_words(dataset.wordlist_v2())
        X, y, _, _ = trainer.prepare(self.recs, old, new, self.sr)
        ma, _, _ = trainer.dual_process_update(X, y, len(new))
        mb, _, _ = trainer.dual_process_update(X, y, len(new))
        np.testing.assert_array_equal(ma.W, mb.W)
        np.testing.assert_array_equal(ma.b, mb.b)


if __name__ == "__main__":
    unittest.main()
