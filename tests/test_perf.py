"""性能：四核、两个训练席轮换字表，600 条一秒样本 30 秒内完成有效更新和评分。"""
import time
import unittest
from pathlib import Path

from dialect_trainer import dataset, trainer
from dialect_trainer.wordlist import WordList

EXAMPLES = Path(__file__).resolve().parent.parent / "examples"
BUDGET_SECONDS = 30.0


class TestPerf(unittest.TestCase):
    def test_batch600_update_and_score_within_budget(self):
        old = WordList.from_words(dataset.wordlist_v1())
        new = WordList.from_words(dataset.wordlist_v2())
        recs = dataset.load_recordings("batch600", EXAMPLES)
        self.assertEqual(len(recs), 600)

        t0 = time.perf_counter()
        X, y, known, unknown = trainer.prepare(recs, old, new, recs[0]["sr"])
        model, losses, train_s = trainer.dual_process_update(X, y, len(new))
        sc = trainer.score(model, X, y)
        total = time.perf_counter() - t0

        # 有效更新：损失显著下降、准确率达标
        self.assertLess(losses[-1], losses[0])
        self.assertGreaterEqual(sc["accuracy"], 0.9)
        self.assertEqual(sc["n"], 600)
        self.assertEqual(len(unknown), 0)
        self.assertLess(total, BUDGET_SECONDS,
                        f"更新+评分用时 {total:.1f}s 超过 {BUDGET_SECONDS:.0f}s")
        print(f"\n[perf] 600 条：特征+更新+评分 {total:.2f}s"
              f"（训练 {train_s:.2f}s），准确率 {sc['accuracy']:.3f}，"
              f"损失 {losses[0]:.4f} → {losses[-1]:.4f}")


if __name__ == "__main__":
    unittest.main()
