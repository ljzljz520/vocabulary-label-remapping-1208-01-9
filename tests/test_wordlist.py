import unittest

from dialect_trainer.wordlist import WordList


class TestWordList(unittest.TestCase):
    def setUp(self):
        self.old = WordList.from_words(["甲", "乙", "丙", "丁"])

    def test_label_is_row_index(self):
        self.assertEqual(self.old.label_of("丙"), 2)
        self.assertEqual(self.old.word_at(0), "甲")

    def test_swap_rows(self):
        new = self.old.swap_rows(1, 3)
        self.assertEqual(list(new.words), ["甲", "丁", "丙", "乙"])
        # 原表不变
        self.assertEqual(self.old.label_of("乙"), 1)

    def test_swap_out_of_range(self):
        with self.assertRaises(IndexError):
            self.old.swap_rows(0, 4)

    def test_mapping_synonym_labels(self):
        new = self.old.swap_rows(1, 3)
        m = self.old.mapping_to(new)
        self.assertEqual(m, {0: 0, 1: 3, 2: 2, 3: 1})

    def test_mapping_missing_word_is_none(self):
        new = WordList.from_words(["甲", "乙", "丙"])
        m = self.old.mapping_to(new)
        self.assertIsNone(m[3])  # 丁 → 未知词 → 未定

    def test_duplicate_words_rejected(self):
        with self.assertRaises(ValueError):
            WordList.from_words(["甲", "甲"])


if __name__ == "__main__":
    unittest.main()
