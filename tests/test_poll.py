"""匿名试听与投票核心逻辑测试（不依赖 numpy / 网络）。

覆盖：
- 40 名听众、20 正序 / 20 反序；
- 匿名视图不含真实录音名，按听众顺序给出匿名试听链接；
- 回投/改选只保留最后一次，真实票数按投票时点还原；
- 交换匿名标记不改变已落账的真实票数，之后的投票按新归属还原；
- 封票签发（HMAC 验签、录音指纹、账本摘要），封票后投票/换标被拒；
- 重复封票返回同一份已签样，已签样不可变。
"""
import hashlib
import hmac
import tempfile
import unittest
from pathlib import Path

from dialect_trainer import poll


def _sha(b):
    return hashlib.sha256(b).hexdigest()


class PollFixture:
    """两段互不相同的“录音”文件 + 一个匿名投票，用于逻辑测试。"""

    def __init__(self, tmp: Path):
        (tmp / "a.wav").write_bytes(b"RIFF-fake-A" * 10)
        (tmp / "b.wav").write_bytes(b"RIFF-fake-B" * 10)
        self.candidates = [
            poll.Candidate(0, "example30", "a.wav", 0, "伢子",
                           tmp / "a.wav"),
            poll.Candidate(1, "example30", "b.wav", 1, "囡囡",
                           tmp / "b.wav"),
        ]
        self.key = b"test-signing-key-32-bytes-long!!"
        self.p = poll.Poll.new("p-test", self.candidates, signing_key=self.key)

    def markers(self):
        return list(self.p.listeners)

    def real_votes(self, a=0, b=0):
        """按真实录音 a / b 各投若干票（标记由当前版本映射，独立于试听顺序）。"""
        ms = self.markers()
        for m in ms[:a]:
            self.p.vote(m, poll.label_of(0, self.p.epoch))
        for m in ms[a:a + b]:
            self.p.vote(m, poll.label_of(1, self.p.epoch))


class TestPollCore(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp = Path(self._tmp.name)
        self.fx = PollFixture(self.tmp)
        self.p = self.fx.p

    def tearDown(self):
        self._tmp.cleanup()

    # ---- 名额与顺序 ----

    def test_counterbalanced_orders(self):
        orders = [lst.order for lst in self.p.listeners.values()]
        self.assertEqual(len(orders), 40)
        self.assertEqual(sum(1 for o in orders if o == (0, 1)), 20)
        self.assertEqual(sum(1 for o in orders if o == (1, 0)), 20)
        self.assertEqual(len(set(self.p.listeners)), 40)

    def test_anonymous_view_hides_real_names(self):
        view = self.p.state_view()
        blob = json_dumps(view["listeners"])
        self.assertNotIn("a.wav", blob)
        self.assertNotIn("b.wav", blob)
        self.assertEqual(len(view["listeners"]), 40)
        for lst in view["listeners"]:
            self.assertIn("marker", lst)
            self.assertIn("first_audio", lst)
            self.assertIn("first_label", lst)
            self.assertIn(lst["first_label"], ("甲", "乙"))

    def test_listener_audio_follows_personal_order(self):
        lst = self.p.listeners[self.fx.markers()[0]]
        first, _ = self.p.listener_audio(lst.marker, 0)
        second, _ = self.p.listener_audio(lst.marker, 1)
        expect_first = self.fx.candidates[lst.order[0]].path.read_bytes()
        expect_second = self.fx.candidates[lst.order[1]].path.read_bytes()
        self.assertEqual(first, expect_first)
        self.assertEqual(second, expect_second)

    # ---- 投票与改选 ----

    def test_revote_keeps_last_ballot_only(self):
        m = self.fx.markers()[0]
        lst = self.p.listeners[m]
        first_label = poll.label_of(0, self.p.epoch)   # 选真实 A
        other = poll.label_of(1, self.p.epoch)         # 选真实 B
        self.p.vote(m, first_label)
        self.p.vote(m, other)   # 改选
        self.p.vote(m, first_label)  # 再改回
        audit = self.p.audit()
        self.assertEqual(audit["voters"], 1)
        self.assertEqual(audit["ballots"], 3)
        self.assertEqual(audit["by_real"][0]["votes"], 1)
        self.assertEqual(audit["by_real"][1]["votes"], 0)
        self.assertEqual(audit["consistency"]["real_total"], 1)

    def test_double_vote_counts_once(self):
        m = self.fx.markers()[1]
        label = poll.label_of(self.p.listeners[m].order[0], self.p.epoch)
        self.p.vote(m, label)
        self.p.vote(m, label)
        a = self.p.audit()
        self.assertEqual(a["voters"], 1)
        self.assertEqual(sum(r["votes"] for r in a["by_real"]), 1)

    # ---- 交换匿名标记 ----

    def test_exchange_preserves_real_tally(self):
        self.fx.real_votes(a=7, b=5)
        before = [r["votes"] for r in self.p.audit()["by_real"]]
        old_epoch = self.p.epoch
        res = self.p.exchange_markers()
        after = [r["votes"] for r in self.p.audit()["by_real"]]
        self.assertEqual(before, after, "交换匿名标记不能改变各版真实票数")
        self.assertEqual(res["epoch"], old_epoch ^ 1)
        self.assertEqual(res["by_real"][0]["votes"], 7)
        self.assertEqual(res["by_real"][1]["votes"], 5)

        # 换标后，尚未投票的听众按新归属计票
        fresh = next(mk for mk in self.fx.markers()
                     if self.p._votes.get(mk) is None)
        self.p.vote(fresh, poll.label_of(1, self.p.epoch))
        a = self.p.audit()
        self.assertEqual([r["votes"] for r in a["by_real"]], [7, 6])

    def test_exchange_twice_is_identity(self):
        self.fx.real_votes(a=3, b=4)
        self.p.exchange_markers()
        self.p.exchange_markers()
        self.assertEqual(self.p.epoch, 0)
        self.assertEqual([r["votes"] for r in self.p.audit()["by_real"]], [3, 4])

    # ---- 封票签发 ----

    def test_seal_signs_and_verifies(self):
        self.fx.real_votes(a=9, b=6)
        r = self.p.seal()
        sealed = r["sealed"]
        self.assertEqual(sealed["winner"], 0)
        self.assertEqual([t["votes"] for t in sealed["tally"]], [9, 6])
        self.assertTrue(r["verify"]["valid"])
        self.assertTrue(r["verify"]["signature_valid"])
        self.assertTrue(r["verify"]["ledger_valid"])
        # 录音指纹与文件实际内容一致
        for cand, signed in zip(self.fx.candidates, sealed["candidates"]):
            self.assertEqual(signed["audio_sha256"],
                             _sha(cand.path.read_bytes()))
        # 手工复算签名
        payload = {k: v for k, v in sealed.items()
                   if k not in ("signature", "signature_alg")}
        expect = hmac.new(self.fx.key, poll._canonical(payload),
                          hashlib.sha256).hexdigest()
        self.assertEqual(expect, sealed["signature"])

    def test_seal_freezes_against_later_changes(self):
        self.fx.real_votes(a=4, b=3)
        r1 = self.p.seal()
        snap = dict(r1["sealed"])
        # 封票后投票被拒
        m = self.fx.markers()[20]
        with self.assertRaises(poll.PollSealed):
            self.p.vote(m, "甲")
        # 封票后换标被拒
        with self.assertRaises(poll.PollSealed):
            self.p.exchange_markers()
        # 重复封票返回同一被签对象
        r2 = self.p.seal()
        self.assertEqual(snap, dict(r2["sealed"]))
        # 已签样稳定
        self.assertTrue(r2["verify"]["valid"])

    def test_winner_audio_matches_signature(self):
        self.fx.real_votes(a=2, b=8)
        self.p.seal()
        data, meta = self.p.winner_audio()
        self.assertEqual(meta["winner"], 1)
        self.assertEqual(data, self.fx.candidates[1].path.read_bytes())
        self.assertEqual(meta["sha256"], _sha(data))

    def test_tie_is_deterministic(self):
        self.fx.real_votes(a=5, b=5)
        r = self.p.seal()
        self.assertTrue(r["sealed"]["tie"])
        self.assertEqual(r["sealed"]["winner"], 0)

    def test_standing_vote_survives_exchange_then_seal(self):
        self.fx.real_votes(a=6, b=4)
        self.p.exchange_markers()
        r = self.p.seal()
        self.assertEqual([t["votes"] for t in r["sealed"]["tally"]], [6, 4])
        self.assertEqual(r["sealed"]["winner"], 0)
        self.assertTrue(r["verify"]["valid"])

    def test_concurrent_revotes_stay_consistent(self):
        import threading
        markers = self.fx.markers()
        labels = [poll.label_of(0, self.p.epoch), poll.label_of(1, self.p.epoch)]

        def hammer(i):
            for k in range(25):
                self.p.vote(markers[i], labels[(i + k) % 2])

        ts = [threading.Thread(target=hammer, args=(i,))
              for i in range(len(markers))]
        for t in ts:
            t.start()
        for t in ts:
            t.join()

        audit = self.p.audit()
        self.assertEqual(audit["voters"], 40)
        self.assertEqual(audit["ballots"], 40 * 25)
        self.assertEqual(sum(r["votes"] for r in audit["by_real"]), 40)
        self.assertTrue(audit["consistency"]["ok"])
        # 逐票重算与增量计数一致，且每名听众只有最后一张在账
        final = [self.p._votes[m].candidate for m in markers]
        self.assertEqual([r["votes"] for r in audit["by_real"]],
                         [final.count(0), final.count(1)])


def json_dumps(obj):
    import json
    return json.dumps(obj, ensure_ascii=False)


if __name__ == "__main__":
    unittest.main()
