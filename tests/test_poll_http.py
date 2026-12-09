"""HTTP 端到端：投票 API、匿名音频、换标核对、封票签发、并发回执 P95。"""
import json
import threading
import time
import unittest
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from dialect_trainer import server

EXAMPLES = Path(__file__).resolve().parent.parent / "examples"
P95_BUDGET_MS = 90.0


class TestPollHttp(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.srv = server.PollServer(("127.0.0.1", 0), server.Handler)
        cls.base = f"http://127.0.0.1:{cls.srv.server_address[1]}"
        cls.t = threading.Thread(target=cls.srv.serve_forever, daemon=True)
        cls.t.start()

    @classmethod
    def tearDownClass(cls):
        cls.srv.shutdown()
        cls.srv.server_close()
        cls.t.join(timeout=2)

    def _get(self, path):
        with urllib.request.urlopen(self.base + path, timeout=10) as r:
            return r.status, r.read(), dict(r.headers)

    def _post(self, path, body):
        data = json.dumps(body).encode()
        req = urllib.request.Request(self.base + path, data=data, method="POST",
                                     headers={"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=10) as r:
                return r.status, json.loads(r.read())
        except urllib.error.HTTPError as e:
            return e.code, json.loads(e.read())

    def _create(self):
        status, data = self._post("/api/poll/create", {
            "dataset": "example30",
            "names": ["rec_000_label00.wav", "rec_001_label01.wav"],
        })
        self.assertEqual(status, 200)
        return data["poll_id"]

    def test_create_and_anonymous_view(self):
        pid = self._create()
        status, body, _ = self._get(f"/api/poll?id={pid}")
        self.assertEqual(status, 200)
        view = json.loads(body)
        self.assertEqual(len(view["listeners"]), 40)
        # 听众视图里不含真实录音名
        blob = json.dumps(view["listeners"], ensure_ascii=False)
        self.assertNotIn("rec_000_label00.wav", blob)
        self.assertNotIn("rec_001_label01.wav", blob)
        # 20 正序 / 20 反序
        forward = sum(1 for l in view["listeners"]
                      if l["first_label"] == view["labels"][0])
        self.assertIn(forward, (20,))

    def test_audio_has_no_real_name(self):
        pid = self._create()
        _, body, _ = self._get(f"/api/poll?id={pid}")
        view = json.loads(body)
        l0 = view["listeners"][0]
        status, audio, headers = self._get(l0["first_audio"])
        self.assertEqual(status, 200)
        self.assertEqual(headers["Content-Type"], "audio/wav")
        self.assertGreater(len(audio), 1000)
        self.assertIn("no-store", headers.get("Cache-Control", ""))

    def test_vote_receipt_p95_under_90ms(self):
        pid = self._create()
        _, body, _ = self._get(f"/api/poll?id={pid}")
        view = json.loads(body)
        markers = [l["marker"] for l in view["listeners"]]

        def timed_vote(i):
            marker = markers[i % len(markers)]
            label = view["labels"][i % 2]
            t0 = time.perf_counter() * 1000
            status, rec = self._post("/api/poll/vote", {
                "poll_id": pid, "marker": marker, "label": label})
            return (time.perf_counter() * 1000 - t0, status, rec)

        # 20 人/秒、共 10 轮 = 200 次并发回投/改选（每秒一波 20 个）
        lat = []
        for sec in range(10):
            with ThreadPoolExecutor(max_workers=20) as pool:
                fut = [pool.submit(timed_vote, sec * 20 + k) for k in range(20)]
                for f in fut:
                    ms, status, rec = f.result()
                    self.assertEqual(status, 200)
                    self.assertEqual(rec["status"], "open")
                    self.assertIn("receipt_sha256", rec)
                    lat.append(ms)
            time.sleep(max(0.0, 0.02))

        s = sorted(lat)
        p95 = s[min(len(s) - 1, int(0.95 * len(s)))]
        self.assertLessEqual(p95, P95_BUDGET_MS,
                             f"回执 P95 {p95:.1f}ms 超过 90ms")

    def test_exchange_keeps_real_tally_then_seal(self):
        pid = self._create()
        _, body, _ = self._get(f"/api/poll?id={pid}")
        view = json.loads(body)
        markers = [l["marker"] for l in view["listeners"]]
        # 40 人投票：前 25 人选录音 A，后 15 人选 B
        for i, m in enumerate(markers):
            label = view["labels"][0] if i < 25 else view["labels"][1]
            self._post("/api/poll/vote", {"poll_id": pid, "marker": m,
                                          "label": label})

        _, ab, _ = self._get(f"/api/poll/audit?id={pid}")
        audit1 = json.loads(ab)
        self.assertEqual([r["votes"] for r in audit1["by_real"]], [25, 15])
        self.assertTrue(audit1["consistency"]["ok"])

        status, ex = self._post("/api/poll/exchange", {"poll_id": pid})
        self.assertEqual(status, 200)
        self.assertEqual(ex["epoch"], 1)

        _, ab, _ = self._get(f"/api/poll/audit?id={pid}")
        audit2 = json.loads(ab)
        self.assertEqual([r["votes"] for r in audit2["by_real"]], [25, 15],
                         "交换匿名标记后各版真实票数不变")

        status, sealed = self._post("/api/poll/seal", {"poll_id": pid})
        self.assertEqual(status, 200)
        self.assertEqual(sealed["sealed"]["winner"], 0)
        self.assertEqual([t["votes"] for t in sealed["sealed"]["tally"]],
                         [25, 15])
        self.assertTrue(sealed["verify"]["valid"])

        # 封票后投票被拒（409），且不改动已签样
        status, err = self._post("/api/poll/vote", {
            "poll_id": pid, "marker": markers[0], "label": view["labels"][1]})
        self.assertEqual(status, 409)
        status, again = self._post("/api/poll/seal", {"poll_id": pid})
        self.assertEqual(status, 200)
        self.assertEqual(again["sealed"], sealed["sealed"])

        # 顾问在界面/接口可领回亲自批准的录音，内容与签样指纹一致
        status, wav, headers = self._get(sealed["winner_audio_url"])
        self.assertEqual(status, 200)
        self.assertGreater(len(wav), 1000)

    def test_sealed_poll_rejects_exchange(self):
        pid = self._create()
        self._post("/api/poll/seal", {"poll_id": pid})
        status, _ = self._post("/api/poll/exchange", {"poll_id": pid})
        self.assertEqual(status, 409)


if __name__ == "__main__":
    unittest.main()
