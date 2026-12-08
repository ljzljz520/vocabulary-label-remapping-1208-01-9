"""Web 界面与 JSON API（仅标准库 http.server）。

  GET  /                     界面
  GET  /static/*             前端资源
  GET  /api/example          载入示例：三份词表 + 30 条旧标签录音
  GET  /api/audio?set=&name= 录音试听
  POST /api/swap             {words, i, j} → 互换两行后的新词表
  POST /api/update           {old_words, new_words, dataset, seats} → 单次更新 + 评分
  POST /api/compare          {old_words, new_words, dataset} → 单机 vs 双进程逐项对比
"""
from __future__ import annotations

import argparse
import json
import re
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import numpy as np

from . import dataset, trainer
from .wordlist import WordList

ROOT = Path(__file__).resolve().parent.parent
STATIC_DIR = Path(__file__).resolve().parent / "static"
EXAMPLES_DIR = ROOT / "examples"
PARITY_TOL = 2e-4

_SAFE_NAME = re.compile(r"^[\w.\-]+$")


def _run_update(old_words, new_words, kind, seats):
    old = WordList.from_words(old_words)
    new = WordList.from_words(new_words)
    t0 = time.perf_counter()
    recs = dataset.load_recordings(kind, EXAMPLES_DIR)
    sr = recs[0]["sr"] if recs else 16000
    X, y, known, unknown = trainer.prepare(recs, old, new, sr)
    feat_s = time.perf_counter() - t0
    n_classes = len(new)
    if seats == 1:
        model, losses, train_s = trainer.single_machine_update(X, y, n_classes)
    else:
        model, losses, train_s = trainer.dual_process_update(X, y, n_classes)
    t1 = time.perf_counter()
    sc = trainer.score(model, X, y)
    total_s = time.perf_counter() - t0
    return {
        "model": model, "losses": losses, "X": X, "y": y,
        "known": known, "unknown": unknown,
        "metrics": {
            "seats": seats, "n_samples": len(recs), "n_known": len(known),
            "n_unknown": len(unknown), "n_classes": n_classes,
            "loss_first": losses[0], "loss_last": losses[-1],
            "accuracy": sc["accuracy"],
            "feature_seconds": feat_s, "train_seconds": train_s,
            "score_seconds": time.perf_counter() - t1,
            "total_seconds": total_s,
        },
    }


def _predictions(model, X, y, known):
    P = model.predict_proba(X)
    out = []
    for i, item in enumerate(known):
        out.append({
            **item,
            "pred_label": int(P[i].argmax()),
            "pred_prob": float(P[i].max()),
            "true_prob": float(P[i, y[i]]),
            "correct": bool(P[i].argmax() == y[i]),
        })
    return out, P


class Handler(BaseHTTPRequestHandler):
    server_version = "DialectTrainer/0.1"

    # ---------- 基础 ----------

    def log_message(self, *args):
        pass

    def _send_json(self, obj, code=200):
        body = json.dumps(obj, ensure_ascii=False).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _send_file(self, path: Path, content_type):
        data = path.read_bytes()
        self.send_response(200)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def _error(self, code, msg):
        self._send_json({"error": msg}, code)

    def _read_json(self):
        length = int(self.headers.get("Content-Length") or 0)
        if not length:
            return {}
        return json.loads(self.rfile.read(length).decode("utf-8"))

    # ---------- GET ----------

    def do_GET(self):
        url = urlparse(self.path)
        path = url.path
        try:
            if path == "/":
                self._send_file(STATIC_DIR / "index.html", "text/html; charset=utf-8")
            elif path.startswith("/static/"):
                name = path[len("/static/"):]
                if not _SAFE_NAME.match(name):
                    return self._error(400, "非法文件名")
                f = STATIC_DIR / name
                if not f.is_file():
                    return self._error(404, "资源不存在")
                ctype = {".js": "text/javascript", ".css": "text/css"}.get(
                    f.suffix, "application/octet-stream")
                self._send_file(f, ctype)
            elif path == "/api/example":
                self._api_example()
            elif path == "/api/audio":
                self._api_audio(parse_qs(url.query))
            else:
                self._error(404, "未知路径")
        except Exception as e:  # noqa: BLE001
            self._error(500, f"{type(e).__name__}: {e}")

    def _api_example(self):
        dataset.ensure_wordlists(EXAMPLES_DIR)
        lists = {}
        for key in ("v1", "v2", "v3"):
            wl = WordList.load(EXAMPLES_DIR / f"wordlist_{key}.csv")
            lists[key] = {"name": f"wordlist_{key}.csv", "words": list(wl.words)}
        recs = dataset.load_recordings("example30", EXAMPLES_DIR)
        v1 = WordList.from_words(lists["v1"]["words"])
        recordings = [{
            "name": r["name"],
            "old_label": r["old_label"],
            "word": v1.word_at(r["old_label"]) if 0 <= r["old_label"] < len(v1) else None,
            "audio_url": f"/api/audio?set=example30&name={r['name']}",
        } for r in recs]
        self._send_json({"lists": lists, "recordings": recordings,
                         "defaults": {"old": "v1", "new": "v2"}})

    def _api_audio(self, query):
        kind = query.get("set", [""])[0]
        name = query.get("name", [""])[0]
        if kind not in dataset.DATASETS or not _SAFE_NAME.match(name):
            return self._error(400, "非法参数")
        f = dataset.ensure_recordings(kind, EXAMPLES_DIR) / name
        if not f.is_file():
            return self._error(404, "录音不存在")
        self._send_file(f, "audio/wav")

    # ---------- POST ----------

    def do_POST(self):
        try:
            body = self._read_json()
            if self.path == "/api/swap":
                self._api_swap(body)
            elif self.path == "/api/update":
                self._api_update(body)
            elif self.path == "/api/compare":
                self._api_compare(body)
            else:
                self._error(404, "未知路径")
        except (ValueError, IndexError, KeyError) as e:
            self._error(400, f"{type(e).__name__}: {e}")
        except Exception as e:  # noqa: BLE001
            self._error(500, f"{type(e).__name__}: {e}")

    def _api_swap(self, body):
        wl = WordList.from_words(body["words"])
        i, j = int(body["i"]), int(body["j"])
        swapped = wl.swap_rows(i, j)
        self._send_json({"words": list(swapped.words), "i": i, "j": j})

    def _api_update(self, body):
        kind = body.get("dataset", "example30")
        seats = int(body.get("seats", 2))
        if seats not in (1, 2):
            return self._error(400, "seats 只能为 1（单机）或 2（双进程）")
        r = _run_update(body["old_words"], body["new_words"], kind, seats)
        resp = {"dataset": kind, "metrics": r["metrics"],
                "unknown": r["unknown"]}
        if kind == "example30":
            preds, _ = _predictions(r["model"], r["X"], r["y"], r["known"])
            resp["predictions"] = preds
        self._send_json(resp)

    def _api_compare(self, body):
        kind = body.get("dataset", "example30")
        old_words, new_words = body["old_words"], body["new_words"]
        r1 = _run_update(old_words, new_words, kind, seats=1)
        r2 = _run_update(old_words, new_words, kind, seats=2)
        preds1, P1 = _predictions(r1["model"], r1["X"], r1["y"], r1["known"])
        P2 = r2["model"].predict_proba(r2["X"])
        items = []
        for i, p in enumerate(preds1):
            diff = float(np.abs(P1[i] - P2[i]).max())
            items.append({**p,
                          "pred_label_dual": int(P2[i].argmax()),
                          "pred_prob_dual": float(P2[i].max()),
                          "diff": diff,
                          "within_tol": diff < PARITY_TOL})
        max_diff = max((it["diff"] for it in items), default=0.0)
        self._send_json({
            "dataset": kind,
            "metrics": {"single": r1["metrics"], "dual": r2["metrics"]},
            "known": items,
            "unknown": r1["unknown"],
            "max_diff": max_diff,
            "tol": PARITY_TOL,
            "pass": max_diff < PARITY_TOL,
        })


def main():
    parser = argparse.ArgumentParser(description="地方音词表跨版本训练工具")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()
    dataset.ensure_wordlists(EXAMPLES_DIR)
    srv = ThreadingHTTPServer((args.host, args.port), Handler)
    print(f"界面: http://{args.host}:{args.port}/")
    srv.serve_forever()


if __name__ == "__main__":
    main()
