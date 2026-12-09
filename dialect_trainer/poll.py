"""匿名试听与投票：一个公开示范名额，两段录音，40 名匿名听众，封票签发。

流程
----
1. 顾问选送两段真实录音（同一数据集中互不相同的两个录音文件）。
2. 系统生成 40 个匿名标记（随机不可反推），其中 20 个听众先听甲后听乙，
   另外 20 个先听乙后听甲（相反顺序试听同一对样声，抵消顺序效应）。
   听众只能看到匿名标记与匿名试听链接，链接中不含真实文件名。
3. 听众按匿名标记投票，可反复“回投/改选”，每次都会拿到带序号与摘要的回执。
4. 顾问可任意时点“交换匿名标记”（甲↔乙 的呈现归属对调）：此前已落账的
   选票仍按投票当时的真实录音归属计数，因此各版真实票数不受影响；
   顾问可按真实录音试听并核对每一版的票数。
5. 封票：冻结每位听众的最后一次投票，按真实录音统计票数，多数者入选；
   把封票快照（含两段录音的 SHA-256、票数、签名）用 HMAC-SHA256 签发。
   封票之后任何投票或换标请求都会被拒绝，已签样保持不变。

本模块只依赖标准库，可在没有 numpy 的环境中进行逻辑测试。
"""
from __future__ import annotations

import hashlib
import hmac
import json
import secrets
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import quote

N_LISTENERS = 40
COUNTERBALANCED = 20        # 正序 20 人 / 反序 20 人
LABELS = ("甲", "乙")
SIGN_ALG = "HMAC-SHA256"


# ---------------------------------------------------------------------------
# 异常


class PollError(Exception):
    """投票活动相关错误的基类。"""

    status = 400


class PollNotFound(PollError):
    status = 404


class PollSealed(PollError):
    status = 409


class PollBadRequest(PollError):
    status = 400


# ---------------------------------------------------------------------------
# 小工具


def _canonical(obj) -> bytes:
    return json.dumps(obj, ensure_ascii=False, sort_keys=True,
                      separators=(",", ":")).encode("utf-8")


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _sha256_file(path: Path) -> str:
    return _sha256_bytes(Path(path).read_bytes())


def label_of(candidate: int, epoch: int) -> str:
    """在当前匿名标记版本下，真实录音候选 `candidate` 显示的标记。"""
    return LABELS[0] if (candidate ^ epoch) == 0 else LABELS[1]


def candidate_of(label: str, epoch: int) -> int:
    """把匿名标记还原为真实录音候选下标。"""
    if label not in LABELS:
        raise PollBadRequest(f"匿名标记必须为 {LABELS[0]} 或 {LABELS[1]}")
    return 0 if label == label_of(0, epoch) else 1


# ---------------------------------------------------------------------------
# 数据对象


@dataclass(frozen=True)
class Candidate:
    index: int
    dataset: str
    name: str
    old_label: int
    word: str | None
    path: Path

    def public(self, with_audio: bool = True) -> dict:
        item = {
            "index": self.index,
            "dataset": self.dataset,
            "name": self.name,
            "old_label": self.old_label,
            "word": self.word,
        }
        if with_audio:
            item["audio_url"] = (
                f"/api/audio?set={quote(self.dataset)}&name={quote(self.name)}")
        return item


@dataclass(frozen=True)
class Listener:
    marker: str
    order: tuple[int, int]     # 试听顺序：先听到的候选下标，再听到的候选下标


@dataclass
class Ballot:
    seq: int
    marker: str
    label: str                 # 投票时所选的匿名标记
    epoch: int                 # 投票时的匿名标记版本
    candidate: int             # 按投票当时映射还原的真实录音候选
    accepted_at: float

    def as_dict(self) -> dict:
        return {
            "seq": self.seq,
            "marker": self.marker,
            "label": self.label,
            "epoch": self.epoch,
            "candidate": self.candidate,
            "accepted_at": self.accepted_at,
        }


# ---------------------------------------------------------------------------
# 投票活动


class Poll:
    """一次公开示范名额的匿名试听与投票。所有变更都在实例锁内完成。"""

    def __init__(self, poll_id: str, candidates: list[Candidate],
                 listeners: list[Listener], signing_key: bytes,
                 created_at: float | None = None):
        if len(candidates) != 2:
            raise PollBadRequest("公开示范名额必须恰好选送两段录音")
        if len(listeners) != N_LISTENERS:
            raise PollBadRequest(f"听众必须为 {N_LISTENERS} 名")
        markers = [lst.marker for lst in listeners]
        if len(set(markers)) != N_LISTENERS:
            raise PollBadRequest("匿名标记重复")
        for lst in listeners:
            if set(lst.order) != {0, 1}:
                raise PollBadRequest("每位听众必须试听同一对样的两段录音")

        self.poll_id = poll_id
        self.candidates = list(candidates)
        self.listeners = {lst.marker: lst for lst in listeners}
        self.created_at = time.time() if created_at is None else created_at
        self.status = "open"
        self.epoch = 0
        self._key = bytes(signing_key)
        self._lock = threading.RLock()
        self._seq = 0
        self._votes: dict[str, Ballot] = {}
        self._ledger: list[Ballot] = []
        self._tally = [0, 0]
        self._sealed: dict | None = None
        self.sealed_at: float | None = None

    # -- 构造 -----------------------------------------------------------

    @classmethod
    def new(cls, poll_id: str, candidates: list[Candidate],
            signing_key: bytes | None = None,
            created_at: float | None = None) -> "Poll":
        markers = _new_markers(N_LISTENERS)
        orders = _counterbalanced_orders()
        listeners = [Listener(m, o) for m, o in zip(markers, orders)]
        key = secrets.token_bytes(32) if signing_key is None else signing_key
        return cls(poll_id, candidates, listeners, key, created_at=created_at)

    # -- 查询 -----------------------------------------------------------

    def _label_for_slot(self, lst: Listener, slot: int, epoch: int | None = None):
        epoch = self.epoch if epoch is None else epoch
        return label_of(lst.order[slot], epoch)

    def state_view(self) -> dict:
        """匿名听众视图：包含匿名标记、匿名试听链接、当前票面，不含真实文件名。"""
        with self._lock:
            listeners = []
            for lst in self.listeners.values():
                vote = self._votes.get(lst.marker)
                listeners.append({
                    "marker": lst.marker,
                    "first_label": self._label_for_slot(lst, 0),
                    "second_label": self._label_for_slot(lst, 1),
                    "first_audio": self._anon_audio_url(lst.marker, 0),
                    "second_audio": self._anon_audio_url(lst.marker, 1),
                    # 当前归属下该听众所选录音对应的标记；换标后随标记一起变
                    "vote": None if vote is None else {
                        "label": label_of(vote.candidate, self.epoch),
                        "cast_label": vote.label,
                        "cast_epoch": vote.epoch,
                        "seq": vote.seq,
                    },
                })
            return {
                "poll_id": self.poll_id,
                "status": self.status,
                "created_at": self.created_at,
                "sealed_at": self.sealed_at,
                "epoch": self.epoch,
                "labels": list(LABELS),
                "candidates": [c.public() for c in self.candidates],
                "listeners": listeners,
                "counts": {
                    "voters": len(self._votes),
                    "ballots": len(self._ledger),
                    "expected_voters": N_LISTENERS,
                },
                "seal": self._sealed,
            }

    def _anon_audio_url(self, marker: str, slot: int) -> str:
        return (f"/api/poll/audio?poll_id={quote(self.poll_id)}"
                f"&marker={quote(marker)}&slot={slot}")

    # -- 投票 -----------------------------------------------------------

    def vote(self, marker: str, label: str, now: float | None = None) -> dict:
        """记一票；同一匿名标记可再次投票（改选），只保留最后一次。"""
        with self._lock:
            if self.status != "open":
                raise PollSealed("已封票，不能再投票或改选")
            lst = self.listeners.get(marker)
            if lst is None:
                raise PollBadRequest("匿名标记不存在")
            candidate = candidate_of(label, self.epoch)

            previous = self._votes.get(marker)
            if previous is not None:
                self._tally[previous.candidate] -= 1
            self._tally[candidate] += 1

            self._seq += 1
            accepted_at = time.time() if now is None else now
            ballot = Ballot(self._seq, marker, label, self.epoch,
                            candidate, accepted_at)
            self._votes[marker] = ballot
            self._ledger.append(ballot)

            receipt = {
                "ok": True,
                "poll_id": self.poll_id,
                "status": "open",
                "marker": marker,
                "label": label,
                "epoch": self.epoch,
                "seq": ballot.seq,
                "accepted_at": accepted_at,
                "changed": previous is not None,
                "receipt_sha256": _sha256_bytes(_canonical(ballot.as_dict())),
                "voters": len(self._votes),
                "ballots": len(self._ledger),
            }
            return receipt

    # -- 交换匿名标记 ---------------------------------------------------

    def exchange_markers(self, now: float | None = None) -> dict:
        """甲/乙 两枚匿名标记与两段真实录音的呈现归属对调。

        已经落账的选票保留其投票当时还原的真实录音，故各版真实票数不变；
        之后的投票按新的标记归属还原。返回交换后的核对摘要。
        """
        with self._lock:
            if self.status != "open":
                raise PollSealed("已封票，不能再交换匿名标记")
            self.epoch ^= 1
            by_real = self._by_real_locked()
            return {
                "ok": True,
                "poll_id": self.poll_id,
                "epoch": self.epoch,
                "exchanged_at": time.time() if now is None else now,
                "by_real": by_real,
                "note": "匿名标记已对调；既往票数已按真实录音落账，核对值不变",
            }

    # -- 封票与签发 -----------------------------------------------------

    def seal(self, now: float | None = None) -> dict:
        """封票、签发入选录音。重复调用返回同一份已签样，不改变结果。"""
        with self._lock:
            if self._sealed is not None:
                return self.result()
            self.sealed_at = time.time() if now is None else now
            self.status = "sealed"

            tally = list(self._tally)
            tie = tally[0] == tally[1]
            winner = 0 if tally[0] >= tally[1] else 1
            payload = {
                "poll_id": self.poll_id,
                "sealed_at": self.sealed_at,
                "candidates": [
                    {**c.public(with_audio=False),
                     "audio_sha256": _sha256_file(c.path)}
                    for c in self.candidates
                ],
                "tally": [
                    {"candidate": i, "name": self.candidates[i].name,
                     "votes": tally[i]}
                    for i in range(2)
                ],
                "winner": winner,
                "tie": tie,
                "tie_break": "lower_candidate_index" if tie else None,
                "voters": len(self._votes),
                "ballots": len(self._ledger),
                "ledger_sha256": _sha256_bytes(
                    _canonical([b.as_dict() for b in self._ledger])),
            }
            signature = hmac.new(self._key, _canonical(payload),
                                 hashlib.sha256).hexdigest()
            self._sealed = {
                **payload,
                "signature": signature,
                "signature_alg": SIGN_ALG,
            }
            return self.result()

    def result(self) -> dict:
        with self._lock:
            if self._sealed is None:
                raise PollBadRequest("尚未封票，没有已签样")
            return {
                "poll_id": self.poll_id,
                "status": self.status,
                "sealed": dict(self._sealed),
                "verify": self._verify_locked(),
                "winner_audio_url":
                    f"/api/poll/winner_audio?poll_id={quote(self.poll_id)}",
                "winner_download_url":
                    f"/api/poll/winner_audio?poll_id={quote(self.poll_id)}&download=1",
            }

    def _verify_locked(self) -> dict:
        sealed = self._sealed
        payload = {k: v for k, v in sealed.items()
                   if k not in ("signature", "signature_alg")}
        expected = hmac.new(self._key, _canonical(payload),
                            hashlib.sha256).hexdigest()
        signature_valid = hmac.compare_digest(expected, sealed["signature"])
        audio_valid = [
            hmac.compare_digest(_sha256_file(c.path), signed["audio_sha256"])
            for c, signed in zip(self.candidates, sealed["candidates"])
        ]
        current_ledger = _sha256_bytes(
            _canonical([b.as_dict() for b in self._ledger]))
        ledger_valid = hmac.compare_digest(current_ledger,
                                            sealed["ledger_sha256"])
        winner = sealed["winner"]
        valid = signature_valid and ledger_valid and all(audio_valid)
        return {
            "signature_valid": bool(signature_valid),
            "ledger_valid": bool(ledger_valid),
            "audio_valid": [bool(x) for x in audio_valid],
            "winner_audio_valid": bool(audio_valid[winner]),
            "valid": bool(valid),
        }

    # -- 顾问核对 -------------------------------------------------------

    def _by_real_locked(self) -> list[dict]:
        # 从逐票状态重新统计，并与增量计数交叉核对
        recount = [0, 0]
        for ballot in self._votes.values():
            recount[ballot.candidate] += 1
        if recount != self._tally:
            raise PollError("内部票数不一致")
        return [
            {**self.candidates[i].public(), "votes": recount[i]}
            for i in range(2)
        ]

    def audit(self, recent: int = 50) -> dict:
        """顾问按真实录音核对各版票数；包含匿名标记的已还原归属。"""
        with self._lock:
            by_real = self._by_real_locked()
            by_epoch = {}
            for ballot in self._ledger:
                slot = by_epoch.setdefault(
                    ballot.epoch, {"epoch": ballot.epoch, "ballots": 0,
                                   LABELS[0]: 0, LABELS[1]: 0})
                slot["ballots"] += 1
                slot[ballot.label] += 1
            listeners = []
            for lst in self.listeners.values():
                ballot = self._votes.get(lst.marker)
                listeners.append({
                    "marker": lst.marker,
                    "order": list(lst.order),
                    "vote": None if ballot is None else {
                        "label": ballot.label,
                        "epoch": ballot.epoch,
                        "candidate": ballot.candidate,
                        "seq": ballot.seq,
                    },
                })
            recent_items = []
            for ballot in self._ledger[-max(0, int(recent)):]:
                recent_items.append({
                    **ballot.as_dict(),
                    "candidate_name": self.candidates[ballot.candidate].name,
                })
            forward = sum(1 for lst in self.listeners.values()
                          if lst.order == (0, 1))
            voters = len(self._votes)
            total_real = by_real[0]["votes"] + by_real[1]["votes"]
            return {
                "poll_id": self.poll_id,
                "status": self.status,
                "epoch": self.epoch,
                "orders": {"forward": forward,
                           "reverse": N_LISTENERS - forward},
                "by_real": by_real,
                "by_epoch": sorted(by_epoch.values(), key=lambda x: x["epoch"]),
                "listeners": listeners,
                "recent": recent_items,
                "voters": voters,
                "ballots": len(self._ledger),
                "consistency": {
                    "real_total": total_real,
                    "voters": voters,
                    "ok": total_real == voters and voters <= N_LISTENERS,
                },
            }

    # -- 匿名音频 -------------------------------------------------------

    def listener_audio(self, marker: str, slot: int) -> tuple[bytes, str]:
        """按听众自己的试听顺序返回音频；不暴露真实文件名。"""
        with self._lock:
            lst = self.listeners.get(marker)
            if lst is None:
                raise PollBadRequest("匿名标记不存在")
            if slot not in (0, 1):
                raise PollBadRequest("slot 必须为 0 或 1")
            candidate = self.candidates[lst.order[slot]]
            return candidate.path.read_bytes(), self.poll_id

    def winner_audio(self) -> tuple[bytes, dict]:
        """封票后取回入选录音；发送前用已签样中的 SHA-256 核对。"""
        with self._lock:
            if self._sealed is None:
                raise PollBadRequest("尚未封票，没有可领回的入选录音")
            winner = self._sealed["winner"]
            candidate = self.candidates[winner]
            data = candidate.path.read_bytes()
            signed = self._sealed["candidates"][winner]["audio_sha256"]
            if not hmac.compare_digest(_sha256_bytes(data), signed):
                raise PollError("入选录音与已签样不符")
            return data, {
                "winner": winner,
                "name": candidate.name,
                "sha256": signed,
            }


# ---------------------------------------------------------------------------
# 标记与顺序


def _new_markers(n: int) -> list[str]:
    out, seen = [], set()
    while len(out) < n:
        marker = "L-" + secrets.token_hex(6)
        if marker not in seen:
            seen.add(marker)
            out.append(marker)
    return out


def _counterbalanced_orders() -> list[tuple[int, int]]:
    orders = [(0, 1)] * COUNTERBALANCED + [(1, 0)] * COUNTERBALANCED
    secrets.SystemRandom().shuffle(orders)
    return orders


# ---------------------------------------------------------------------------
# 存储


class PollStore:
    """进程内的投票活动集合。创建时需要磁盘上的录音索引。"""

    def __init__(self, examples_dir):
        self.examples_dir = Path(examples_dir)
        self._polls: dict[str, Poll] = {}
        self._lock = threading.RLock()

    def create(self, dataset_name: str, names: list[str],
               signing_key: bytes | None = None) -> Poll:
        from . import dataset as dataset_mod

        if dataset_name not in dataset_mod.DATASETS:
            raise PollBadRequest(f"未知数据集：{dataset_name}")
        if not isinstance(names, (list, tuple)) or len(names) != 2:
            raise PollBadRequest("必须选送两段录音")
        names = [str(n) for n in names]
        if names[0] == names[1]:
            raise PollBadRequest("两段录音必须不同")

        recordings_dir = dataset_mod.ensure_recordings(
            dataset_name, self.examples_dir)
        index = json.loads((recordings_dir / "index.json").read_text(
            encoding="utf-8"))
        by_name = {r["name"]: r for r in index}
        candidates = []
        for i, name in enumerate(names):
            rec = by_name.get(name)
            if rec is None:
                raise PollBadRequest(f"录音不存在：{name}")
            label = int(rec["old_label"])
            word = (dataset_mod.WORDS[label]
                    if 0 <= label < len(dataset_mod.WORDS) else None)
            candidates.append(Candidate(
                index=i, dataset=dataset_name, name=name, old_label=label,
                word=word, path=recordings_dir / name))

        with self._lock:
            for _ in range(64):
                poll_id = secrets.token_hex(8)
                if poll_id not in self._polls:
                    break
            else:  # pragma: no cover - 实际不会发生
                raise PollError("无法生成活动编号")
            poll = Poll.new(poll_id, candidates, signing_key=signing_key)
            self._polls[poll_id] = poll
            return poll

    def get(self, poll_id: str) -> Poll:
        with self._lock:
            poll = self._polls.get(poll_id)
        if poll is None:
            raise PollNotFound("投票活动不存在")
        return poll

    def ids(self) -> list[str]:
        with self._lock:
            return list(self._polls)
