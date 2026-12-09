"use strict";

const state = {
  lists: {},        // key -> {name, words[]}
  recordings: [],   // {name, old_label, word, audio_url}
  counter: 0,
};

const $ = (sel) => document.querySelector(sel);

function setStatus(msg) { $("#status").textContent = msg; }

async function api(path, body) {
  const opt = body === undefined ? {} : {
    method: "POST",
    headers: {"Content-Type": "application/json"},
    body: JSON.stringify(body),
  };
  const resp = await fetch(path, opt);
  const data = await resp.json();
  if (!resp.ok) throw new Error(data.error || resp.statusText);
  return data;
}

function parseCsv(text) {
  const lines = text.split(/\r?\n/).map((l) => l.trim()).filter(Boolean);
  const words = [];
  for (const [idx, line] of lines.entries()) {
    const cols = line.split(",").map((c) => c.trim());
    if (idx === 0 && /^(label|标签)$/i.test(cols[0])) continue;
    words.push(cols.length > 1 ? cols[1] : cols[0]);
  }
  return words;
}

// ---------- 词表栏 ----------

function addList(key, name, words) {
  state.lists[key] = {name, words};
  renderLists();
  refreshSelects();
  renderRecTable();
}

function renderLists() {
  const cols = $("#list-cols");
  cols.innerHTML = "";
  for (const [key, lst] of Object.entries(state.lists)) {
    const div = document.createElement("div");
    div.className = "list-col";
    const rows = lst.words.map((w, i) =>
      `<tr><td class="num">${i}</td><td>${w}</td></tr>`).join("");
    div.innerHTML = `
      <h3>${lst.name} <span class="badge">${lst.words.length} 词</span></h3>
      <div class="file-load"><input type="file" data-key="${key}" accept=".csv,.txt"></div>
      <div class="scroll"><table><thead><tr><th>标签</th><th>词</th></tr></thead>
      <tbody>${rows}</tbody></table></div>`;
    cols.appendChild(div);
  }
  cols.querySelectorAll("input[type=file]").forEach((inp) => {
    inp.addEventListener("change", async (e) => {
      const file = e.target.files[0];
      if (!file) return;
      const words = parseCsv(await file.text());
      addList(inp.dataset.key, file.name, words);
      setStatus(`已载入 ${file.name}（${words.length} 词）`);
    });
  });
}

function refreshSelects() {
  for (const sel of ["#old-sel", "#new-sel", "#swap-target"]) {
    const el = $(sel);
    const cur = el.value;
    el.innerHTML = Object.keys(state.lists)
      .map((k) => `<option value="${k}">${state.lists[k].name}</option>`).join("");
    if (cur && state.lists[cur]) el.value = cur;
  }
}

function selectedWords(sel) {
  const key = $(sel).value;
  return key ? state.lists[key].words : null;
}

// ---------- 录音表 ----------

function newLabelOf(word) {
  const newWords = selectedWords("#new-sel");
  if (!newWords || word == null) return null;
  const idx = newWords.indexOf(word);
  return idx >= 0 ? idx : null;
}

function renderRecTable() {
  const tbody = $("#rec-table tbody");
  tbody.innerHTML = "";
  for (const rec of state.recordings) {
    const nl = newLabelOf(rec.word);
    const tr = document.createElement("tr");
    if (nl === null) tr.className = "undecided-row";
    tr.innerHTML = `
      <td><button class="play" data-url="${rec.audio_url}">▶</button></td>
      <td class="mono">${rec.name}</td>
      <td class="num">${rec.old_label}</td>
      <td>${rec.word ?? "（越界标签）"}</td>
      <td>${nl === null ? '<span class="tag-tbd">未定</span>' : `<span class="num">${nl}</span>`}</td>`;
    tbody.appendChild(tr);
  }
}

document.addEventListener("click", (e) => {
  if (e.target.classList.contains("play")) {
    document.querySelectorAll("audio").forEach((a) => a.pause());
    new Audio(e.target.dataset.url).play();
  }
});

// ---------- 指标与结果 ----------

function fmt(x, digits = 6) {
  return typeof x === "number" ? x.toFixed(digits) : x;
}

function showMetrics(html) {
  $("#metrics").innerHTML = html;
}

function metricCard(m, title, extra = "") {
  return `<div class="card">
    <h4>${title}</h4>
    <div>损失 ${fmt(m.loss_first)} → ${fmt(m.loss_last)}</div>
    <div>准确率 ${(m.accuracy * 100).toFixed(1)}%（已知词 ${m.n_known} 条）</div>
    <div>特征 ${m.feature_seconds.toFixed(2)}s · 训练 ${m.train_seconds.toFixed(2)}s · 评分 ${m.score_seconds.toFixed(2)}s · 合计 ${m.total_seconds.toFixed(2)}s</div>
    ${extra}
  </div>`;
}

function playBtn(name) {
  return `<button class="play" data-url="/api/audio?set=example30&name=${name}">▶</button>`;
}

function renderCompare(data) {
  const passTag = data.pass
    ? '<span class="tag-ok">全部 < 0.0002 ✓</span>'
    : '<span class="tag-bad">存在超差项 ✗</span>';
  showMetrics(`<div class="cards">
    ${metricCard(data.metrics.single, "单机基准")}
    ${metricCard(data.metrics.dual, "双进程（两席轮换）")}
    <div class="card"><h4>一致性</h4>
      <div>最大逐项差 ${data.max_diff.toExponential(3)}</div>
      <div>${passTag}</div>
      <div>未知词 ${data.unknown.length} 条 → 未定栏</div>
    </div></div>`);

  const kb = $("#known-table tbody");
  kb.innerHTML = "";
  for (const it of data.known) {
    const tr = document.createElement("tr");
    tr.innerHTML = `
      <td>${playBtn(it.name)}</td>
      <td>${it.word}</td>
      <td class="num">${it.old_label} → ${it.new_label}</td>
      <td class="num">${it.pred_label}（${it.pred_prob.toFixed(4)}）</td>
      <td class="num">${it.pred_label_dual}（${it.pred_prob_dual.toFixed(4)}）</td>
      <td class="num">${it.diff.toExponential(2)}</td>
      <td>${it.within_tol ? '<span class="tag-ok">✓</span>' : '<span class="tag-bad">✗</span>'}</td>`;
    kb.appendChild(tr);
  }
  renderUnknown(data.unknown);
}

function renderUnknown(unknown) {
  const ub = $("#unknown-table tbody");
  ub.innerHTML = "";
  for (const u of unknown) {
    const tr = document.createElement("tr");
    tr.innerHTML = `
      <td>${playBtn(u.name)}</td>
      <td class="mono">${u.name}</td>
      <td class="num">${u.old_label}</td>
      <td>${u.word ?? "（越界标签）"}</td>
      <td>新词表中不存在，暂不训练</td>`;
    ub.appendChild(tr);
  }
}

// ---------- 事件 ----------

$("#load-example").addEventListener("click", async () => {
  setStatus("载入示例…");
  const data = await api("/api/example");
  for (const [key, lst] of Object.entries(data.lists)) addList(key, lst.name, lst.words);
  state.recordings = data.recordings;
  $("#old-sel").value = data.defaults.old;
  $("#new-sel").value = data.defaults.new;
  renderRecTable();
  fillPollCandidates();
  setStatus(`示例就绪：三份词表 + ${data.recordings.length} 条旧标签录音`);
});

$("#do-swap").addEventListener("click", async () => {
  const key = $("#swap-target").value;
  if (!key) return setStatus("请先载入词表");
  const i = parseInt($("#swap-i").value, 10);
  const j = parseInt($("#swap-j").value, 10);
  const res = await api("/api/swap", {words: state.lists[key].words, i, j});
  const newKey = `swap${state.counter++}`;
  addList(newKey, `${state.lists[key].name}（互换 ${i}↔${j}）`, res.words);
  $("#new-sel").value = newKey;
  renderRecTable();
  $("#swap-msg").textContent = `已生成新标签集：第 ${i} 行与第 ${j} 行互换`;
});

$("#old-sel").addEventListener("change", renderRecTable);
$("#new-sel").addEventListener("change", renderRecTable);

function currentPair() {
  const oldWords = selectedWords("#old-sel");
  const newWords = selectedWords("#new-sel");
  if (!oldWords || !newWords) throw new Error("请先载入并选择旧/新词表");
  return {old_words: oldWords, new_words: newWords};
}

$("#run-single").addEventListener("click", async () => {
  setStatus("单机更新中…");
  const data = await api("/api/update", {...currentPair(), dataset: "example30", seats: 1});
  showMetrics(`<div class="cards">${metricCard(data.metrics, "单机更新")}</div>`);
  renderUnknown(data.unknown);
  setStatus(`单机更新完成：准确率 ${(data.metrics.accuracy * 100).toFixed(1)}%`);
});

$("#run-dual").addEventListener("click", async () => {
  setStatus("双进程更新中（两个训练席轮换字表）…");
  const data = await api("/api/update", {...currentPair(), dataset: "example30", seats: 2});
  showMetrics(`<div class="cards">${metricCard(data.metrics, "双进程更新")}</div>`);
  renderUnknown(data.unknown);
  setStatus(`双进程更新完成：准确率 ${(data.metrics.accuracy * 100).toFixed(1)}%`);
});

$("#run-compare").addEventListener("click", async () => {
  setStatus("对比训练中（单机 + 双进程）…");
  const data = await api("/api/compare", {...currentPair(), dataset: "example30"});
  renderCompare(data);
  setStatus(`对比完成：最大逐项差 ${data.max_diff.toExponential(3)}，${data.pass ? "通过" : "未通过"}`);
});

$("#run-perf").addEventListener("click", async () => {
  setStatus("性能测试中：600 条一秒样本，双进程更新 + 评分…");
  const t0 = performance.now();
  const data = await api("/api/update", {...currentPair(), dataset: "batch600", seats: 2});
  const wall = (performance.now() - t0) / 1000;
  const m = data.metrics;
  const ok = m.total_seconds < 30;
  showMetrics(`<div class="cards">
    ${metricCard(m, "性能测试（600 条 × 1 秒，双进程）",
      `<div>前端计时 ${wall.toFixed(2)}s</div>`)}
    <div class="card"><h4>30 秒预算</h4>
      <div>服务端合计 ${m.total_seconds.toFixed(2)}s</div>
      <div>${ok ? '<span class="tag-ok">✓ 在 30 秒内完成有效更新和评分</span>'
                : '<span class="tag-bad">✗ 超时</span>'}</div>
    </div></div>`);
  renderUnknown(data.unknown);
  setStatus(`性能测试完成：${m.total_seconds.toFixed(2)}s / 预算 30s`);
});

setStatus("就绪。点击“载入示例词表与录音”开始。");

// =====================================================================
// 公开示范名额：匿名试听与投票
// =====================================================================

const pollState = {
  id: null,
  view: null,       // /api/poll 匿名视图
  audit: null,
  result: null,
};

function fillPollCandidates() {
  const opts = state.recordings.map((r, i) =>
    `<option value="${i}">${r.name}（旧标签 ${r.old_label}${r.word ? " · " + r.word : ""}）</option>`
  ).join("");
  $("#cand-a").innerHTML = opts;
  $("#cand-b").innerHTML = opts;
  if (state.recordings.length > 1) $("#cand-b").value = "1";
}

function pollRecords() {
  const a = state.recordings[parseInt($("#cand-a").value, 10)];
  const b = state.recordings[parseInt($("#cand-b").value, 10)];
  if (!a || !b) throw new Error("请先载入示例录音");
  return [a, b];
}

async function refreshPoll() {
  if (!pollState.id) return;
  pollState.view = await api(`/api/poll?id=${pollState.id}`);
  pollState.audit = await api(`/api/poll/audit?id=${pollState.id}`);
  renderPollState();
  renderPollAudit();
  renderPollListeners();
  if (pollState.view.status === "sealed") {
    pollState.result = await api(`/api/poll/result?id=${pollState.id}`);
    renderPollResult();
  }
}

function renderPollState() {
  const v = pollState.view;
  const sealedTag = v.status === "sealed"
    ? '<span class="tag-ok">已封票 · 已签发</span>'
    : '<span class="tag-tbd">投票中</span>';
  $("#poll-state").innerHTML =
    `活动 ${v.poll_id} · ${sealedTag} · 当前标记版本 ${v.epoch} · ` +
    `已投 ${v.counts.voters}/${v.counts.expected_voters} · 回投/改选累计 ${v.counts.ballots} 票`;
}

function renderPollAudit() {
  const a = pollState.audit;
  const order = a.orders;
  const rows = a.by_real.map((r) => `
    <tr><td>${r.name}</td><td>${r.word ?? "—"}</td><td class="num">${r.old_label}</td>
      <td class="num">${r.votes}</td>
      <td><button class="play" data-url="${r.audio_url}">▶ 核对</button></td></tr>`).join("");
  const cons = a.consistency.ok
    ? '<span class="tag-ok">各版票数与真实录音一致 ✓</span>'
    : '<span class="tag-bad">票数不一致 ✗</span>';
  $("#poll-audit").innerHTML = `<div class="cards">
    <div class="card" style="flex:2;min-width:360px">
      <h4>按真实录音核对票数</h4>
      <table><thead><tr><th>录音</th><th>词</th><th>旧标签</th><th>真实票数</th><th>试听</th></tr></thead>
      <tbody>${rows}</tbody></table>
      <div class="hint">${cons} · 试听顺序：正序 ${order.forward} 人 / 反序 ${order.reverse} 人</div>
    </div>
    <div class="card"><h4>票数口径</h4>
      <div>已投票听众 ${a.voters}（每人只计最后一次）</div>
      <div>累计选票事件 ${a.ballots}</div>
      <div>两版合计 ${a.by_real.reduce((s, r) => s + r.votes, 0)}</div>
      <div>匿名标记版本 ${a.epoch}</div>
    </div></div>`;
}

function renderPollListeners() {
  const v = pollState.view;
  const audit = pollState.audit;
  const byMarker = Object.fromEntries(audit.listeners.map((l) => [l.marker, l]));
  const tbody = $("#poll-listeners tbody");
  tbody.innerHTML = "";
  for (const l of v.listeners) {
    const a = byMarker[l.marker];
    const reverse = a.order[0] === 1;
    const tr = document.createElement("tr");
    tr.innerHTML = `
      <td class="mono">${l.marker}</td>
      <td><button class="play" data-url="${l.first_audio}">▶ ${l.first_label}</button>
          <span class="hint">${reverse ? "反序" : "正序"}</span></td>
      <td><button class="play" data-url="${l.second_audio}">▶ ${l.second_label}</button></td>
      <td>
        <button class="vote" data-marker="${l.marker}" data-label="${l.first_label}">${l.first_label}</button>
        <button class="vote" data-marker="${l.marker}" data-label="${l.second_label}">${l.second_label}</button>
      </td>
      <td class="vote-now mono" data-marker="${l.marker}">${l.vote ? l.vote.label : "—"}</td>
      <td class="receipt mono" data-marker="${l.marker}">${l.vote
        ? `#${l.vote.seq}${l.vote.cast_label !== l.vote.label
            ? " · 原投" + l.vote.cast_label : ""}`
        : "—"}</td>`;
    tbody.appendChild(tr);
  }
}

function renderPollResult() {
  const r = pollState.result;
  const s = r.sealed;
  const vfy = r.verify;
  const ok = vfy.valid ? '<span class="tag-ok">验签通过 ✓</span>'
                       : '<span class="tag-bad">验签失败 ✗</span>';
  const tally = s.tally.map((t, i) => `
    <div>${i === s.winner ? "★ " : ""}${t.name}：${t.votes} 票${i === s.winner ? "（入选）" : ""}</div>`).join("");
  $("#poll-result").innerHTML = `<div class="cards">
    <div class="card" style="flex:2;min-width:360px">
      <h4>已签样 ${ok}</h4>
      <div>入选录音：<span class="mono">${s.candidates[s.winner].name}</span>
        （${s.candidates[s.winner].word ?? "—"}）</div>
      ${tally}
      ${s.tie ? `<div class="tag-tbd">平票，按候选序（较小下标）裁决</div>` : ""}
      <div class="hint">封票时刻 ${new Date(s.sealed_at * 1000).toLocaleString()}</div>
      <div>录音指纹：<span class="mono">${s.candidates[s.winner].audio_sha256.slice(0, 16)}…</span></div>
      <div>签名（${s.signature_alg}）：<span class="mono">${s.signature.slice(0, 24)}…</span></div>
      <div class="toolbar">
        <button class="play" data-url="${r.winner_audio_url}">▶ 领回入选录音</button>
        <a href="${r.winner_download_url}" download>下载 WAV</a>
      </div>
    </div>
    <div class="card"><h4>验签明细</h4>
      <div>签榜签名 ${vfy.signature_valid ? "✓" : "✗"}</div>
      <div>封票账本未变 ${vfy.ledger_valid ? "✓" : "✗"}</div>
      <div>两段录音指纹 ${vfy.audio_valid.every(Boolean) ? "✓" : "✗"}</div>
      <div>入选录音指纹 ${vfy.winner_audio_valid ? "✓" : "✗"}</div>
    </div></div>`;
}

$("#create-poll").addEventListener("click", async () => {
  try {
    const [a, b] = pollRecords();
    setStatus("创建匿名投票…");
    const data = await api("/api/poll/create", {
      dataset: $("#poll-dataset").value,
      names: [a.name, b.name],
    });
    pollState.id = data.poll_id;
    pollState.result = null;
    $("#poll-msg").textContent = `已创建 ${data.poll_id}：40 名听众匿名标记已就绪`;
    $("#poll-result").innerHTML = "";
    await refreshPoll();
    setStatus(`匿名投票 ${data.poll_id} 已开启`);
  } catch (e) {
    $("#poll-msg").textContent = e.message;
    setStatus(`创建失败：${e.message}`);
  }
});

$("#poll-refresh").addEventListener("click", async () => {
  if (!pollState.id) return setStatus("请先创建匿名投票");
  await refreshPoll();
  setStatus("已刷新顾问台");
});

$("#poll-exchange").addEventListener("click", async () => {
  if (!pollState.id) return setStatus("请先创建匿名投票");
  try {
    const data = await api("/api/poll/exchange", {poll_id: pollState.id});
    await refreshPoll();
    setStatus(`已交换匿名标记（版本 ${data.epoch}）；既往真实票数保持不变`);
  } catch (e) {
    setStatus(`交换失败：${e.message}`);
  }
});

$("#poll-seal").addEventListener("click", async () => {
  if (!pollState.id) return setStatus("请先创建匿名投票");
  try {
    pollState.result = await api("/api/poll/seal", {poll_id: pollState.id});
    await refreshPoll();
    renderPollResult();
    setStatus(`已封票并签发：入选 ${pollState.result.sealed.candidates[pollState.result.sealed.winner].name}`);
  } catch (e) {
    setStatus(`封票失败：${e.message}`);
  }
});

document.addEventListener("click", async (e) => {
  if (!e.target.classList.contains("vote")) return;
  const marker = e.target.dataset.marker;
  const label = e.target.dataset.label;
  const cell = document.querySelector(`.vote-now[data-marker="${marker}"]`);
  const rcell = document.querySelector(`.receipt[data-marker="${marker}"]`);
  try {
    const t0 = performance.now();
    const r = await api("/api/poll/vote", {
      poll_id: pollState.id, marker, label,
    });
    const ms = performance.now() - t0;
    if (cell) cell.textContent = label;
    if (rcell) rcell.textContent = `#${r.seq} · ${r.receipt_sha256.slice(0, 8)} · ${ms.toFixed(0)}ms`;
    await refreshPoll();
  } catch (err) {
    setStatus(`投票失败：${err.message}`);
  }
});

// ---------- 回执压测：每秒 20 人回投/改票，P95 ≤ 90ms ----------

async function stressVote(pollId, marker, label, out) {
  const t0 = performance.now();
  try {
    const r = await api("/api/poll/vote", {poll_id: pollId, marker, label});
    out.push({ms: performance.now() - t0, ok: true, sha: r.receipt_sha256});
  } catch (e) {
    out.push({ms: performance.now() - t0, ok: false, err: e.message});
  }
}

function p95of(samples) {
  if (!samples.length) return 0;
  const s = [...samples].sort((a, b) => a - b);
  return s[Math.min(s.length - 1, Math.floor(0.95 * s.length))];
}

$("#run-stress").addEventListener("click", async () => {
  if (!pollState.id) return setStatus("请先创建匿名投票");
  if (pollState.view && pollState.view.status === "sealed") {
    return setStatus("已封票，不能再压测回投");
  }
  const seconds = Math.max(1, parseInt($("#stress-seconds").value, 10) || 10);
  const rate = Math.max(1, parseInt($("#stress-rate").value, 10) || 20);
  const markers = pollState.view.listeners.map((l) => l.marker);
  const labels = pollState.view.labels;
  setStatus(`压测中：${rate} 人/秒 × ${seconds}s…`);
  $("#stress-result").innerHTML = "";
  const samples = [];
  const started = performance.now();
  let round = 0;
  for (let sec = 0; sec < seconds; sec++) {
    const target = started + (sec + 1) * 1000;
    const batch = [];
    for (let k = 0; k < rate; k++) {
      const marker = markers[(sec * rate + k) % markers.length];
      const label = labels[(round + k) % 2];
      batch.push(stressVote(pollState.id, marker, label, samples));
    }
    await Promise.all(batch);
    round++;
    const wait = target - performance.now();
    if (wait > 0) await new Promise((res) => setTimeout(res, wait));
  }
  const oks = samples.filter((s) => s.ok);
  const ms = oks.map((s) => s.ms);
  const sorted = [...ms].sort((a, b) => a - b);
  const p50 = sorted.length ? sorted[Math.floor(0.5 * sorted.length)] : 0;
  const p95 = p95of(ms);
  const max = ms.length ? sorted[sorted.length - 1] : 0;
  const avg = ms.length ? ms.reduce((a, b) => a + b, 0) / ms.length : 0;
  const ok = oks.length === samples.length && p95 <= 90;
  $("#stress-result").innerHTML = `<div class="cards">
    <div class="card"><h4>回执延迟（${samples.length} 次）</h4>
      <div>平均 ${avg.toFixed(1)}ms · P50 ${p50.toFixed(1)}ms · P95 ${p95.toFixed(1)}ms · 最大 ${max.toFixed(1)}ms</div>
      <div>成功回执 ${oks.length}/${samples.length}</div>
      <div>${ok ? '<span class="tag-ok">P95 ≤ 90ms ✓</span>' : '<span class="tag-bad">未达标 ✗</span>'}</div>
    </div>
    <div class="card"><h4>十分钟外推</h4>
      <div>本段 ${seconds}s × ${rate}/s = ${samples.length} 次投票</div>
      <div>十分钟需 12,000 次；按此速率预计 P95 ${p95.toFixed(1)}ms</div>
    </div></div>`;
  await refreshPoll();
  setStatus(`压测完成：P95 ${p95.toFixed(1)}ms（阈值 90ms），${ok ? "达标" : "未达标"}`);
});

