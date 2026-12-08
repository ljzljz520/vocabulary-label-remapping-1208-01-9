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
