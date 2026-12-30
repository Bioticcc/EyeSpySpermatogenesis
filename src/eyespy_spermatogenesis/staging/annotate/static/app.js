"use strict";
// Annotation page. Every label is POSTed (and committed) immediately; failed
// saves wait in an outbox and are retried, so nothing is lost if the server
// hiccups.

const $ = (id) => document.getElementById(id);
const el = (tag, props = {}, ...kids) => {
  const n = document.createElement(tag);
  for (const [k, v] of Object.entries(props)) {
    if (k === "text") n.textContent = v;
    else if (k === "class") n.className = v;
    else if (k.startsWith("on")) n.addEventListener(k.slice(2), v);
    else n.setAttribute(k, v);
  }
  for (const k of kids) n.append(k);
  return n;
};
const store = {
  get(k) { try { return JSON.parse(sessionStorage.getItem(k)); } catch { return null; } },
  set(k, v) { try { sessionStorage.setItem(k, JSON.stringify(v)); } catch { /* ignore */ } },
  del(k) { try { sessionStorage.removeItem(k); } catch { /* ignore */ } },
};

const S = {
  cfg: null, tubules: [], byId: new Map(), labels: new Map(), session: null,
  queue: [], qi: -1, current: null, fixing: false, outline: true,
  view: { s: 1, x: 0, y: 0 }, outbox: [], lastSaved: null,
  run: null, preds: new Map(), paperStage: new Map(), blind: false,
  draft: new Map(), // guest mode: tubule -> { value, run }, kept only in this tab
};
const guest = () => !!(S.session && S.session.guest);
// Phone layout (mobile.css): the same media query as its <link> in index.html.
const PHONE = matchMedia((document.querySelector('link[href="/static/mobile.css"]') || {}).media || "(max-width: 760px)");

// ---------- API ----------
async function api(path, body) {
  const opt = body === undefined ? {} : {
    method: "POST", body: JSON.stringify(body),
    headers: { "Content-Type": "application/json", "X-Token": window.TOKEN },
  };
  const r = await fetch(path, opt);
  const data = await r.json().catch(() => ({}));
  if (!r.ok) { const e = new Error(data.error || r.statusText); e.status = r.status; e.data = data; throw e; }
  return data;
}

function toast(msg, bad = false, ms = 4500) {
  const t = $("toast");
  t.textContent = msg; t.className = "toast" + (bad ? " bad" : ""); t.hidden = false;
  clearTimeout(toast.h); toast.h = setTimeout(() => (t.hidden = true), ms);
}

function setSaveState() {
  const s = $("save-state");
  if (guest()) {
    s.className = "save-state bad";
    s.textContent = `Guest: ${S.draft.size} label(s), NOT saved`;
    $("guest-count").textContent = S.draft.size ? ` You have ${S.draft.size} unsaved label(s).` : "";
    return;
  }
  if (S.outbox.length) {
    s.className = "save-state bad";
    s.textContent = `⚠ ${S.outbox.length} label(s) not saved yet, retrying…`;
  } else {
    s.className = "save-state";
    s.textContent = S.lastSaved ? `✓ All saved · ${S.lastSaved}` : "";
  }
}

// One flush at a time: two loops would both send outbox[0] and the second
// shift() would drop a label that was never sent.
function flushOutbox() {
  if (!S.flushing) S.flushing = flushLoop().finally(() => { S.flushing = null; });
  return S.flushing;
}

async function flushLoop() {
  while (S.outbox.length && S.session) {
    const job = S.outbox[0];
    try {
      await api(job.path, job.body);
      S.outbox.shift();
      S.lastSaved = new Date().toLocaleTimeString();
    } catch (e) {
      // Session ended (an update logged everyone out): keep the labels; they
      // are sent again once the same person logs back in (startSession).
      if (e.status === 401) {
        const who = S.session.name;
        if (!S.updating) toast(`Your session ended. Log in again as ${who}: ${S.outbox.length} label(s) are kept and saved then.`, true, 12000);
        showLogin();
        break;
      }
      // Stale token (the page was restarted): fetch the current one and retry.
      // Never drop the label; if that fails it stays queued and is retried.
      if (e.status === 403) { if (await refreshToken()) continue; break; }
      if (e.status && e.status >= 400 && e.status < 500) { S.outbox.shift(); toast("Not saved: " + e.message, true); continue; }
      break; // network/server problem: keep and retry later
    }
  }
  setSaveState();
}
setInterval(flushOutbox, 5000);
// Queued labels live only in this tab: warn before it is closed or reloaded.
window.addEventListener("beforeunload", (ev) => { if (S.outbox.length) { ev.preventDefault(); ev.returnValue = ""; } });

async function refreshToken() {
  try {
    const { token } = await api("/api/token");
    if (!token || token === window.TOKEN) return false;
    window.TOKEN = token;
    return true;
  } catch { return false; }
}

function send(path, body) {
  if (guest()) {
    // Guest mode: nothing goes to the server. Labels stay in this tab and are
    // saved only if the guest chooses to, under a name, when logging out.
    if (path === "/api/label") {
      if (body.value === null) S.draft.delete(body.tubule_id);
      else S.draft.set(body.tubule_id, { value: body.value, run: body.run });
    }
    setSaveState();
    return;
  }
  S.outbox.push({ path, body, who: S.session.name });
  setSaveState();
  flushOutbox();
}

// ---------- data ----------
async function loadLabels() {
  if (!S.session) return;
  const sid = guest() ? "" : "&session=" + encodeURIComponent(S.session.id);
  const rows = await api("/api/labels?mode=" + S.session.mode + sid); // anonymous: only "mine" is marked
  // keep optimistic local values for jobs still in the outbox
  const pending = new Set(S.outbox.map((j) => j.body.tubule_id));
  const next = new Map();
  for (const r of rows) {
    if (pending.has(r.tubule_id)) continue;
    if (!next.has(r.tubule_id)) next.set(r.tubule_id, []);
    next.get(r.tubule_id).push(r);
  }
  for (const tid of pending) next.set(tid, S.labels.get(tid) || []);
  S.labels = next;
  if (guest()) for (const [tid, d] of S.draft) localSet(tid, "web", d.value, d.run ? { run: d.run } : undefined);
}
// Presence, new code and coming updates (decision 028). Pings tell the server
// who has the page open; a different build means new code is live. Before an
// update the server sends a countdown ("warning"), then "closing": this page
// then saves its queued labels, logs out and reloads once the update is in.
const sleep = (ms) => new Promise((ok) => setTimeout(ok, ms));
async function ping() {
  let next = 20000;
  try {
    const q = S.session && !guest() ? "?session=" + encodeURIComponent(S.session.id) : "";
    const { build, update } = await api("/api/ping" + q);
    const changed = build && window.BUILD && build !== window.BUILD;
    if (update) next = 5000;
    if (S.updating) {
      // Notice gone = the apply step finished (new code, or old code again
      // if the update failed); either way this tab was logged out.
      if (!update) return updateDone();
      next = 5000;
    } else if (update && (update.phase === "closing" || update.seconds_left <= 0)) {
      closeForUpdate();
    } else if (update) {
      showUpdateWarning(update.seconds_left);
    } else {
      $("update-bar").hidden = true;
      if (changed) $("update-note").hidden = false;
    }
  } catch { if (S.updating) next = 5000; /* offline: the save indicator says so */ }
  setTimeout(ping, next);
}
setTimeout(ping, 20000);

function showUpdateWarning(seconds) {
  const m = Math.floor(seconds / 60), sec = seconds % 60;
  const left = m ? `${m} min${sec >= 30 ? " 30 s" : ""}` : `${Math.max(sec, 5)} s`;
  const at = new Date(Date.now() + seconds * 1000).toLocaleTimeString([], { hour: "numeric", minute: "2-digit" });
  $("update-bar").textContent = `The page is being updated at ${at} (in about ${left}). You will be logged out then. Your labels are saved as you go; log back in after a few minutes.`;
  $("update-bar").hidden = false;
}

function updateOverlay(title, text) {
  $("update-overlay-title").textContent = title;
  $("update-overlay-text").textContent = text;
  $("update-overlay").hidden = false;
}

async function closeForUpdate() {
  if (S.updating) return;
  S.updating = true;
  $("update-bar").hidden = true;
  updateOverlay("Updating the page", "Saving your labels and logging you out…");
  for (let i = 0; i < 8 && S.outbox.length && S.session; i++) {
    await flushOutbox();
    if (S.outbox.length) await sleep(4000);
  }
  const guestLabels = guest() ? S.draft.size : 0;
  if (guest()) { S.draft = new Map(); S.session = null; }
  if (S.session && !S.outbox.length) {
    try { await api("/api/logout", { session_id: S.session.id }); } catch { /* the server ends it */ }
    S.session = null; store.del("session");
  }
  if (guestLabels) {
    updateOverlay("Updating the page", `You were browsing as a guest, so your ${guestLabels} label(s) were not saved. This page reloads by itself when the update is done.`);
    return;
  }
  if (S.outbox.length) {
    updateOverlay("Updating the page", `${S.outbox.length} label(s) could not be saved yet. Keep this tab open: when the update is done you will be asked to log in again, and they are saved then.`);
  } else {
    updateOverlay("Updating the page", "All your labels are saved and you are logged out. This page reloads by itself when the update is done, usually within a few minutes.");
  }
}

function updateDone() {
  if (!S.outbox.length) { store.set("updated", true); location.reload(); return; }
  // Labels still queued: a reload would lose them. Log in again to save them.
  S.updating = false;
  $("update-overlay").hidden = true;
  showLogin();
  toast(`The page was updated. Log in again as ${S.outbox[0].who} to save ${S.outbox.length} label(s).`, true, 15000);
  setTimeout(ping, 5000);
}

// While the page closes for an update nothing new may be labelled.
window.addEventListener("keydown", (e) => { if (S.updating) { e.stopImmediatePropagation(); e.preventDefault(); } }, true);
$("update-reload").addEventListener("click", () => {
  if (S.outbox.length) { toast(`Waiting for ${S.outbox.length} label(s) to save first.`, true); flushOutbox(); return; }
  location.reload();
});

setInterval(async () => {
  try { await loadLabels(); if (!$("view-annotate").hidden) { renderSide(); if (seg()) repaintSeg(); } } catch { /* retry later */ }
}, 20000);

const labelsOf = (tid) => S.labels.get(tid) || [];
// Labels are anonymous (decision 030): the server marks only the caller's own ("mine").
const mineOf = (tid) => labelsOf(tid).find((l) => l.origin === "web" && l.mine);
const paperOf = (tid) => labelsOf(tid).find((l) => l.origin === "paper");
const othersOf = (tid) => labelsOf(tid).filter((l) => !(l.origin === "web" && l.mine));
// Decision 031: the server withholds other people's on-screen stages and says only
// that a label exists ("hidden"), never who gave it.
const isGrading = (sourceName) => (S.cfg.grading_sections || []).includes(sourceName);
// Wild-type (naive, non-synchronized) sections: "WT_..." files and the #66 Naive pair.
const isWildType = (sourceName) => /^WT[_ -]|naive/i.test(sourceName);
const hasLabel = (l) => !!(l.value || l.hidden);
// How many people have staged a tubule; paper plus on-screen by one person counts once.
const peopleOn = (tid) => labelsOf(tid).filter((l) => hasLabel(l) && !l.repeat).length;
// Paper readings show only while checking them, so they don't sway anyone's own stage.
const paperListOpen = () => $("f-queue").value === "paper_check";
const staging = () => S.session && S.session.mode === "staging";
const review = () => S.session && S.session.mode === "model_review";
const seg = () => S.session && S.session.mode === "segmentation";
const choices = () => (staging() || review() ? S.cfg.stages : S.cfg.verdicts);
const nameOf = (v) => (choices().find((c) => c[0] === v) || [v, v ?? "—"])[1];

// Set this person's own web label, or (origin "paper") the tubule's paper label.
function localSet(tid, origin, value, detail) {
  const same = (l) => l.origin === origin && (origin === "paper" || l.mine);
  const arr = labelsOf(tid).filter((l) => !same(l));
  if (value !== undefined) {
    const prev = labelsOf(tid).find(same);
    arr.unshift({ tubule_id: tid, mode: S.session.mode, origin, value, mine: origin === "web",
      detail: { ...(prev ? prev.detail : {}), ...(detail || {}) } });
  }
  S.labels.set(tid, arr);
}

async function loadReview() {
  S.run = (S.cfg.review_runs || [])[0] || null;
  S.preds = new Map();
  S.paperStage = new Map();
  S.blind = !!store.get("blind");
  if (!S.run) { toast("No model review has been set up yet.", true, 8000); return; }
  for (const p of await api("/api/predictions?run=" + encodeURIComponent(S.run))) {
    const r = S.preds.get(p.tubule_id) || { ord: p.ord };
    r[p.slot] = { model: p.model, value: p.value };
    S.preds.set(p.tubule_id, r);
  }
  for (const l of await api("/api/labels?mode=staging")) if (l.origin === "paper" && l.value) S.paperStage.set(l.tubule_id, l.value);
}

// ---------- queue ----------
const QUEUES = {
  staging: [
    ["mine", "Not staged by me"],
    ["unlabelled", "No stage from anyone yet"],
    ["paper_check", "Paper readings to check"],
    ["all", "All accepted tubules"],
  ],
  model_review: [
    ["mine", "Not answered by me"],
    ["all", "All tubules in this review"],
  ],
  segmentation: [
    ["mine", "Not reviewed by me"],
    ["rec", "Accepted only"],
    ["flagged", "Flagged only"],
    ["all", "All candidates"],
  ],
};

function inPool(t) {
  if (review()) return S.preds.has(t.tubule_id);
  return staging() ? t.recommended === 1 : true;
}

function matches(t) {
  const q = $("f-queue").value, src = $("f-source").value;
  if (!inPool(t) || (src !== "all" && t.source_folder !== src)) return false;
  const labs = labelsOf(t.tubule_id);
  if (q === "mine") return !mineOf(t.tubule_id);
  if (q === "unlabelled") return !labs.some(hasLabel);
  if (q === "paper_check") { const p = paperOf(t.tubule_id); return !!(p && p.detail.needs_check); }
  if (q === "rec") return t.recommended === 1;
  if (q === "flagged") return t.recommended === 0;
  return true;
}

function buildQueue(keepCurrent = false) {
  const cur = S.current;
  const list = S.tubules.filter(matches);
  if (review()) {
    // review order is fixed (shuffled when the review run was made)
    const done = (t) => (mineOf(t.tubule_id) ? 1 : 0);
    const ord = (t) => S.preds.get(t.tubule_id).ord;
    list.sort((a, b) => ($("f-queue").value === "mine" ? done(a) - done(b) : 0) || ord(a) - ord(b));
  } else if ($("f-queue").value === "mine") {
    // coverage first: tubules nobody has labelled yet, then the rest
    const done = (t) => (labelsOf(t.tubule_id).some(hasLabel) ? 1 : 0);
    list.sort((a, b) => done(a) - done(b) || a.seq - b.seq);
  }
  S.queue = list.map((t) => t.tubule_id);
  S.qi = keepCurrent && cur ? S.queue.indexOf(cur) : -1;
  store.set("filters", { source: $("f-source").value, queue: $("f-queue").value });
  if (seg() && !SEG.single) { renderSegGrid(); if (S.queue.length) segSelect(Math.max(0, S.qi), false); return; }
  if (!keepCurrent || S.qi < 0) advance(1);
  else show(cur);
}

function advance(dir) {
  // forward: next queue entry that still matches; back: simply the previous one
  if (dir < 0) {
    if (S.qi > 0) { S.qi -= 1; show(S.queue[S.qi]); }
    return;
  }
  for (let i = S.qi + 1; i < S.queue.length; i++) {
    if (matches(S.byId.get(S.queue[i]))) { S.qi = i; return show(S.queue[i]); }
  }
  for (let i = 0; i <= S.qi && i < S.queue.length; i++) {
    if (matches(S.byId.get(S.queue[i])) && S.queue[i] !== S.current) { S.qi = i; return show(S.queue[i]); }
  }
  S.qi = S.queue.length;
  show(null);
}

// ---------- rendering ----------
function show(tid) {
  S.current = tid; S.fixing = false;
  resetView();
  $("empty").hidden = !!tid;
  if (!tid) {
    $("img").removeAttribute("src"); $("outline").removeAttribute("src");
    $("empty").textContent = "Nothing left in this list. Choose another section or list, or log out.";
    $("position").textContent = "";
    renderSide();
    return;
  }
  const t = S.byId.get(tid);
  $("img").src = "/ws/" + t.image;
  $("outline").src = "/ws/" + t.outline;
  preload();
  const remaining = S.queue.filter((q) => matches(S.byId.get(q))).length;
  $("position").textContent = `${S.qi + 1} / ${S.queue.length} · ${remaining} left in this list`;
  renderSide();
}

function preload() {
  for (let i = S.qi + 1, n = 0; i < S.queue.length && n < 3; i++, n++) {
    const t = S.byId.get(S.queue[i]);
    new Image().src = "/ws/" + t.image;
  }
}

function renderSide() {
  const tid = S.current;
  const t = tid && S.byId.get(tid);
  $("meta-title").textContent = t ? `Tubule #${t.label}` : "Tubule";
  $("meta").innerHTML = "";
  $("others").innerHTML = "";
  $("paper").hidden = true;
  $("paper-fixing").hidden = true;
  $("review").hidden = !review() || !t;
  if (!t) { $("mine").textContent = "—"; markKeys(null); return; }
  $("meta").append(
    el("div", {}, el("b", { text: t.source_name })),
    el("div", { text: t.recommended ? "Accepted crop" : "Flagged: " + (t.flags || "—").replaceAll(";", ", ") }),
  );
  if (isGrading(t.source_name)) $("meta").append(el("div", { text: "Priority scoring sample" }));
  if (t.display_scale < 1) $("meta").append(el("div", { text: `Shown at ${Math.round(t.display_scale * 100)}% (large crop)` }));
  const mine = mineOf(tid);
  $("mine").textContent = mine ? nameOf(mine.value) : "—";
  // Staging shows nothing about other people (decision 031).
  const quiet = staging();
  const others = quiet || (review() && !mine) ? [] : othersOf(tid).filter((l) => l.origin === "web" && !l.hidden);
  if (review() && !mine) $("others").append(el("div", { class: "none", text: "Other reviewers' answers appear after yours." }));
  else if (!quiet && !others.length) $("others").append(el("div", { class: "none", text: "No one else has labelled this yet." }));
  for (const o of others) {
    const cls = !mine ? "other" : o.value === mine.value ? "other agree" : "other disagree";
    $("others").append(el("div", { class: cls }, el("span", { text: review() ? "Another reviewer" : "Another annotator" }), el("b", { text: nameOf(o.value) })));
  }
  if (review()) renderReview(tid, mine);
  const p = staging() && paperOf(tid);
  if (p && !p.hidden && paperListOpen()) {
    $("paper").hidden = false;
    $("paper").classList.toggle("needs-check", !!p.detail.needs_check);
    $("paper-who").textContent = "";
    const snips = $("paper-snips");
    snips.innerHTML = "";
    for (const sn of p.detail.snippets || []) snips.append(el("img", { src: "/ws/" + sn, alt: "Handwritten mark" }));
    const reads = (p.detail.stage_reads || []).map((r) => (r ? nameOf(r) : "?"));
    $("paper-read").textContent = p.value ? nameOf(p.value) : reads.length > 1 ? reads.join(" + ") : "Unreadable";
    const notes = [];
    if (p.detail.transcription_checked) notes.push("Reading checked by a person");
    const reader = /^Claude/.test(p.detail.transcribed_by || "") ? "Claude's reading of the photo" : "Machine reading";
    if (!p.detail.transcription_checked && p.detail.needs_check) notes.push(reader + ", please check: " + (p.detail.read_flags || []).map(flagText).join("; "));
    else if (!p.detail.transcription_checked) notes.push(reader + " of the handwriting (not yet checked by a person)");
    $("paper-flags").textContent = notes.join(" · ");
    $("paper-flags").style.color = p.detail.needs_check ? "" : "var(--muted)";
    $("paper-ok").disabled = !p.value;
  }
  markKeys(mine ? mine.value : null);
}

function renderReview(tid, mine) {
  const pr = S.preds.get(tid) || {};
  $("review-run").textContent = "· " + (S.run || "");
  const hide = S.blind && !mine;
  for (const [id, v] of [["rv-paper", S.paperStage.get(tid)], ["rv-a", (pr.A || {}).value], ["rv-b", (pr.B || {}).value]]) {
    const e = $(id);
    e.textContent = hide ? "hidden" : v ? nameOf(v) : "—";
    e.className = hide ? "hid" : mine && v ? (v === mine.value ? "ok" : "no") : "";
  }
  $("rv-blind").checked = S.blind;
}

const FLAG_TEXT = {
  uncircled: "numeral had no circle",
  marks_disagree_or_unreadable: "this crop has marks with different stages (likely two tubules)",
  several_marks_same_stage: "this crop has 2+ marks with the same stage",
  bar_under_x_not_found: "XI or XII unsure",
  "3_bars_under_x": "XI or XII unsure",
  x_borderline_height: "X unsure",
  wide_ink_maybe_note_attached: "extra ink beside the numeral",
  annotator_note_nearby_eg_question_mark: "note (e.g. ?) beside the mark",
  unreadable_needs_transcription: "could not be read",
  extra_red_ink_beside_numeral_check_meaning: "extra red ink beside the numeral (dot, symbol or crossed-out note)",
  not_a_stage_numeral: "the mark is a symbol (e.g. germ-cell depletion, transition region), not a stage",
  annotator_note_nearby: "note beside the mark",
  uncircled_mark_transferred_needs_check: "numeral had no circle",
};
function flagText(f) {
  if (FLAG_TEXT[f]) return FLAG_TEXT[f];
  if (/^bar_peaks_/.test(f)) return "I or II–III unsure";
  return f.replaceAll("_", " ");
}

function markKeys(value) {
  for (const b of $("keys").querySelectorAll(".keybtn")) b.classList.toggle("selected", b.dataset.value === value);
}

function buildKeys() {
  const k = $("keys");
  k.innerHTML = "";
  k.className = staging() || review() ? "keys" : "keys verdicts";
  for (const [value, label, key] of choices()) {
    const wide = value === "cant_stage";
    const keyText = value === "II-III" ? "2 / 3" : key === "b" ? "B" : key;
    k.append(el("button", { class: "keybtn" + (wide ? " wide" : ""), "data-value": value, title: `Key ${keyText}`,
      onclick: () => choose(value) }, el("strong", { text: label }), el("kbd", { text: keyText })));
  }
}

// ---------- actions ----------
function choose(value) {
  const tid = S.current;
  if (!tid) return;
  if (S.fixing) return fixTranscription(value);
  localSet(tid, "web", value, review() ? { run: S.run } : undefined);
  send("/api/label", { session_id: S.session.id, tubule_id: tid, value, ...(review() ? { run: S.run } : {}) });
  renderSide();
  if (!(review() && S.blind)) setTimeout(() => advance(1), review() ? 600 : 140);
}

function clearMine() {
  const tid = S.current;
  if (!tid || !mineOf(tid)) return;
  localSet(tid, "web", undefined);
  send("/api/label", { session_id: S.session.id, tubule_id: tid, value: null });
  renderSide();
}

function confirmTranscription() {
  const tid = S.current, p = tid && paperOf(tid);
  if (!p || !p.value) return;
  fixTranscription(p.value);
}

function fixTranscription(value) {
  const tid = S.current, p = paperOf(tid);
  S.fixing = false;
  if (guest()) { renderSide(); toast("Correcting paper readings needs an annotator login, not guest mode.", true); return; }
  if (!p || value === "cant_stage") { renderSide(); return; }
  localSet(tid, "paper", value, { transcription_checked: true, needs_check: false });
  send("/api/transcription", { session_id: S.session.id, tubule_id: tid, value });
  renderSide();
  toast(`Paper reading saved as ${nameOf(value)}. Now give your own stage.`, false, 2500);
}

// ---------- zoom / pan ----------
function applyView() {
  const v = S.view;
  $("stage-img").style.transform = `translate(${v.x}px, ${v.y}px) scale(${v.s})`;
}
function resetView() { S.view = { s: 1, x: 0, y: 0 }; applyView(); }
(() => {
  const vw = $("viewer");
  vw.addEventListener("wheel", (e) => {
    e.preventDefault();
    const r = vw.getBoundingClientRect(), v = S.view;
    const f = Math.exp(-e.deltaY * 0.0015), s = Math.min(8, Math.max(1, v.s * f));
    const px = e.clientX - r.left, py = e.clientY - r.top;
    v.x = px - ((px - v.x) * s) / v.s; v.y = py - ((py - v.y) * s) / v.s; v.s = s;
    if (s === 1) { v.x = 0; v.y = 0; }
    applyView();
  }, { passive: false });
  let drag = null;
  vw.addEventListener("mousedown", (e) => { drag = { x: e.clientX - S.view.x, y: e.clientY - S.view.y }; vw.classList.add("dragging"); });
  window.addEventListener("mousemove", (e) => { if (drag) { S.view.x = e.clientX - drag.x; S.view.y = e.clientY - drag.y; applyView(); } });
  window.addEventListener("mouseup", () => { drag = null; vw.classList.remove("dragging"); });
  vw.addEventListener("dblclick", () => { if (!fromTouch(vw)) resetView(); });
  touchViewer(vw, () => S.view, applyView, resetView, () => setOutline(!S.outline));
})();

function setOutline(on) {
  S.outline = on;
  $("viewer").classList.toggle("no-outline", !on);
  syncOutlineButton($("viewer"));
}

// ---------- touch: phones and tablets (2026-12-28) ----------
// One finger pans, two fingers pinch-zoom, a double tap zooms in (or back out).
// The + − ⟲ buttons (phones only) do the same with single taps. Mouse input
// keeps the wheel and drag above: these handlers react to touch only.
const fromTouch = (vw) => Date.now() - (vw.touchAt || 0) < 1000;
function zoomAt(vw, v, s, px, py) {
  s = Math.min(8, Math.max(1, s));
  v.x = px - ((px - v.x) * s) / v.s; v.y = py - ((py - v.y) * s) / v.s; v.s = s;
  if (s === 1) { v.x = 0; v.y = 0; }
}
function syncOutlineButton(vw) {
  const b = vw.querySelector('.zoom-btn[data-zoom="outline"]');
  if (b) b.setAttribute("aria-pressed", String(!vw.classList.contains("no-outline")));
}
function touchViewer(vw, get, apply, reset, toggleOutline) {
  const pts = new Map();
  let g = null, moved = false, lastTap = null;
  const local = (x, y) => { const r = vw.getBoundingClientRect(); return { x: x - r.left, y: y - r.top }; };
  const begin = () => {
    const v = get(), ps = [...pts.values()];
    if (ps.length === 1) g = { n: 1, p0: ps[0], x0: v.x, y0: v.y };
    else if (ps.length >= 2) {
      const [a, b] = ps;
      g = { n: 2, d0: Math.hypot(a.x - b.x, a.y - b.y) || 1, m0: local((a.x + b.x) / 2, (a.y + b.y) / 2), s0: v.s, x0: v.x, y0: v.y };
    } else g = null;
  };
  vw.addEventListener("pointerdown", (e) => {
    if (e.pointerType !== "touch") return;
    vw.touchAt = Date.now();
    if (e.target.closest("button")) return;
    e.preventDefault(); // no emulated mouse drag
    vw.setPointerCapture(e.pointerId);
    if (!pts.size) moved = false;
    pts.set(e.pointerId, { x: e.clientX, y: e.clientY });
    begin();
  });
  vw.addEventListener("pointermove", (e) => {
    if (!pts.has(e.pointerId) || !g) return;
    pts.set(e.pointerId, { x: e.clientX, y: e.clientY });
    const v = get(), ps = [...pts.values()];
    if (g.n === 1) {
      const dx = ps[0].x - g.p0.x, dy = ps[0].y - g.p0.y;
      if (Math.hypot(dx, dy) > 8) moved = true;
      if (moved) { v.x = g.x0 + dx; v.y = g.y0 + dy; }
    } else {
      moved = true;
      const [a, b] = ps, m = local((a.x + b.x) / 2, (a.y + b.y) / 2);
      const s = Math.min(8, Math.max(1, (g.s0 * Math.hypot(a.x - b.x, a.y - b.y)) / g.d0));
      v.x = m.x - ((g.m0.x - g.x0) * s) / g.s0; v.y = m.y - ((g.m0.y - g.y0) * s) / g.s0; v.s = s;
    }
    apply();
  });
  const end = (e) => {
    if (!pts.delete(e.pointerId)) return;
    vw.touchAt = Date.now();
    if (pts.size) { begin(); return; } // a finger is still down: carry on panning with it
    let v = get();
    if (v.s <= 1) { reset(); v = get(); } // at full view the crop goes back into place
    if (e.type === "pointerup" && !moved && g && g.n === 1) {
      const p = local(e.clientX, e.clientY), now = Date.now();
      if (lastTap && now - lastTap.t < 320 && Math.hypot(p.x - lastTap.x, p.y - lastTap.y) < 30) {
        if (v.s > 1) reset(); else { zoomAt(vw, v, 2.5, p.x, p.y); apply(); }
        lastTap = null;
      } else lastTap = { t: now, ...p };
    }
    g = null;
  };
  vw.addEventListener("pointerup", end);
  vw.addEventListener("pointercancel", end);
  const ctl = vw.querySelector(".zoom-ctl");
  if (!ctl) return;
  for (const ev of ["mousedown", "dblclick", "wheel"]) ctl.addEventListener(ev, (e) => e.stopPropagation());
  ctl.addEventListener("click", (e) => {
    const b = e.target.closest("[data-zoom]");
    if (!b) return;
    const v = get(), r = vw.getBoundingClientRect();
    if (b.dataset.zoom === "reset") reset();
    else if (b.dataset.zoom === "outline") { toggleOutline(); syncOutlineButton(vw); }
    else { zoomAt(vw, v, v.s * (b.dataset.zoom === "in" ? 1.6 : 1 / 1.6), r.width / 2, r.height / 2); apply(); }
  });
}

// ---------- keyboard ----------
document.addEventListener("keydown", (e) => {
  if (!S.session || $("view-annotate").hidden || !$("sm").hidden) return; // a section map open on top takes the keys
  if (e.target.tagName === "INPUT" || e.target.tagName === "SELECT" || e.ctrlKey || e.metaKey || e.altKey) return;
  const k = e.key.toLowerCase();
  if (k === "m" && SM.back) { e.preventDefault(); reopenMap(); return; }
  if (seg() && !SEG.single) { segKey(e, k); return; }
  if (seg() && k === "escape") { e.preventDefault(); backToGrid(); return; }
  if (k === "arrowright" || k === " ") { e.preventDefault(); advance(1); return; }
  if (k === "arrowleft") { e.preventDefault(); advance(-1); return; }
  if (k === "o") { setOutline(!S.outline); return; }
  if (k === "escape") { S.fixing = false; renderSide(); return; }
  if (k === "delete" || k === "backspace") { e.preventDefault(); clearMine(); return; }
  if (staging() && paperListOpen() && k === "t") { confirmTranscription(); return; }
  if (staging() && paperListOpen() && k === "f" && paperOf(S.current)) { S.fixing = true; $("paper-fixing").hidden = false; return; }
  let hit = choices().find((c) => c[2] === k);
  if ((staging() || review()) && k === "3") hit = choices().find((c) => c[0] === "II-III");
  if (hit) { e.preventDefault(); choose(hit[0]); }
});

// ---------- views ----------
// Model review shows the models only (owner, 2026-12-14): no Annotate, Progress or Keys & help.
const REVIEW_HIDDEN = ["annotate", "progress", "help"];
function setView(name) {
  setMenu(false);
  if (review() && REVIEW_HIDDEN.includes(name)) name = "overview";
  for (const v of ["login", "annotate", "mine", "overview", "progress", "admin", "help"]) $("view-" + v).hidden = v !== name;
  for (const b of document.querySelectorAll(".nav-item[data-view]")) b.classList.toggle("active", b.dataset.view === name);
  if (PHONE.matches) document.querySelector(".main-content").scrollTop = 0; // each page opens at its top
  $("map-back").hidden = !(name === "annotate" && SM.back);
  if (name === "mine") renderMine();
  if (name === "progress") renderProgress();
  if (name === "overview") renderOverviewTab();
  if (name === "help") renderHelp();
  if (name === "admin") renderAdmin();
}

// Phones: the sidebar is a top bar and its menu opens below it (mobile.css).
function setMenu(open) {
  document.querySelector(".sidebar").classList.toggle("menu-open", open);
  $("menu-toggle").setAttribute("aria-expanded", String(open));
}

function showLogin() {
  closeVersion();
  S.session = null; store.del("session");
  S.draft = new Map();
  $("guest-banner").hidden = true;
  $("guest-save").hidden = true;
  $("nav").hidden = true; $("who").hidden = true;
  askPassword(false);
  clearAdmin();
  SM.back = false;
  // No list of earlier names here (decision 032): the server no longer sends one.
  setView("login");
  $("name").focus();
}

// Staging opens Annotate on a priority scoring sample (owner, 2026-11-23): the
// first one with tubules you have not staged; all sections once both are done.
function defaultSource() {
  const folders = [];
  for (const name of S.cfg.grading_sections || []) {
    const t = S.tubules.find((x) => x.source_name === name);
    if (t && !folders.includes(t.source_folder)) folders.push(t.source_folder);
  }
  const open = folders.find((f) => S.tubules.some((t) => t.source_folder === f && inPool(t) && !mineOf(t.tubule_id)));
  return open || "all";
}

// resume: reopening this tab's session after a reload, so keep its filters.
async function startSession(sess, resume = false) {
  S.session = sess;
  SM.back = false;
  if (sess.guest) store.del("session"); else store.set("session", sess); // a reload ends guest mode
  S.draft = new Map();
  $("guest-banner").hidden = !sess.guest;
  setSaveState();
  if (S.outbox.length) {
    // Labels kept from an ended session (an update): send them under the new
    // session if it is the same person; another name must not take them over.
    const mine = S.outbox.filter((j) => j.who === sess.name);
    const lost = S.outbox.length - mine.length;
    for (const j of mine) j.body.session_id = sess.id;
    S.outbox = mine;
    if (lost) toast(`${lost} unsaved label(s) by someone else were dropped.`, true, 12000);
    flushOutbox();
  }
  if (!sess.guest) api("/api/ping?session=" + encodeURIComponent(sess.id)).catch(() => {}); // online at once
  $("nav").hidden = false; $("who").hidden = false;
  $("who").innerHTML = "";
  $("who").append(el("span", { text: sess.guest ? "Guest (labels not saved)" : sess.name }), el("small", { text: staging() ? "Staging mode" : review() ? "Model review" : "Segmentation review" }));
  $("nav-overview").hidden = !review();
  $("nav-mine").hidden = !staging();
  $("nav-admin").hidden = !sess.admin_key;
  for (const v of REVIEW_HIDDEN) document.querySelector(`.nav-item[data-view="${v}"]`).hidden = review();
  SEG.single = false;
  $("seg-wrap").hidden = !seg();
  $("work").hidden = seg();
  $("seg-back").hidden = true;
  $("prev").hidden = seg(); $("next").hidden = seg();
  S.preds = new Map(); // model review no longer stages tubules: nothing to load
  buildKeys();
  const fs = $("f-source");
  fs.innerHTML = "";
  fs.append(el("option", { value: "all", text: "All sections" }));
  const seen = new Set();
  for (const t of S.tubules) if (!seen.has(t.source_folder)) {
    seen.add(t.source_folder);
    fs.append(el("option", { value: t.source_folder, text: t.source_name.replace(/\.tiff?$/i, "") }));
  }
  const fq = $("f-queue");
  fq.innerHTML = "";
  for (const [v, l] of QUEUES[sess.mode]) fq.append(el("option", { value: v, text: l }));
  const f = resume ? store.get("filters") : null;
  if (f) { if ([...fs.options].some((o) => o.value === f.source)) fs.value = f.source; if ([...fq.options].some((o) => o.value === f.queue)) fq.value = f.queue; }
  await loadLabels();
  if (!f && staging()) fs.value = defaultSource();
  // Model review shows Overview only (2026-12-14), staging opens on Progress (owner, 2026-11-11).
  setView(review() ? "overview" : staging() ? "progress" : "annotate");
  buildQueue();
}

async function login() {
  const name = $("name").value.trim();
  const mode = document.querySelector("input[name=mode]:checked").value;
  $("login-error").hidden = true;
  if (!name) { $("login-error").textContent = "Please type your name."; $("login-error").hidden = false; return; }
  try {
    const password = $("password-row").hidden ? "" : $("password").value;
    const r = await api("/api/login", { name, mode, ...(password ? { password } : {}) });
    askPassword(false);
    await startSession({ id: r.session_id, name: r.name, mode: r.mode, ...(r.admin_key ? { admin_key: r.admin_key } : {}) });
  } catch (e) {
    const first = e.data && e.data.password_required && $("password-row").hidden;
    if (e.data && e.data.password_required) askPassword(true);
    if (!first) { $("login-error").textContent = e.message; $("login-error").hidden = false; }
  }
}

// The admin name asks for a password (decision 037); the server decides which name that is.
function askPassword(on) {
  $("password-row").hidden = !on;
  $("password").value = "";
  if (on) $("password").focus();
}

// ---------- admin: per-person figures (decision 037) ----------
function clearAdmin() {
  for (const id of ["admin-metrics", "admin-people", "admin-stages", "admin-sections"]) $(id).innerHTML = "";
  $("admin-person-name").textContent = "";
  $("admin-person").hidden = true;
  SM.people = null;
  $("sm-people").hidden = true;
  $("sm-people").innerHTML = "";
}

// Section map, admin only: everyone who staged the tubule under the pointer, and their stage.
function showPeople(t, e) {
  const box = $("sm-people");
  const list = t && SM.people && SM.people[t.tubule_id];
  box.hidden = !list;
  if (!list) return;
  box.innerHTML = "";
  box.append(el("b", { text: `Tubule #${t.label}` }));
  for (const p of list) box.append(el("div", {}, el("span", { text: p.name + (p.origin === "paper" ? " (paper)" : "") }), el("strong", { text: nameOf(p.value) })));
  const r = box.getBoundingClientRect();
  box.style.left = Math.max(8, e.clientX + 16 + r.width > innerWidth ? e.clientX - 16 - r.width : e.clientX + 16) + "px";
  box.style.top = Math.max(8, Math.min(e.clientY + 16, innerHeight - r.height - 8)) + "px";
}

async function renderAdmin() {
  const sess = S.session;
  let people;
  try {
    people = await api("/api/admin", { session_id: sess.id, admin_key: sess.admin_key });
  } catch (e) { toast("Admin: " + e.message, true); return; }
  if (S.session !== sess) return; // logged out while loading
  const open = $("admin-person").hidden ? null : $("admin-person-name").textContent;
  clearAdmin();
  const total = (p) => p.staging + p.paper + p.segmentation + p.model_review;
  const sum = (k) => people.reduce((a, p) => a + p[k], 0);
  const at = (x) => (x ? new Date(x).toLocaleString([], { dateStyle: "medium", timeStyle: "short" }) : "—");
  for (const [num, lab] of [[people.length, "people"], [people.filter((p) => p.online).length, "online now"], [sum("staging"), "stages on screen"], [sum("paper"), "paper stages"]]) {
    $("admin-metrics").append(el("div", { class: "metric-card" }, el("strong", { text: String(num) }), el("span", { text: lab })));
  }
  const t = $("admin-people");
  t.append(el("tr", {}, ...["#", "Name", "Total", "Stages on screen", "Paper stages", "Segmentation", "Model review", "Sections", "Last label", "Last login"].map((h) => el("th", { text: h }))));
  people.forEach((p, i) => {
    const name = el("td", {}, p.online ? el("span", { class: "online-dot", title: "Online now" }) : "", p.name);
    const tr = el("tr", { class: "clickable" }, el("td", { text: String(i + 1) }), name,
      ...[total(p), p.staging, p.paper, p.segmentation, p.model_review, Object.keys(p.sections).length, at(p.last_label), at(p.last_login)].map((c) => el("td", { text: String(c) })));
    const show = () => { for (const r of t.querySelectorAll("tr.on")) r.classList.remove("on"); tr.classList.add("on"); renderAdminPerson(p); };
    tr.addEventListener("click", () => { show(); $("admin-person").scrollIntoView({ block: "nearest" }); });
    t.append(tr);
    if (p.name === open) show();
  });
}

function renderAdminPerson(p) {
  $("admin-person").hidden = false;
  $("admin-person-name").textContent = p.name;
  stageBars($("admin-stages"), S.cfg.stages, p.values);
  const t = $("admin-sections");
  t.innerHTML = "";
  t.append(el("tr", {}, ...["Section", "On screen", "Paper"].map((h) => el("th", { text: h }))));
  const rows = Object.entries(p.sections).sort(([a], [b]) => a.localeCompare(b, undefined, { numeric: true }));
  for (const [s, n] of rows) {
    const tub = staging() && S.tubules.find((x) => x.source_name === s); // the map shows staging labels
    const tr = el("tr", tub ? { class: "clickable", title: "Open the section map" } : {}, ...[s.replace(/\.tiff?$/i, ""), n.web, n.paper].map((c) => el("td", { text: String(c) })));
    if (tub) tr.addEventListener("click", () => openSectionMap(s, tub.source_folder).catch((e) => toast("Section map: " + e.message, true)));
    t.append(tr);
  }
  if (!rows.length) t.append(el("tr", {}, el("td", { colspan: "3", text: "No stages yet." })));
}

const GUEST_NAME = "Guest"; // reserved: the server refuses it as an annotator name
async function loginGuest() {
  const mode = document.querySelector("input[name=mode]:checked").value;
  $("login-error").hidden = true;
  await startSession({ id: null, name: GUEST_NAME, mode, guest: true });
}

// Guest log out: offer to save the tab's labels under a name; empty = discard.
function openGuestSave() {
  $("guest-save-count").textContent = String(S.draft.size);
  $("guest-save-error").hidden = true;
  $("guest-name").value = "";
  $("guest-save").hidden = false;
  $("guest-name").focus();
}

async function saveGuestLabels() {
  const name = $("guest-name").value.trim();
  if (!name) return discardGuest();
  const err = (m) => { $("guest-save-error").textContent = m; $("guest-save-error").hidden = false; };
  $("guest-save-ok").disabled = true;
  try {
    const r = await api("/api/login", { name, mode: S.session.mode });
    let saved = 0;
    for (const [tid, d] of [...S.draft]) {
      await api("/api/label", { session_id: r.session_id, tubule_id: tid, value: d.value, ...(d.run ? { run: d.run } : {}) });
      S.draft.delete(tid); saved++;
    }
    await api("/api/logout", { session_id: r.session_id });
    toast(`Saved ${saved} label(s) under ${r.name}. Logged out.`, false, 9000);
    S.cfg = await api("/api/config");
    $("name").value = "";
    showLogin();
  } catch (e) {
    err(`Not all labels were saved (${e.message}). ${S.draft.size} left; try again.`);
  } finally { $("guest-save-ok").disabled = false; }
}

function discardGuest() {
  const n = S.draft.size;
  $("name").value = "";
  showLogin();
  if (n) toast(`Logged out. Your ${n} guest label(s) were not saved.`, false, 7000);
}

async function logout() {
  if (guest()) { if (S.draft.size) openGuestSave(); else discardGuest(); return; }
  await flushOutbox();
  if (S.outbox.length && !confirm("Some labels are not saved yet. Log out anyway?")) return;
  try {
    const r = await api("/api/logout", { session_id: S.session.id });
    toast(`Logged out. ${r.labels_this_session} label(s) this session. Everything is saved.`, false, 9000);
  } catch (e) { toast("Logout export failed: " + e.message, true, 9000); }
  S.cfg = await api("/api/config");
  $("name").value = "";
  showLogin();
}

// ---------- progress ----------
// Label totals per origin (on screen, paper). No names and no per-person
// figures reach the page (decision 032): a name is all that guards a person's labels.
async function loadTotals() {
  const run = review() && S.run ? "&run=" + encodeURIComponent(S.run) : "";
  return api("/api/progress?mode=" + S.session.mode + run);
}

// Totals from the server, because other people's stages are not sent to the page.
function renderStageBars(totals) {
  if (!S.session) return;
  const counts = {};
  for (const p of totals) for (const [v, n] of Object.entries(p.values)) (counts[v] = counts[v] || { web: 0, paper: 0 })[p.origin === "paper" ? "paper" : "web"] += n;
  stageBars($("stage-bars"), choices(), counts);
}

// One bar per choice; values: {choice: {web, paper}}.
function stageBars(bars, choiceList, values) {
  bars.innerHTML = "";
  const counts = new Map(choiceList.map((c) => [c[0], values[c[0]] || { web: 0, paper: 0 }]));
  const max = Math.max(1, ...[...counts.values()].map((c) => c.web + c.paper));
  bars.append(el("div", { class: "legend" }, el("i", { style: "background:var(--green-500)" }), "on screen", el("i", { style: "background:var(--blue)" }), "paper"));
  for (const [v, c] of counts) {
    const track = el("div", { class: "bar-track" },
      el("div", { class: "bar", style: `width:${(100 * c.web) / max}%` }),
      el("div", { class: "bar paper", style: `width:${(100 * c.paper) / max}%` }));
    bars.append(el("div", { class: "bar-row" }, el("span", { text: choiceList.find((c) => c[0] === v)[1].replace("Can't stage / bad crop", "Can't stage") }), track, el("span", { text: String(c.web + c.paper) })));
  }
}

function renderProgress() {
  if (!review()) loadTotals().then(renderStageBars).catch((e) => toast("Progress: " + e.message, true));
  if (review()) return renderReviewProgress();
  $("stage-panel").hidden = false;
  $("by-source").closest(".panel").querySelector("h2").textContent = "By section";
  const st = staging();
  const pool = S.tubules.filter(inPool);
  $("progress-title").textContent = st ? "Staging progress" : "Segmentation review progress";
  $("progress-lede").textContent = st
    ? "Accepted (unflagged) tubules only. Paper stages are counted separately from on-screen labels."
    : "All candidates, accepted and flagged.";
  const web = (tid) => labelsOf(tid).filter((l) => l.origin === "web" && hasLabel(l));
  const anyStage = (tid) => labelsOf(tid).some(hasLabel);
  const n = pool.length, done1 = pool.filter((t) => anyStage(t.tubule_id)).length;
  const done2 = pool.filter((t) => web(t.tubule_id).length >= 2).length; // one web label per person
  const papers = pool.filter((t) => paperOf(t.tubule_id)).length;
  const check = pool.filter((t) => { const p = paperOf(t.tubule_id); return p && p.detail.needs_check; }).length;
  const mine = pool.filter((t) => mineOf(t.tubule_id)).length;
  const m = $("metrics");
  m.innerHTML = "";
  const card = (num, lab) => m.append(el("div", { class: "metric-card" }, el("strong", { text: String(num) }), el("span", { text: lab })));
  card(n, st ? "accepted tubules" : "candidates");
  card(`${done1} (${n ? Math.round((100 * done1) / n) : 0}%)`, st ? "have a stage" : "reviewed");
  card(done2, "labelled by 2+ people");
  if (st) { card(papers, "paper stages"); card(check, "paper readings to check"); }
  card(mine, "labelled by you");

  const bySrc = new Map();
  for (const t of pool) {
    if (!bySrc.has(t.source_folder)) bySrc.set(t.source_folder, { name: t.source_name, n: 0, any: 0, two: 0, paper: 0, check: 0, mine: 0 });
    const r = bySrc.get(t.source_folder), p = paperOf(t.tubule_id);
    r.n++; r.any += anyStage(t.tubule_id); r.two += web(t.tubule_id).length >= 2;
    r.paper += !!p; r.check += !!(p && p.detail.needs_check); r.mine += !!mineOf(t.tubule_id);
  }
  const tb = $("by-source");
  tb.innerHTML = "";
  const head = st ? ["Section", "Accepted", "Have a stage", "2+ people", "Paper", "To check", "You"] : ["Section", "Candidates", "Reviewed", "2+ people", "You"];
  tb.append(el("tr", {}, ...head.map((h) => el("th", { text: h }))));
  const addRow = ([folder, r]) => {
    const cells = st ? [r.name, r.n, r.any, r.two, r.paper, r.check, r.mine] : [r.name, r.n, r.any, r.two, r.mine];
    const sample = st && isGrading(r.name);
    const tr = el("tr", st ? { class: "clickable" + (sample ? " priority" : ""), title: "Open the section map" } : {}, ...cells.map((c) => el("td", { text: String(c) })));
    if (st) {
      tr.addEventListener("click", () => openSectionMap(r.name, folder).catch((e) => toast("Section map: " + e.message, true)));
      let dwell;
      tr.addEventListener("mouseenter", () => { dwell = setTimeout(() => prepareSection(r.name), 200); });
      tr.addEventListener("mouseleave", () => clearTimeout(dwell));
    }
    tb.append(tr);
    if (sample) tb.append(el("tr", { class: "bubble-gap" }, el("td", { colspan: String(head.length) })));
  };
  const category = (text) => tb.append(el("tr", { class: "category" }, el("td", { colspan: String(head.length), text })));
  const rows = [...bySrc];
  if (st) {
    category("Priority Scoring Samples");
    rows.filter(([, r]) => isGrading(r.name)).forEach(addRow);
    category("Training Samples");
    // Wild-type sections first (owner, 2026-11-20), then the rest in their usual order.
    const training = rows.filter(([, r]) => !isGrading(r.name));
    const wt = training.filter(([, r]) => isWildType(r.name))
      .sort(([, a], [, b]) => a.name.localeCompare(b.name, undefined, { numeric: true }));
    [...wt, ...training.filter(([, r]) => !isWildType(r.name))].forEach(addRow);
  } else rows.forEach(addRow);

  // after the page itself has loaded; not on phones (about 30 MB): maps load when opened
  if (st && !PHONE.matches) setTimeout(prefetchSections, 1500);
  $("stage-panel").querySelector("h2").textContent = st ? "Labels per stage" : "Labels per verdict";
  $("export-note").textContent = S.cfg.last_backup ? `Last automatic backup: ${S.cfg.last_backup.replace("T", " ").slice(0, 16)}` : "";
}

function renderReviewProgress() {
  const stg = S.cfg.stages.map((c) => c[0]);
  const cyc = (a, b) => { const d = Math.abs(stg.indexOf(a) - stg.indexOf(b)) % 11; return Math.min(d, 11 - d); };
  $("progress-title").textContent = "Model review";
  $("progress-lede").textContent = `Review run ${S.run || "—"}. Scores compare each model and the paper stage with the reviewer's own stage ("can't stage" answers are left out).`;
  const ids = [...S.preds.keys()];
  // All reviewers' answers pooled: scores are never shown per person (decisions 030, 032).
  const answers = [];
  for (const tid of ids) for (const l of labelsOf(tid)) if (l.origin === "web" && l.value) answers.push({ tid, value: l.value });
  const m = $("metrics");
  m.innerHTML = "";
  const card = (num, lab) => m.append(el("div", { class: "metric-card" }, el("strong", { text: String(num) }), el("span", { text: lab })));
  card(ids.length, "tubules in this review");
  card(ids.filter((t) => mineOf(t)).length, "answered by you");
  card(answers.length, "answers from all reviewers");
  const models = [...new Set(ids.flatMap((t) => ["A", "B"].map((s) => (S.preds.get(t)[s] || {}).model)).filter(Boolean))].sort();
  const tb = $("by-source");
  tb.innerHTML = "";
  tb.closest(".panel").querySelector("h2").textContent = "Scores against all reviewers' answers";
  tb.append(el("tr", {}, ...["Compared with", "Answers compared", "Exact", "Within one stage"].map((h) => el("th", { text: h }))));
  const staged = answers.filter((x) => x.value !== "cant_stage");
  const rowsFor = (name, get) => {
    const pairs = staged.map((x) => [get(x.tid), x.value]).filter(([p]) => p);
    const ex = pairs.filter(([p, v]) => p === v).length, w1 = pairs.filter(([p, v]) => cyc(p, v) <= 1).length;
    const pct = (n) => (pairs.length ? `${Math.round((100 * n) / pairs.length)}% (${n}/${pairs.length})` : "—");
    tb.append(el("tr", {}, ...[name, String(pairs.length), pct(ex), pct(w1)].map((c) => el("td", { text: c }))));
  };
  if (answers.length) {
    for (const model of models) rowsFor(model, (t) => { const p = S.preds.get(t); return ["A", "B"].map((s) => p[s]).find((x) => x && x.model === model)?.value; });
    rowsFor("Paper stage", (t) => S.paperStage.get(t));
  } else tb.append(el("tr", {}, el("td", { colspan: "4", text: "No answers yet." })));
  $("stage-panel").hidden = true;
  $("export-note").textContent = S.cfg.last_backup ? `Last automatic backup: ${S.cfg.last_backup.replace("T", " ").slice(0, 16)}` : "";
}

// ---------- model review overview ----------
const OV = { data: null };
const pct = (x) => (x === null || x === undefined ? "—" : `${Math.round(100 * x)}%`);

async function loadOverviews() {
  if (OV.data) return OV.data;
  const out = [];
  for (const run of S.cfg.overview_runs || []) {
    try {
      const r = await fetch(`/ws/review/${encodeURIComponent(run)}/overview.json`, { cache: "no-store" });
      if (r.ok) out.push(await r.json());
    } catch { /* run without overlays */ }
  }
  OV.data = out; // run-name order: round 1 (Baseline), round 2 (SATINN), ...
  return OV.data;
}

async function renderOverview() {
  const runs = await loadOverviews();
  const sel = $("ov-section");
  if (!runs.length) { $("ov-grid").innerHTML = ""; $("ov-grid").append(el("p", { text: "No overview has been generated yet." })); return; }
  const sections = [...new Set(runs.flatMap((r) => r.sections.map((s) => s.section)))].sort();
  if (sel.options.length !== sections.length) {
    const keep = sel.value || store.get("ov-section");
    sel.innerHTML = "";
    for (const s of sections) sel.append(el("option", { value: s, text: s }));
    if (sections.includes(keep)) sel.value = keep;
  }
  store.set("ov-section", sel.value);
  const show = $("ov-show").value, sec = sel.value;
  // legend
  const lg = $("ov-legend");
  lg.innerHTML = "";
  const cols = show === "agree" ? runs[0].agree_colours : runs[0].colours;
  for (const [k, c] of Object.entries(cols)) lg.append(el("span", {}, el("i", { style: `background:${c}` }), k.replace("II-III", "II–III")));
  if (show !== "agree") lg.append(el("span", {}, el("i", { style: "background:#969696" }), "grey / uncoloured: no stage, flagged crop, or reading still to check (not evaluated)"));
  // one row per method: paper reference first, then that method's models.
  // Same column count in every row so panels line up across rows.
  const grid = $("ov-grid");
  grid.innerHTML = "";
  const ncols = Math.max(...runs.map((r) => 1 + r.models.length));
  for (const r of runs) {
    const s = r.sections.find((x) => x.section === sec);
    if (!s) continue;
    const cards = el("div", { class: "ov-cards", style: `--cols:${ncols}` });
    cards.append(panelCard("Paper stage", "", `/ws/review/${r.run}/${s.paper}`, "Reference: unchecked transcription of the hand-staged sheet",
      sec, () => methodCtx(runs, sec, r.run, null)));
    for (const [name, m] of Object.entries(s.models)) {
      cards.append(panelCard(name, "", `/ws/review/${r.run}/${show === "agree" ? m.agree : m.stage}`,
        `This section: exact ${pct(m.exact)}, within one ${pct(m.within1)} (n=${m.n})`, sec, () => methodCtx(runs, sec, r.run, name)));
    }
    grid.append(el("section", { class: "ov-row" }, el("h2", { class: "ov-row-title", text: r.method }), cards));
  }
  // statistics table
  const t = $("ov-stats");
  t.innerHTML = "";
  t.append(el("tr", {}, ...["Method", "Model", "Section n", "Section exact", "Section within one", "All exact", "All balanced", "All within one", "All n"].map((h) => el("th", { text: h }))));
  for (const r of runs) {
    const s = r.sections.find((x) => x.section === sec);
    for (const mo of r.models) {
      const m = s ? s.models[mo.name] : null, o = mo.overall;
      t.append(el("tr", {}, ...[r.method, mo.name, m ? m.n : "—", pct(m && m.exact), pct(m && m.within1),
        pct(o.acc), pct(o.balanced_acc), pct(o.within1), o.n].map((c) => el("td", { text: String(c) }))));
    }
  }
  // per-stage recall
  const stg = S.cfg.stages.map((c) => c[0]).filter((v) => v !== "cant_stage");
  const tr = $("ov-recall");
  tr.innerHTML = "";
  tr.append(el("tr", {}, el("th", { text: "Model" }), ...stg.map((s) => el("th", { text: s.replace("II-III", "II–III") }))));
  for (const r of runs) for (const mo of r.models) {
    tr.append(el("tr", {}, el("td", { text: mo.name }), ...stg.map((s) => el("td", { text: pct(mo.recall[s]) }))));
  }
}

// ---------- overview tabs: Method overview | EyeSpy (owner, 2026-11-13) ----------
function renderOverviewTab(tab) {
  tab = tab || store.get("ov-tab") || "methods";
  if (!["methods", "eyespy"].includes(tab)) tab = "methods";
  store.set("ov-tab", tab);
  for (const t of ["methods", "eyespy"]) {
    $("ov-pane-" + t).hidden = t !== tab;
    $("ov-tab-" + t).classList.toggle("active", t === tab);
    $("ov-tab-" + t).setAttribute("aria-selected", String(t === tab));
  }
  const run = tab === "eyespy" ? renderEyeSpy : renderOverview;
  run().catch((e) => toast("Overview: " + e.message, true));
}

const ES = { data: null, version: null }; // version: the version whose popup is open, or null
const AI_NAME = { opusmax: "Claude", codex: "Codex" };
const ROLE = { primary: "primary", "settings variant": "settings", comparison: "comparison", experiment: "experiment" };

async function loadEyeSpy() {
  if (ES.data) return ES.data;
  const r = await fetch("/ws/review/eyespy/index.json", { cache: "no-store" });
  ES.data = r.ok ? await r.json() : null;
  return ES.data;
}

function smoothingText(s) {
  return s.on ? `on (k=${s.k}, λ=${s.lam})` : "off";
}

const pct1 = (x) => (x === null || x === undefined ? "—" : `${(100 * x).toFixed(1)}%`);
const bestOf = (ms) => ms.reduce((a, b) => (b.all.acc > a.all.acc ? b : a));

// Open a version's popup. It gets its own history entry, so the browser's and
// the phone's Back button close it.
function openVersion(v) {
  ES.version = v;
  history.pushState(null, "", `#view=overview&tab=eyespy&version=${v}`);
  renderVersion();
  $("ev-close").focus();
}
function closeVersion() {
  $("ev").hidden = true;
  if (ES.version === null) return;
  ES.version = null;
  history.replaceState(null, "", location.pathname + location.search);
}
const hashVersion = () => Number((location.hash.match(/version=(\d+)/) || [])[1]) || null;

const shortName = (m) => m.name.replace(/^EyeSpy_v\d+( - )?/, "") || "Plain";
const ES_BASE = "/ws/review/eyespy/";
const esSample = (d) => d.samples.find((s) => s.section === $("es-section").value) || d.samples[0];

// Heading of one version's block: its best model's scores and the button for the popup.
function versionHead(d, all, best) {
  const h2 = el("h2", { text: `EyeSpy V${best.version}` });
  if (all.some((m) => m.name === d.model_in_use)) h2.append(el("span", { class: "es-role best", text: "in use" }));
  const lines = [el("p", {}, el("b", { text: `Best: ${shortName(best)}` }), ` · saved ${best.created.slice(0, 10)} · trained on ${best.training.n} tubules`),
    el("p", {}, "All scored tubules: ", el("b", { text: `${pct1(best.all.acc)} exact` }), `, ${pct1(best.all.within1)} within one (n=${best.all.n})`)];
  if (best.paper_sections) lines.push(el("p", {}, "Same paper tubules for every version: ", el("b", { text: `${pct1(best.paper_sections.acc)} exact` }), ` (n=${best.paper_sections.n})`));
  // Later sections an earlier version never saw: measured with the plain models only.
  const u = (all.find((x) => x.role === "primary") || {}).unseen_test;
  if (u) lines.push(el("p", {}, `${u.sections} newer sections ${u.reference} never saw (plain models): `, el("b", { text: `V${best.version} ${pct1(u.exact)}` }), `, ${u.reference.replace("EyeSpy_v", "V")} ${pct1(u.exact_reference)} exact (n=${u.n})`));
  return el("div", { class: "es-head" }, el("div", {}, h2, ...lines),
    el("button", { class: "button secondary small", text: `View all V${best.version} models (${all.length})`, onclick: () => openVersion(best.version) }));
}

function truthCard(d, s) {
  return panelCard("Ground truth", s.truth_label.replace(/^Ground truth: /, ""), ES_BASE + s.truth,
    `Stages ${s.stages.map((x) => x.replace("II-III", "II–III")).join(", ")}`, s.section, async () => eyespyCtx(s, d.models, null));
}

function modelCard(d, s, m, sub) {
  const p = m.panels[s.section];
  return panelCard(shortName(m), sub, ES_BASE + ($("es-show").value === "agree" ? p.agree : p.stage),
    `This section: exact ${pct(p.exact)}, within one ${pct(p.within1)} (n=${p.n})`, s.section, async () => eyespyCtx(s, d.models, m));
}

// Popup: every model of one version as a grid of small maps with their statistics.
async function renderVersion() {
  const d = await loadEyeSpy();
  const all = d ? d.models.filter((m) => m.version === ES.version) : [];
  if (!all.length) { closeVersion(); return; }
  const s = esSample(d), best = bestOf(all);
  $("ev-title").textContent = `EyeSpy V${ES.version}: all ${all.length} models`;
  $("ev-section").value = s.section;
  const grid = $("ev-grid");
  grid.innerHTML = "";
  grid.append(truthCard(d, s));
  for (const m of all) {
    const tags = [ROLE[m.role] || m.role, m === best ? "best" : "", m.name === d.model_in_use ? "in use" : ""].filter(Boolean).join(" · ");
    const card = modelCard(d, s, m, tags);
    card.classList.toggle("best", m === best);
    const row = (k, x) => el("tr", {}, el("td", { text: k }), el("td", { text: x }));
    card.append(el("table", { class: "ev-stats" },
      row("All tubules, exact", pct1(m.all.acc)), row("All, within one", pct1(m.all.within1)), row("All, balanced", pct1(m.all.balanced_acc)),
      row("Paper tubules, exact", pct1(m.paper_sections && m.paper_sections.acc)),
      row("Smoothing", smoothingText(m.settings.smoothing)), row("Class weighting", m.settings.class_weighting ? "on" : "off")));
    if (m.role === "experiment" && m.note) card.append(el("p", { class: "ev-note", text: m.note, title: m.note }));
    grid.append(card);
  }
  $("ev").hidden = false;
}

async function renderEyeSpy() {
  const d = await loadEyeSpy();
  const grid = $("es-grid");
  grid.innerHTML = "";
  if (!d || !d.models.length) {
    grid.append(el("p", { text: "No EyeSpy model has been saved yet (python -m eyespy_spermatogenesis.staging.eyespy train)." }));
    return;
  }
  $("es-strategy").textContent = d.strategy + " SATINN and UNI2 stay in the Method overview tab as reference models.";
  for (const id of ["es-section", "ev-section"]) {
    if ($(id).options.length === d.samples.length) continue;
    $(id).innerHTML = "";
    for (const s of d.samples) $(id).append(el("option", { value: s.section, text: s.section }));
    const keep = store.get("es-section");
    if (d.samples.some((s) => s.section === keep)) $(id).value = keep;
  }
  const show = $("es-show").value;
  const models = d.models; // the tables below list every model
  // legend
  const lg = $("es-legend");
  lg.innerHTML = "";
  for (const [k, c] of Object.entries(show === "agree" ? d.agree_colours : d.colours)) {
    lg.append(el("span", {}, el("i", { style: `background:${c}` }), k.replace("II-III", "II–III")));
  }
  // One block per version, oldest first: the ground truth, then the version's main models on the same section.
  const s = esSample(d);
  for (const v of [...new Set(d.models.map((m) => m.version))].sort((a, b) => a - b)) {
    const all = d.models.filter((m) => m.version === v), best = bestOf(all);
    const main = all.filter((m) => m.role !== "experiment" && m.panels[s.section]);
    grid.append(el("section", { class: "ov-row" }, versionHead(d, all, best),
      el("div", { class: "es-scroll" }, el("div", { class: "ov-cards", style: `--cols:${1 + main.length}` },
        truthCard(d, s), ...main.map((m) => modelCard(d, s, m, [m === best ? `best of V${v}` : "", m.name === d.model_in_use ? "in use" : ""].filter(Boolean).join(" · ") || "\u00a0"))))));
  }
  // history table
  const sgn = (x) => `${x >= 0 ? "+" : "−"}${Math.abs(100 * x).toFixed(1)}`;
  const ci = (c) => (c ? `${sgn(c[0])} to ${sgn(c[1])}` : "—");
  const t = $("es-history");
  t.innerHTML = "";
  t.append(el("tr", {}, ...["Model", "Training labels", "Smoothing", "Class weighting", "Exact", "Balanced", "Within one",
    "Paper sections exact", "Paper sections balanced", "Δ exact vs parent", "Δ exact vs previous version"].map((h) => el("th", { text: h }))));
  for (const m of models) {
    // AI annotators' labels (2026-12-14 experiments) are never in the label database: listed from the registry.
    const ai = Object.entries(m.training.ai_judgments || {}).map(([k, v]) => `AI ${AI_NAME[k] || k} (${v.n}, weight ${v.weight})`);
    const src = [...m.training.sources.map((x) => `${x.origin === "paper" ? "paper" : "on screen"} (${x.n_evaluated})`), ...ai].join(" + ");
    const nameCell = el("td", {}, m.name, el("span", { class: "es-role " + (ROLE[m.role] || ""), text: ROLE[m.role] || m.role }));
    const prev = m.vs_previous_version;
    t.append(el("tr", {}, nameCell, ...[src, smoothingText(m.settings.smoothing), m.settings.class_weighting ? "on" : "off",
      pct(m.all.acc), pct(m.all.balanced_acc), pct(m.all.within1),
      pct(m.paper_sections && m.paper_sections.acc), pct(m.paper_sections && m.paper_sections.balanced_acc),
      ci(m.vs_parent && m.vs_parent.delta_exact_ci95), prev ? `${ci(prev.delta_exact_ci95)} vs ${prev.against.replace(/ \(.*\)$/, "")}` : "—"].map((c) => el("td", { text: String(c) }))));
  }
  // per-stage recall
  const stg = S.cfg.stages.map((c) => c[0]).filter((v) => v !== "cant_stage");
  const tr = $("es-recall");
  tr.innerHTML = "";
  tr.append(el("tr", {}, el("th", { text: "Model" }), el("th", { text: "n" }), ...stg.map((s) => el("th", { text: s.replace("II-III", "II–III") }))));
  for (const m of models) {
    tr.append(el("tr", {}, el("td", { text: m.name }), el("td", { text: String(m.all.n) }), ...stg.map((s) => el("td", { text: pct(m.all.recall[s]) }))));
  }
  // settings
  const st = $("es-settings");
  st.innerHTML = "";
  st.append(el("tr", {}, ...["Model", "Saved", "Checkpoint", "Classifier strength (alpha) per member", "Training stages", "Code"].map((h) => el("th", { text: h }))));
  for (const m of models) {
    const alpha = Object.entries(m.settings.alpha_checkpoint).map(([k, v]) => `${k.split(":")[0]}: ${v}`).join("; ");
    const per = Object.entries(m.training.per_stage).filter(([, n]) => n).map(([k, n]) => `${k} ${n}`).join(", ");
    st.append(el("tr", {}, ...[m.name, m.created.slice(0, 16).replace("T", " "), m.checkpoint, alpha, per, m.code_commit].map((c) => el("td", { text: String(c) }))));
  }
  if (ES.version !== null) await renderVersion();
}

// ---------- segmentation mode: grid of crops, as in the original review sheet (owner, 2026-11-13) ----------
// Click a crop or use ← →, press 1–7; the next crop is selected. 0 / Delete clears. Double-click: full size.
const SEG = { shown: 0, page: 240, single: false, obs: null };
function segCard(i) {
  const tid = S.queue[i], t = S.byId.get(tid);
  const thumb = el("div", { class: "thumb" },
    el("img", { src: "/ws/" + t.image, alt: `Crop ${t.label}`, loading: "lazy" }),
    el("img", { class: "ol", src: "/ws/" + t.outline, alt: "", loading: "lazy" }),
    el("span", { class: "badge" }));
  const where = $("f-source").value === "all" ? t.source_name.replace(/\.tiff?$/i, "") : "";
  const card = el("div", { class: "tg-card" + (t.recommended ? "" : " flagged"), tabindex: "0", "data-i": String(i),
    title: t.recommended ? "Accepted crop" : "Flagged: " + (t.flags || "—").replaceAll(";", ", ") },
    thumb, el("div", { class: "meta" }, el("span", { text: `#${t.label}` }), el("span", { text: where })));
  card.addEventListener("click", () => segSelect(i, false));
  card.addEventListener("dblclick", () => openSingle(i));
  paintSeg(card);
  return card;
}
function paintSeg(card) {
  const tid = S.queue[Number(card.dataset.i)], m = mineOf(tid);
  if (m && m.value) { card.dataset.v = m.value; card.querySelector(".badge").textContent = nameOf(m.value); }
  else { delete card.dataset.v; }
}
function repaintSeg() { for (const c of $("seg-grid").querySelectorAll(".tg-card")) paintSeg(c); segCount(); }
function segCount() {
  const done = S.queue.filter((tid) => mineOf(tid)).length;
  $("seg-count").textContent = `${S.queue.length} crops in this list · ${done} reviewed by you`;
}
function renderSegGrid() {
  const grid = $("seg-grid");
  grid.innerHTML = "";
  SEG.shown = 0;
  if (!S.queue.length) grid.append(el("p", { class: "meta", text: "Nothing in this list. Choose another section or list." }));
  segMore();
  segCount();
}
function segMore() {
  const grid = $("seg-grid");
  const old = grid.querySelector(".more");
  if (old) old.remove();
  const end = Math.min(S.queue.length, SEG.shown + SEG.page);
  for (let i = SEG.shown; i < end; i++) grid.append(segCard(i));
  SEG.shown = end;
  if (end < S.queue.length) {
    const more = el("button", { class: "button secondary small more", text: `Show more (${S.queue.length - end} left)`, onclick: segMore });
    grid.append(more);
    if (SEG.obs) SEG.obs.disconnect();
    SEG.obs = new IntersectionObserver((es) => { if (es.some((x) => x.isIntersecting)) segMore(); }, { root: grid, rootMargin: "400px" });
    SEG.obs.observe(more);
  }
}
function segSelect(i, scroll = true) {
  if (i < 0 || i >= S.queue.length) return;
  while (i >= SEG.shown) segMore();
  const grid = $("seg-grid");
  const prev = grid.querySelector(".tg-card.selected");
  if (prev) prev.classList.remove("selected");
  const card = grid.querySelector(`.tg-card[data-i="${i}"]`);
  S.qi = i; S.current = S.queue[i];
  if (card) { card.classList.add("selected"); if (scroll) card.scrollIntoView({ block: "nearest" }); }
  $("position").textContent = `${i + 1} / ${S.queue.length}`;
}
function segSet(value) {
  const tid = S.current;
  if (!tid || S.qi < 0) return;
  localSet(tid, "web", value === null ? undefined : value);
  send("/api/label", { session_id: S.session.id, tubule_id: tid, value });
  const card = $("seg-grid").querySelector(`.tg-card[data-i="${S.qi}"]`);
  if (card) paintSeg(card);
  segCount();
  if (value !== null) segSelect(S.qi + 1);
}
function segKey(e, k) {
  if (k === "arrowright") { e.preventDefault(); segSelect(S.qi + 1); return; }
  if (k === "arrowleft") { e.preventDefault(); segSelect(S.qi - 1); return; }
  if (k === "o") { $("seg-outline").checked = !$("seg-outline").checked; segOutline(); return; }
  if (k === "0" || k === "delete" || k === "backspace") { e.preventDefault(); segSet(null); return; }
  if (k === "enter") { e.preventDefault(); openSingle(S.qi); return; }
  const hit = choices().find((c) => c[2] === k);
  if (hit) { e.preventDefault(); segSet(hit[0]); }
}
const segOutline = () => $("seg-grid").classList.toggle("no-outline", !$("seg-outline").checked);
// Full size: the normal single-crop view; Esc or "Back to grid" returns.
function openSingle(i) {
  if (i < 0 || i >= S.queue.length) return;
  SEG.single = true;
  $("seg-wrap").hidden = true; $("work").hidden = false; $("seg-back").hidden = false;
  $("prev").hidden = false; $("next").hidden = false;
  S.qi = i; show(S.queue[i]);
}
function backToGrid() {
  SEG.single = false;
  $("seg-wrap").hidden = false; $("work").hidden = true; $("seg-back").hidden = true;
  $("prev").hidden = true; $("next").hidden = true;
  const i = Math.max(0, S.qi);
  renderSegGrid();
  segSelect(Math.min(i, S.queue.length - 1));
}
function bindSegGrid() {
  $("seg-outline").addEventListener("change", segOutline);
  $("seg-size").addEventListener("input", () => { $("seg-grid").style.setProperty("--thumb", $("seg-size").value + "px"); store.set("seg-size", $("seg-size").value); });
  const sz = store.get("seg-size");
  if (sz) { $("seg-size").value = sz; $("seg-grid").style.setProperty("--thumb", sz + "px"); }
  $("seg-back").addEventListener("click", backToGrid);
  $("seg-clear").addEventListener("click", () => segSet(null)); // phones: no 0 / Delete key
  $("seg-open").addEventListener("click", () => openSingle(S.qi)); // phones: no double-click
  const keys = $("seg-keys");
  for (const [value, label, key] of S.cfg.verdicts) {
    keys.append(el("button", { class: "keybtn", title: `Key ${key}`, onclick: () => segSet(value) }, el("strong", { text: label }), el("kbd", { text: key })));
  }
}

// ---------- staging: whole-section maps (decisions 031, 032) ----------
// Two kinds. "coverage" (Progress > By section): how many people staged each
// tubule, never who or which stage. "mine" (My Tubules): only your own stages,
// coloured and written on each tubule as numerals. Click a tubule to open it in
// Annotate. Images: review/sections/<section>.jpg + review/maps/<section>.png.
function stageRGB(k) {
  const n = STG().length, h = k / n, sat = 0.8, v = k % 2 === 0 ? 0.95 : 0.72;
  const i = Math.floor(h * 6), f = h * 6 - i, p = v * (1 - sat), q = v * (1 - sat * f), t = v * (1 - sat * (1 - f));
  const [r, g, b] = [[v, t, p], [q, v, p], [p, v, t], [p, q, v], [t, p, v], [v, p, q]][i % 6];
  return [Math.round(r * 255), Math.round(g * 255), Math.round(b * 255)];
}
const CANT_RGB = [150, 150, 150], FLAG_RGB = [70, 70, 70], NONE_RGB = [216, 216, 216];
const COUNT_RGB = [[214, 48, 49], [242, 201, 30], [30, 150, 85]]; // staged by 1, 2, 3 or more (complete)
const SM = { section: null, sourceName: null, map: null, ov: null, overlay: true, kind: "coverage", back: false, zoom: 1 };
const OVS = new Map();
const sectionOf = (sourceName) => sourceName.replace(/\.tiff?$/i, "");
const sectionFile = (section, kind) => kind === "map"
  ? `/ws/review/maps/${encodeURIComponent(section.replace(/^#/, ""))}.png`
  : `/ws/review/sections/${encodeURIComponent(section.replace(/^#/, ""))}.jpg`;
// Decoded pictures are large (about 12 MB each): keep only the latest few.
function keepRecent(cache, n = 6) {
  while (cache.size > n) cache.delete(cache.keys().next().value);
}

// Section maps open fast: after sign-in every section's pictures are fetched
// once in the background (the browser keeps them a day), and resting the
// mouse on a row in "By section" prepares that section.
let sectionsFetched = false;
async function prefetchSections() {
  if (sectionsFetched) return;
  sectionsFetched = true;
  const names = [...new Set(S.tubules.map((t) => sectionOf(t.source_name)))];
  for (const n of names) {
    for (const u of [sectionFile(n, "overview"), sectionFile(n, "map")]) {
      try { const r = await fetch(u); if (r.ok) await r.arrayBuffer(); } catch { /* offline: loaded on open instead */ }
    }
  }
}
function prepareSection(sourceName) {
  const section = sectionOf(sourceName);
  hitMap(section).catch(() => {});
  overviewPixels(section).catch(() => {});
}

function overviewPixels(section) {
  if (!OVS.has(section)) {
    OVS.set(section, (async () => {
      const r = await fetch(sectionFile(section, "overview"));
      if (!r.ok) throw new Error("no overview image for this section (run clickmaps sections)");
      const bmp = await createImageBitmap(await r.blob());
      const c = document.createElement("canvas");
      c.width = bmp.width; c.height = bmp.height;
      const g = c.getContext("2d", { willReadFrequently: true });
      g.drawImage(bmp, 0, 0);
      return { w: bmp.width, h: bmp.height, d: g.getImageData(0, 0, bmp.width, bmp.height).data };
    })());
    OVS.get(section).catch(() => OVS.delete(section));
    keepRecent(OVS);
  }
  return OVS.get(section);
}

// Colour (and numeral) of each tubule of a section, for either kind of map.
function sectionColours(sourceName, kind) {
  const tubs = S.tubules.filter((t) => t.source_name === sourceName);
  const maxLab = Math.max(0, ...tubs.map((t) => t.label));
  const cols = new Array(maxLab + 1).fill(null), text = new Map();
  const c = { maxLab, cols, text, n: 0, staged: 0, mine: 0, byCount: [0, 0, 0], cant: 0 };
  const stg = STG();
  for (const t of tubs) {
    if (!t.recommended) { cols[t.label] = FLAG_RGB; continue; }
    c.n++;
    const own = mineOf(t.tubule_id);
    if (own && own.value) c.mine++;
    if (kind === "mine") {
      if (!own || !own.value) continue;
      if (own.value === "cant_stage") { cols[t.label] = CANT_RGB; c.cant++; continue; }
      const k = stg.indexOf(own.value);
      if (k >= 0) { cols[t.label] = stageRGB(k); text.set(t.label, own.value.replace("II-III", "II")); }
      continue;
    }
    const people = Math.min(peopleOn(t.tubule_id), 3);
    if (!people) continue;
    c.staged++;
    c.byCount[people - 1]++;
    cols[t.label] = COUNT_RGB[people - 1];
  }
  return c;
}

// Paint the section with its tubules tinted and outlined, plus numerals if any.
// map and ov are pixel data of the same size (full size, or scaled for a card).
function paintSection(cv, map, ov, c) {
  const { w, h, d: md } = map, od = ov.d;
  cv.width = w; cv.height = h;
  const g = cv.getContext("2d");
  const img = g.createImageData(w, h), d = img.data;
  const numerals = c.text.size > 0;
  const n1 = c.maxLab + 1;
  const sx = numerals ? new Float64Array(n1) : null, sy = numerals ? new Float64Array(n1) : null, cnt = numerals ? new Float64Array(n1) : null;
  const L = (i) => md[i * 4] + 256 * md[i * 4 + 1];
  for (let y = 0; y < h; y++) {
    for (let x = 0; x < w; x++) {
      const i = y * w + x, j = i * 4, lab = L(i);
      const grey = (od[j] + od[j + 1] + od[j + 2]) / 3;
      let r = 0.35 * od[j] + 0.65 * grey, gg = 0.35 * od[j + 1] + 0.65 * grey, b = 0.35 * od[j + 2] + 0.65 * grey;
      const col = lab && lab <= c.maxLab ? c.cols[lab] : null;
      if (col) { r = 0.45 * r + 0.55 * col[0]; gg = 0.45 * gg + 0.55 * col[1]; b = 0.45 * b + 0.55 * col[2]; }
      if (numerals && lab && lab <= c.maxLab) { sx[lab] += x; sy[lab] += y; cnt[lab]++; }
      const right = x + 1 < w ? L(i + 1) : lab, down = y + 1 < h ? L(i + w) : lab;
      if ((right !== lab || down !== lab) && (lab || right || down)) { r = 255; gg = 255; b = 255; }
      d[j] = r; d[j + 1] = gg; d[j + 2] = b; d[j + 3] = 255;
    }
  }
  g.putImageData(img, 0, 0);
  if (!numerals) return;
  g.font = `bold ${Math.max(10, Math.round(w / 55))}px sans-serif`;
  g.textAlign = "center"; g.textBaseline = "middle"; g.lineJoin = "round";
  g.lineWidth = Math.max(2.5, Math.round(w / 300)); g.strokeStyle = "#fff"; g.fillStyle = "#000";
  for (const [lab, tx] of c.text) {
    if (!cnt[lab]) continue;
    const x = sx[lab] / cnt[lab], y = sy[lab] / cnt[lab];
    g.strokeText(tx, x, y); g.fillText(tx, x, y);
  }
}

function legendMine(lg, c) {
  lg.innerHTML = "";
  const key = (rgb, text) => lg.append(el("span", {}, el("i", { style: `background:rgb(${rgb})` }), text));
  STG().forEach((s, k) => key(stageRGB(k), stageName(s)));
  key(CANT_RGB, "Can't stage" + (c ? `: ${c.cant}` : ""));
  key(NONE_RGB, "Not staged by you" + (c ? `: ${c.n - c.mine}` : ""));
  key(FLAG_RGB, "Flagged crop (not staged)");
}

async function openSectionMap(sourceName, folder, kind = "coverage") {
  const section = sectionOf(sourceName);
  // Clear the previous section at once, so it never shows while this one loads.
  const req = (SM.req || 0) + 1;
  Object.assign(SM, { section, sourceName, folder, kind, map: null, ov: null, req, people: null });
  $("sm-people").hidden = true;
  // Admin (decision 037): who gave which stage, for the hover list.
  const sess = S.session;
  if (sess.admin_key && kind === "coverage") {
    api("/api/admin", { session_id: sess.id, admin_key: sess.admin_key, section: sourceName })
      .then((p) => { if (SM.req === req && S.session === sess) SM.people = p; })
      .catch((e) => toast("Who staged what: " + e.message, true));
  }
  const cv = $("sm-canvas");
  cv.width = 0; cv.height = 0;
  $("sm-title").textContent = section;
  const what = kind === "mine" ? "your own stages (no one else's are shown)" : "how many people have staged it";
  $("sm-eyebrow").textContent = `${isGrading(sourceName) ? "Priority scoring sample" : "Training sample"} · ${what}`;
  $("sm-overlay").parentElement.title = kind === "mine"
    ? "Show the tubule outlines and your stages (key O)" : "Show the tubule outlines and how many people have staged each (key O)";
  $("sm-hover").textContent = kind === "mine" ? "Click a tubule to relabel it, or to stage it, in Annotate." : "Click a tubule to label it in Annotate.";
  $("sm-summary").textContent = "Loading…";
  $("sm-legend").style.visibility = "hidden";
  $("sm").hidden = false;
  const [map, ov] = await Promise.all([hitMap(section), overviewPixels(section)]);
  if (SM.req !== req) return; // another section was opened meanwhile
  if (map.w !== ov.w || map.h !== ov.h) throw new Error("overview and click map sizes differ");
  SM.map = map; SM.ov = ov;
  drawSectionMap();
  $("sm-close").focus();
}
function fitCanvas(cv, w, h) {
  const wrap = cv.parentElement;
  cv.style.height = Math.min(wrap.clientHeight, (wrap.clientWidth * h) / w) * SM.zoom + "px"; // zoom: phones only
  cv.style.width = "auto";
}
// Fit again once the summary and legend are in: they change the room left for the
// map (desktop caps it with max-height anyway; phones zoom it, so need the true fit).
function drawSectionMap() {
  paintSectionMap();
  fitCanvas($("sm-canvas"), SM.map.w, SM.map.h);
}
function paintSectionMap() {
  const { w, h } = SM.map;
  const cv = $("sm-canvas");
  $("sm-legend").style.visibility = SM.overlay ? "" : "hidden"; // keeps its space: same picture size
  if (!SM.overlay) {
    // The section alone: the overview image in full colour, nothing drawn on it.
    cv.width = w; cv.height = h;
    const g0 = cv.getContext("2d"), img0 = g0.createImageData(w, h);
    img0.data.set(SM.ov.d);
    g0.putImageData(img0, 0, 0);
    fitCanvas(cv, w, h);
    $("sm-summary").textContent = "Overlay off: the section as scanned. Press O or tick Overlay to show the tubules again.";
    return;
  }
  const c = sectionColours(SM.sourceName, SM.kind);
  paintSection(cv, SM.map, SM.ov, c);
  fitCanvas(cv, w, h);
  const lg = $("sm-legend");
  if (SM.kind === "mine") {
    $("sm-summary").textContent = `${c.n} accepted tubules: ${c.mine} staged by you (${pct(c.n ? c.mine / c.n : null)}). `
      + "Each numeral is the stage you gave; uncoloured tubules are still to do.";
    legendMine(lg, c);
    return;
  }
  $("sm-summary").textContent = `${c.n} accepted tubules: ${c.staged} staged (${pct(c.n ? c.staged / c.n : null)}), ${c.mine} by you. Green tubules are complete.`;
  lg.innerHTML = "";
  const key = (rgb, text) => lg.append(el("span", {}, el("i", { style: `background:rgb(${rgb})` }), text));
  key(NONE_RGB, `Not staged yet: ${c.n - c.staged}`);
  key(COUNT_RGB[0], `Staged by 1: ${c.byCount[0]}`);
  key(COUNT_RGB[1], `Staged by 2: ${c.byCount[1]}`);
  key(COUNT_RGB[2], `Staged by 3+: ${c.byCount[2]}`);
  key(FLAG_RGB, "Flagged crop (not staged)");
}
async function smTubuleAt(e) {
  const lab = await labelAt(SM.section, $("sm-canvas"), e);
  return lab ? tubuleOf(SM.section, lab) : null;
}
function goAnnotate(t) {
  $("sm").hidden = true;
  SM.back = true; // "Back to the map" in Annotate reopens this map
  setView("annotate");
  $("f-source").value = t.source_folder;
  let note = "";
  if (!matches(t)) { $("f-queue").value = "all"; note = " The list is now “All accepted tubules” because this one was not in your list."; }
  S.current = t.tubule_id;
  buildQueue(true);
  const back = PHONE.matches ? "Tap “Back to the map” to return." : "Press M to go back to the map.";
  toast(`Tubule #${t.label} of ${SM.section}.${note} ${back}`, false, 4500);
}
function reopenMap() {
  if (!SM.sourceName) return;
  openSectionMap(SM.sourceName, SM.folder, SM.kind).catch((e) => toast("Section map: " + e.message, true));
}
function bindSectionMap() {
  const close = () => { $("sm").hidden = true; $("sm-people").hidden = true; };
  $("sm-close").addEventListener("click", close);
  $("sm").addEventListener("click", (e) => { if (e.target === $("sm")) close(); });
  $("map-back").addEventListener("click", reopenMap);
  const setOverlay = (on) => { SM.overlay = on; $("sm-overlay").checked = on; if (SM.map) drawSectionMap(); };
  $("sm-overlay").addEventListener("change", () => setOverlay($("sm-overlay").checked));
  const cv = $("sm-canvas");
  // Phones: + / − zoom the map (tubules are too small to tap at full view); the
  // point in the middle of the view stays there. Pan by scrolling.
  const zoomMap = (f) => {
    const wrap = cv.parentElement, wr = wrap.getBoundingClientRect(), b = cv.getBoundingClientRect();
    const cx = wr.left + wrap.clientWidth / 2, cy = wr.top + wrap.clientHeight / 2;
    const fx = b.width ? (cx - b.left) / b.width : 0.5, fy = b.height ? (cy - b.top) / b.height : 0.5;
    SM.zoom = Math.min(6, Math.max(1, SM.zoom * f));
    $("sm-zoom-out").disabled = SM.zoom <= 1;
    $("sm-zoom-in").disabled = SM.zoom >= 6;
    if (!SM.map) return;
    fitCanvas(cv, SM.map.w, SM.map.h);
    const a = cv.getBoundingClientRect();
    wrap.scrollLeft += a.left + fx * a.width - cx;
    wrap.scrollTop += a.top + fy * a.height - cy;
  };
  $("sm-zoom-in").addEventListener("click", () => zoomMap(1.6));
  $("sm-zoom-out").addEventListener("click", () => zoomMap(1 / 1.6));
  $("sm-zoom-out").disabled = true;
  cv.addEventListener("click", async (e) => {
    const t = await smTubuleAt(e);
    if (!t) { toast("Click inside a tubule."); return; }
    if (!t.recommended) { toast(`Tubule #${t.label} is a flagged crop and is not staged.`); return; }
    goAnnotate(t);
  });
  let busy = false, over = false;
  cv.addEventListener("mouseleave", () => { over = false; $("sm-people").hidden = true; });
  cv.addEventListener("mousemove", async (e) => {
    over = true;
    if (busy) return;
    busy = true;
    try {
      const t = await smTubuleAt(e);
      showPeople(over && !$("sm").hidden ? t : null, e);
      let state;
      if (t && SM.kind === "mine") {
        const own = mineOf(t.tubule_id);
        state = own && own.value ? `your stage ${nameOf(own.value)} · click to relabel` : "not staged by you · click to stage";
      } else if (t) {
        const count = peopleOn(t.tubule_id);
        state = (count ? `staged by ${count} ${count === 1 ? "person" : "people"}` : "not staged yet") + " · click to label";
      }
      $("sm-hover").textContent = !t ? (SM.kind === "mine" ? "Click a tubule to relabel it, or to stage it, in Annotate." : "Click a tubule to label it in Annotate.")
        : !t.recommended ? `#${t.label} · flagged crop (not staged)`
        : `#${t.label} · ${state}`;
    } finally { busy = false; }
  });
  document.addEventListener("keydown", (e) => {
    if ($("sm").hidden) return;
    if (e.key === "Escape") { e.preventDefault(); close(); }
    if (e.key.toLowerCase() === "o" && e.target.tagName !== "INPUT" && !e.ctrlKey && !e.metaKey) { e.preventDefault(); setOverlay(!SM.overlay); }
  });
}

// ---------- My Tubules (staging, owner 2026-11-23; decision 032) ----------
// One card per section you have staged, each showing your own stages as
// numerals. Click a card for the full map; click a tubule there to relabel it
// or to stage one you have not done. Cards are drawn one at a time as they
// scroll into view, from scaled-down copies of the pictures.
const MT = { gen: 0, chain: Promise.resolve(), obs: null, width: 720 };

async function scaledPixels(url, width, labels) {
  const r = await fetch(url);
  if (!r.ok) throw new Error("no map for this section yet");
  // Click maps hold tubule numbers in their colours: no colour conversion, nearest pixel only.
  const bmp = await createImageBitmap(await r.blob(), labels ? { colorSpaceConversion: "none", premultiplyAlpha: "none" } : {});
  const w = Math.min(width, bmp.width), h = Math.round((bmp.height * w) / bmp.width);
  const c = document.createElement("canvas");
  c.width = w; c.height = h;
  const g = c.getContext("2d", { willReadFrequently: true });
  g.imageSmoothingEnabled = !labels;
  if (!labels) g.imageSmoothingQuality = "high";
  g.drawImage(bmp, 0, 0, w, h);
  if (bmp.close) bmp.close();
  return { w, h, d: g.getImageData(0, 0, w, h).data };
}

// Sections in the order of Progress: priority scoring samples, wild type, the rest.
function orderedSections() {
  const seen = new Map();
  for (const t of S.tubules) if (!seen.has(t.source_name)) seen.set(t.source_name, t.source_folder);
  const all = [...seen];
  const grading = (S.cfg.grading_sections || []).filter((n) => seen.has(n)).map((n) => [n, seen.get(n)]);
  const rest = all.filter(([n]) => !isGrading(n));
  const wt = rest.filter(([n]) => isWildType(n)).sort(([a], [b]) => a.localeCompare(b, undefined, { numeric: true }));
  return [...grading, ...wt, ...rest.filter(([n]) => !isWildType(n))];
}

function renderMine() {
  if (!staging()) return;
  const gen = ++MT.gen;
  if (MT.obs) MT.obs.disconnect();
  const grid = $("mine-grid");
  grid.innerHTML = "";
  const showAll = $("mine-all").checked;
  let total = 0, sections = 0;
  const cards = [];
  for (const [name, folder] of orderedSections()) {
    const tubs = S.tubules.filter((t) => t.source_name === name && inPool(t));
    if (!tubs.length) continue;
    const mine = tubs.filter((t) => { const m = mineOf(t.tubule_id); return m && m.value; }).length;
    total += mine; sections += !!mine;
    if (!mine && !showAll) continue;
    const priority = isGrading(name);
    const canvas = el("canvas", { "aria-label": `Your stages on ${sectionOf(name)}` });
    const stat = el("div", { class: "meta", text: `${mine} of ${tubs.length} staged by you (${pct(mine / tubs.length)})` });
    const card = el("button", { class: "mine-card" + (priority ? " priority" : ""), title: "Open the map of your stages" },
      el("h3", { text: sectionOf(name) }), priority ? el("span", { class: "mine-tag", text: "Priority scoring sample" }) : "", canvas, stat);
    card.addEventListener("click", () => openSectionMap(name, folder, "mine").catch((e) => toast("Section map: " + e.message, true)));
    card.dataset.name = name;
    grid.append(card);
    cards.push(card);
  }
  $("mine-lede").textContent = total
    ? `You have staged ${total} tubule(s) on ${sections} section(s). Each numeral is the stage you gave; only your own labels are shown. `
      + "Click a section to open its map, then click a tubule to relabel it, or to stage one you have not done yet."
    : "You have not staged any tubules yet. Tick the box below to see every section and start from its map, or use Annotate.";
  legendMine($("mine-legend"));
  if (!cards.length) { grid.append(el("p", { class: "meta", text: "Nothing to show yet." })); return; }
  MT.obs = new IntersectionObserver((entries) => {
    for (const en of entries) {
      if (!en.isIntersecting) continue;
      MT.obs.unobserve(en.target);
      paintCard(en.target, gen);
    }
  }, { rootMargin: "300px" });
  for (const c of cards) MT.obs.observe(c);
}

function paintCard(card, gen) {
  MT.chain = MT.chain.then(async () => {
    if (gen !== MT.gen) return; // the view was redrawn meanwhile
    const name = card.dataset.name, section = sectionOf(name);
    try {
      const map = await scaledPixels(sectionFile(section, "map"), MT.width, true);
      const ov = await scaledPixels(sectionFile(section, "overview"), MT.width, false);
      if (gen !== MT.gen) return;
      if (map.w !== ov.w || map.h !== ov.h) throw new Error("overview and click map sizes differ");
      const cv = card.querySelector("canvas");
      paintSection(cv, map, ov, sectionColours(name, "mine"));
      cv.style.aspectRatio = `${map.w} / ${map.h}`;
      card.classList.add("painted");
    } catch (e) {
      card.querySelector("canvas").replaceWith(el("p", { class: "meta mine-missing", text: "No map for this section: " + e.message }));
    }
  });
}

// ---------- click a tubule on a panel: grid of that stage, then one tubule (owner, 2026-11-13) ----------
// Read-only. Click maps: review/maps/<section>.png (candidate label = red + 256 * green).
const STG = () => S.cfg.stages.map((c) => c[0]).filter((v) => v !== "cant_stage");
const stageName = (s) => (s || "—").replace("II-III", "II–III");
function cycDist(a, b) {
  const st = STG(), k = st.length, d = Math.abs(st.indexOf(a) - st.indexOf(b)) % k;
  return Math.min(d, k - d);
}
const scoreOf = (p, t) => (!p || !t ? "none" : ["exact", "one"][cycDist(p, t)] || "far");
const SCORE_TEXT = { exact: "correct", one: "1 stage off", far: "2+ stages off", none: "no ground truth" };
const SCORE_COLOUR = { exact: "var(--green-700)", one: "var(--amber)", far: "var(--red)", none: "var(--muted)" };

const MAPS = new Map();
function hitMap(section) {
  if (!MAPS.has(section)) {
    MAPS.set(section, (async () => {
      const r = await fetch(`/ws/review/maps/${encodeURIComponent(section.replace(/^#/, ""))}.png`);
      if (!r.ok) throw new Error("no click map for this section yet");
      const bmp = await createImageBitmap(await r.blob(), { colorSpaceConversion: "none", premultiplyAlpha: "none" });
      const c = document.createElement("canvas");
      c.width = bmp.width; c.height = bmp.height;
      const g = c.getContext("2d", { willReadFrequently: true });
      g.drawImage(bmp, 0, 0);
      return { w: bmp.width, h: bmp.height, d: g.getImageData(0, 0, bmp.width, bmp.height).data };
    })());
    MAPS.get(section).catch(() => MAPS.delete(section));
    keepRecent(MAPS);
  }
  return MAPS.get(section);
}
async function labelAt(section, img, e) {
  const m = await hitMap(section), r = img.getBoundingClientRect();
  const x = Math.floor(((e.clientX - r.left) / r.width) * m.w), y = Math.floor(((e.clientY - r.top) / r.height) * m.h);
  if (x < 0 || y < 0 || x >= m.w || y >= m.h) return 0;
  const i = (y * m.w + x) * 4;
  return m.d[i] + 256 * m.d[i + 1];
}
let TUB_BY_SEC = null;
function tubuleOf(section, label) {
  if (!TUB_BY_SEC) {
    TUB_BY_SEC = new Map();
    for (const t of S.tubules) TUB_BY_SEC.set(t.source_name.replace(/\.tiff?$/i, "") + "|" + t.label, t);
  }
  return TUB_BY_SEC.get(section + "|" + label);
}

// One panel card; clicking a tubule opens the grid for its stage in this panel.
function panelCard(title, sub, src, stat, section, ctxFn) {
  const img = el("img", { src, alt: title, loading: "lazy", title: "Click a tubule to see every tubule of its stage" });
  img.addEventListener("click", async (e) => {
    try {
      const [ctx, label] = await Promise.all([ctxFn(), labelAt(section, img, e)]);
      if (!label) { toast("Click inside a tubule."); return; }
      const st = ctx.stages[label];
      if (!st) { toast(`Tubule #${label} has no stage in this panel (not labelled, flagged crop, or not scored).`); return; }
      openGrid(ctx, st, label);
    } catch (err) { toast("Tubules: " + err.message, true); }
  });
  const full = el("a", { class: "full", href: src, target: "_blank", rel: "noopener", title: "Open this panel full size", text: "⤢" });
  return el("div", { class: "ov-card" }, el("h3", {}, title, full, sub ? el("div", { class: "es-sub", text: sub }) : ""), img, el("div", { class: "stat", text: stat }));
}

// Method overview: stages.json per run and section (all runs share the paper truth).
const ST_CACHE = new Map();
async function runStages(run, section) {
  const key = run + "|" + section;
  if (!ST_CACHE.has(key)) {
    ST_CACHE.set(key, fetch(`/ws/review/${encodeURIComponent(run)}/${encodeURIComponent(section.replace(/^#/, ""))}/stages.json`, { cache: "no-store" })
      .then((r) => (r.ok ? r.json() : null)).catch(() => null));
  }
  return ST_CACHE.get(key);
}
async function methodCtx(runs, section, run, name) {
  const all = await Promise.all(runs.map(async (r) => ({ r, st: await runStages(r.run, section) })));
  const mine = all.find((a) => a.r.run === run).st;
  if (!mine) throw new Error("no per-tubule stages for this run (run clickmaps backfill)");
  const peers = all.filter((a) => a.st).flatMap((a) => Object.entries(a.st.models).map(([n, stg]) => ({ title: n, group: a.r.method, stages: stg })));
  const truthName = "Paper stage";
  const group = runs.find((r) => r.run === run).method;
  return { section, title: name || truthName, group, isTruth: !name, stages: name ? mine.models[name] || {} : mine.truth, truth: mine.truth, truthName, peers };
}
function eyespyCtx(s, models, m) {
  if (!s.truth_stages) throw new Error("no per-tubule stages yet (rebuild the EyeSpy index)");
  const truthName = "Ground truth: " + s.truth_label.replace(/^Ground truth: /, "");
  const peers = models.filter((x) => x.panels[s.section] && x.panels[s.section].stages).map((x) => ({ title: x.name, group: "EyeSpy", stages: x.panels[s.section].stages }));
  return { section: s.section, title: m ? m.name : truthName, group: "EyeSpy", isTruth: !m, stages: m ? m.panels[s.section].stages || {} : s.truth_stages, truth: s.truth_stages, truthName, peers };
}

// ---- grid
const TG = { ctx: null, list: [], focus: null };
function openGrid(ctx, stage, focus) {
  TG.ctx = ctx; TG.focus = focus;
  const present = new Set([...Object.values(ctx.stages), ...Object.values(ctx.truth)]);
  const sel = $("tg-stage");
  sel.innerHTML = "";
  for (const s of STG()) if (present.has(s)) sel.append(el("option", { value: s, text: stageName(s) }));
  sel.value = stage;
  $("tg-by").value = ctx.isTruth ? "truth" : "panel";
  $("tg-by").disabled = ctx.isTruth;
  $("tg-filter").value = "all";
  $("tg-filter").disabled = ctx.isTruth;
  $("tg").hidden = false;
  renderGrid();
  const f = document.querySelector("#tg-grid .tg-card.focus");
  (f || $("tg-close")).focus();
}
function renderGrid() {
  const c = TG.ctx, st = $("tg-stage").value, by = $("tg-by").value, filt = $("tg-filter").value;
  const src = by === "truth" ? c.truth : c.stages;
  const rows = Object.keys(src).filter((k) => src[k] === st).map(Number).map((l) => ({
    l, t: tubuleOf(c.section, l), p: c.stages[l], g: c.truth[l], s: c.isTruth ? "none" : scoreOf(c.stages[l], c.truth[l]),
  })).filter((r) => r.t);
  const n = { exact: 0, one: 0, far: 0, none: 0 };
  for (const r of rows) n[r.s]++;
  const order = { far: 0, one: 1, exact: 2, none: 3 };
  TG.list = rows.filter((r) => filt === "all" || r.s === filt)
    .sort((a, b) => (b.l === TG.focus) - (a.l === TG.focus) || order[a.s] - order[b.s] || a.l - b.l);
  $("tg-eyebrow").textContent = `${c.section} · ${c.title}`;
  $("tg-title").textContent = c.isTruth ? `Stage ${stageName(st)}: ground truth`
    : by === "truth" ? `Ground-truth stage ${stageName(st)}: what this model called them` : `Stage ${stageName(st)} according to this model`;
  const scored = n.exact + n.one + n.far;
  $("tg-summary").textContent = c.isTruth ? `${rows.length} tubules (${c.truthName}).`
    : `${rows.length} tubules. Against ${c.truthName.replace(/^Ground truth: /, "the ground truth, ")}: ${n.exact} correct (${pct(scored ? n.exact / scored : null)}), `
      + `${n.one} one stage off, ${n.far} two or more off${n.none ? `, ${n.none} without ground truth` : ""}. Wrong ones first.`;
  const grid = $("tg-grid");
  grid.innerHTML = "";
  grid.classList.toggle("no-outline", !$("tg-outline").checked);
  TG.list.forEach((r, i) => {
    const thumb = el("div", { class: "thumb" },
      el("img", { src: "/ws/" + r.t.image, alt: `Tubule ${r.l}`, loading: "lazy" }),
      el("img", { class: "ol", src: "/ws/" + r.t.outline, alt: "", loading: "lazy" }));
    if (!c.isTruth) thumb.append(el("span", { class: "badge", text: SCORE_TEXT[r.s] }));
    const meta = el("div", { class: "meta" }, el("span", { text: `#${r.l}` }),
      el("span", {}, c.isTruth ? "" : "Model ", el("b", { text: stageName(c.isTruth ? r.g : r.p) }), c.isTruth ? "" : " · truth ", c.isTruth ? "" : el("b", { text: stageName(r.g) })));
    const card = el("button", { class: "tg-card" + (r.l === TG.focus ? " focus" : ""), "data-s": c.isTruth ? "none" : r.s, title: "View full size" }, thumb, meta);
    card.addEventListener("click", () => openTubule(i));
    grid.append(card);
  });
  if (!TG.list.length) grid.append(el("p", { class: "meta", text: "No tubules in this group." }));
}
const closeGrid = () => { $("tg").hidden = true; };

// ---- single tubule
const TV = { i: 0, view: { s: 1, x: 0, y: 0 } };
function tvApply() { const v = TV.view; $("tv-stage").style.transform = `translate(${v.x}px, ${v.y}px) scale(${v.s})`; }
function tvReset() { TV.view = { s: 1, x: 0, y: 0 }; tvApply(); }
function openTubule(i) { TV.i = i; $("tv").hidden = false; renderTubule(); $("tv-close").focus(); }
function renderTubule() {
  const r = TG.list[TV.i], c = TG.ctx, t = r.t;
  tvReset();
  $("tv-img").src = "/ws/" + t.image;
  $("tv-outline").src = "/ws/" + t.outline;
  $("tv-eyebrow").textContent = c.section;
  $("tv-title").textContent = `Tubule #${r.l}`;
  const meta = $("tv-meta");
  meta.innerHTML = "";
  meta.append(el("div", {}, "Opened from ", el("b", { text: c.title })),
    el("div", { text: t.recommended ? "Accepted crop" : `Flagged crop${t.flags ? ": " + t.flags : ""}` }));
  const tb = $("tv-table");
  tb.innerHTML = "";
  tb.append(el("tr", {}, el("th", { text: "Source" }), el("th", { text: "Stage" })));
  tb.append(el("tr", { class: c.isTruth ? "current" : "" }, el("td", { text: c.truthName }), el("td", {}, el("b", { text: stageName(r.g) }))));
  const groups = new Set(c.peers.map((p) => p.group)).size;
  for (const p of c.peers) {
    const st = p.stages[r.l], sc = scoreOf(st, r.g);
    tb.append(el("tr", { class: !c.isTruth && p.title === c.title && p.group === c.group ? "current" : "", title: st ? SCORE_TEXT[sc] : "not staged" },
      el("td", {}, p.title, groups > 1 ? el("small", { text: p.group }) : ""), el("td", {}, el("i", { style: `background:${st ? SCORE_COLOUR[sc] : "transparent"}` }), stageName(st))));
  }
  $("tv-pos").textContent = `${TV.i + 1} / ${TG.list.length}`;
  $("tv-prev").disabled = TV.i === 0;
  $("tv-next").disabled = TV.i >= TG.list.length - 1;
}
function stepTubule(d) {
  const i = TV.i + d;
  if (i >= 0 && i < TG.list.length) { TV.i = i; renderTubule(); }
}
const closeTubule = () => { $("tv").hidden = true; const f = document.querySelectorAll("#tg-grid .tg-card")[TV.i]; if (f) f.focus(); };

function bindTubuleViews() {
  $("tg-close").addEventListener("click", closeGrid);
  for (const id of ["tg-stage", "tg-by", "tg-filter"]) $(id).addEventListener("change", () => { TG.focus = null; renderGrid(); });
  $("tg-outline").addEventListener("change", () => $("tg-grid").classList.toggle("no-outline", !$("tg-outline").checked));
  $("tg").addEventListener("click", (e) => { if (e.target === $("tg")) closeGrid(); });
  $("tv").addEventListener("click", (e) => { if (e.target === $("tv")) closeTubule(); });
  $("tv-close").addEventListener("click", closeTubule);
  $("tv-prev").addEventListener("click", () => stepTubule(-1));
  $("tv-next").addEventListener("click", () => stepTubule(1));
  const vw = $("tv-viewer");
  vw.addEventListener("wheel", (e) => {
    e.preventDefault();
    const r = vw.getBoundingClientRect(), v = TV.view;
    const s = Math.min(8, Math.max(1, v.s * Math.exp(-e.deltaY * 0.0015)));
    const px = e.clientX - r.left, py = e.clientY - r.top;
    v.x = px - ((px - v.x) * s) / v.s; v.y = py - ((py - v.y) * s) / v.s; v.s = s;
    if (s === 1) { v.x = 0; v.y = 0; }
    tvApply();
  }, { passive: false });
  let drag = null;
  vw.addEventListener("mousedown", (e) => { drag = { x: e.clientX - TV.view.x, y: e.clientY - TV.view.y }; vw.classList.add("dragging"); });
  window.addEventListener("mousemove", (e) => { if (drag) { TV.view.x = e.clientX - drag.x; TV.view.y = e.clientY - drag.y; tvApply(); } });
  window.addEventListener("mouseup", () => { drag = null; vw.classList.remove("dragging"); });
  vw.addEventListener("dblclick", () => { if (!fromTouch(vw)) tvReset(); });
  touchViewer(vw, () => TV.view, tvApply, tvReset, () => vw.classList.toggle("no-outline"));
  document.addEventListener("keydown", (e) => {
    if (e.target.tagName === "SELECT" || e.target.tagName === "INPUT") { if (e.key === "Escape") e.target.blur(); else return; }
    if (!$("tv").hidden) {
      const k = e.key.toLowerCase();
      if (k === "escape") closeTubule();
      else if (k === "arrowleft") stepTubule(-1);
      else if (k === "arrowright") stepTubule(1);
      else if (k === "o") { vw.classList.toggle("no-outline"); syncOutlineButton(vw); }
      else return;
      e.preventDefault();
    } else if (!$("tg").hidden && e.key === "Escape") { e.preventDefault(); closeGrid(); }
  });
}

function renderHelp() {
  const rows = review()
    ? [["1", "Stage I"], ["2 or 3", "Stage II–III"], ["4 … 9", "Stages IV … IX"], ["0", "Stage X"], ["-", "Stage XI"], ["=", "Stage XII"],
       ["B", "Can't stage / bad crop"]]
    : staging()
    ? [["1", "Stage I"], ["2 or 3", "Stage II–III"], ["4 … 9", "Stages IV … IX"], ["0", "Stage X"], ["-", "Stage XI"], ["=", "Stage XII"],
       ["B", "Can't stage / bad crop"], ["T", "Paper reading matches the handwriting"], ["F, then a stage key", "Correct the paper reading"],
       ["M", "Back to the section map, after opening a tubule from one"]]
    : S.cfg.verdicts.map((v) => [v[2], v[1]]);
  rows.push(["→ or Space", "Skip to the next tubule"], ["←", "Go back one"], ["Delete", "Clear your label"], ["O", "Outline on/off"],
    ["Mouse wheel / drag", "Zoom / pan; double-click resets"]);
  if (PHONE.matches || matchMedia("(pointer: coarse)").matches) {
    rows.push(["Touch", "Tap a button to label. Pinch or double-tap to zoom, drag to pan; + − ⟲ ◯ on the picture zoom, reset and switch the outline"]);
  }
  const t = el("table");
  for (const [k, d] of rows) t.append(el("tr", {}, el("td", {}, el("kbd", { text: k })), el("td", { text: d })));
  $("help-keys").innerHTML = "";
  $("help-keys").append(t);
}

// ---------- boot ----------
async function boot() {
  // Start works only once the tubule list is in (a few MB over the internet):
  // say so rather than ignore clicks.
  for (const b of [$("start"), $("start-guest")]) { b.disabled = true; b.dataset.text = b.textContent; b.textContent = "Loading…"; }
  S.cfg = await api("/api/config");
  $("version").textContent = "v" + S.cfg.version;
  $("backup-state").textContent = `Backups every ${S.cfg.backup_minutes} min`;
  S.tubules = await api("/api/tubules");
  S.byId = new Map(S.tubules.map((t) => [t.tubule_id, t]));
  $("start").addEventListener("click", login);
  $("start-guest").addEventListener("click", loginGuest);
  for (const b of [$("start"), $("start-guest")]) { b.disabled = false; b.textContent = b.dataset.text; }
  $("guest-save-ok").addEventListener("click", saveGuestLabels);
  $("guest-save-discard").addEventListener("click", discardGuest);
  $("guest-save-cancel").addEventListener("click", () => { $("guest-save").hidden = true; });
  $("guest-name").addEventListener("keydown", (e) => {
    if (e.key === "Enter") saveGuestLabels();
    if (e.key === "Escape") $("guest-save").hidden = true;
  });
  $("name").addEventListener("keydown", (e) => { if (e.key === "Enter") login(); });
  $("logout").addEventListener("click", logout);
  $("menu-toggle").addEventListener("click", () => setMenu(!document.querySelector(".sidebar").classList.contains("menu-open")));
  document.addEventListener("keydown", (e) => {
    if (e.key === "Escape" && document.querySelector(".sidebar.menu-open")) { setMenu(false); $("menu-toggle").focus(); }
  });
  $("toast").addEventListener("click", () => { $("toast").hidden = true; });
  $("prev").addEventListener("click", () => advance(-1));
  $("next").addEventListener("click", () => advance(1));
  $("clear").addEventListener("click", clearMine);
  $("paper-ok").addEventListener("click", confirmTranscription);
  $("paper-fix").addEventListener("click", () => { S.fixing = true; $("paper-fixing").hidden = false; });
  $("f-source").addEventListener("change", () => { SM.back = false; $("map-back").hidden = true; buildQueue(); });
  $("mine-all").addEventListener("change", renderMine);
  $("f-queue").addEventListener("change", () => buildQueue());
  $("ov-section").addEventListener("change", () => renderOverview());
  $("ov-show").addEventListener("change", () => renderOverview());
  for (const b of document.querySelectorAll(".ov-tab")) b.addEventListener("click", () => { closeVersion(); renderOverviewTab(b.dataset.tab); });
  $("es-show").addEventListener("change", () => renderEyeSpy());
  $("admin-refresh").addEventListener("click", renderAdmin);
  $("name").addEventListener("input", () => { if (!$("password-row").hidden) askPassword(false); });
  $("password").addEventListener("keydown", (e) => { if (e.key === "Enter") login(); });
  const pickSection = (e) => {
    store.set("es-section", e.target.value);
    $("es-section").value = $("ev-section").value = e.target.value;
    renderEyeSpy();
    if (ES.version !== null) renderVersion();
  };
  $("es-section").addEventListener("change", pickSection);
  $("ev-section").addEventListener("change", pickSection);
  $("ev-close").addEventListener("click", closeVersion);
  $("ev").addEventListener("click", (e) => { if (e.target === $("ev")) closeVersion(); });
  // Capture: runs before the tubule grid's own Esc, so one Esc closes only the window on top.
  document.addEventListener("keydown", (e) => {
    if (e.key === "Escape" && !$("ev").hidden && $("tg").hidden && $("tv").hidden) { e.preventDefault(); closeVersion(); }
  }, true);
  window.addEventListener("popstate", () => {
    if ($("view-overview").hidden) return;
    const v = hashVersion();
    if (v === null) { ES.version = null; $("ev").hidden = true; return; }
    ES.version = v;
    renderOverviewTab("eyespy");
  });
  bindSegGrid();
  bindSectionMap();
  bindTubuleViews();
  $("rv-blind").addEventListener("change", (e) => { S.blind = e.target.checked; store.set("blind", S.blind); renderSide(); });
  for (const b of document.querySelectorAll(".nav-item[data-view]")) b.addEventListener("click", () => { closeVersion(); setView(b.dataset.view); });
  if (store.get("updated")) { store.del("updated"); toast("The page was updated. Please log in again.", false, 12000); }
  // Resume an open session after a reload (sessionStorage) or from #session=ID.
  const hashId = (location.hash.match(/session=(\d+)/) || [])[1];
  const savedId = hashId || (store.get("session") || {}).id;
  if (savedId) {
    try {
      const key = (store.get("session") || {}).admin_key;
      await startSession(key && !hashId ? await api("/api/session", { session_id: savedId, admin_key: key }) : await api("/api/session?id=" + savedId), true);
      const v = (location.hash.match(/view=(\w+)/) || [])[1];
      const tab = (location.hash.match(/tab=(\w+)/) || [])[1]; // e.g. #view=overview&tab=eyespy
      if (tab) store.set("ov-tab", tab);
      if (review()) ES.version = hashVersion(); // &version=3 opens that version's popup
      if (v && $("view-" + v) && !(v === "overview" && !review()) && !(v === "mine" && !staging()) && !(v === "admin" && !S.session.admin_key)) setView(v);
      return;
    } catch { /* ended */ }
  }
  showLogin();
}
boot().catch((e) => { document.body.prepend(el("div", { class: "inline-error", text: "Could not start: " + e.message })); });
