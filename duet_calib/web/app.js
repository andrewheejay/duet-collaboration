/* Duet calibration dashboard. No build step, no dependencies. */
"use strict";

const $ = (sel, el = document) => el.querySelector(sel);
const esc = (v) => String(v ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
const fmt = (v, d = 2) => (v === null || v === undefined || Number.isNaN(v) ? "–" : Number(v).toFixed(d));

let STATE = null;
let route = { name: "fleet" };
let headsetCache = {};
let FOOTAGE = null;

/* ---------------------------------------------------------------- icons */
const ICON = {
  check: '<path d="M3.5 8.5l3 3 6-7" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"/>',
  x: '<path d="M4.5 4.5l7 7m0-7l-7 7" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round"/>',
  clock: '<circle cx="8" cy="8" r="6" fill="none" stroke="currentColor" stroke-width="1.8"/><path d="M8 5v3.3l2.2 1.4" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round"/>',
  alert: '<path d="M8 2.2l6.2 11H1.8z" fill="none" stroke="currentColor" stroke-width="1.7" stroke-linejoin="round"/><path d="M8 6.5v3" stroke="currentColor" stroke-width="1.8" stroke-linecap="round"/><circle cx="8" cy="11.6" r=".9" fill="currentColor"/>',
  dot: '<circle cx="8" cy="8" r="3.5" fill="currentColor"/>',
  spin: '<path d="M8 2a6 6 0 1 1-6 6" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round"><animateTransform attributeName="transform" type="rotate" from="0 8 8" to="360 8 8" dur="0.9s" repeatCount="indefinite"/></path>',
  redo: '<path d="M12.3 6.2A5 5 0 1 0 12.8 9.6" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round"/><path d="M12.8 2.6v3.8H9" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"/>',
  up: '<path d="M8 12V4m-3.5 3.5L8 4l3.5 3.5" fill="none" stroke="currentColor" stroke-width="1.9" stroke-linecap="round" stroke-linejoin="round"/>',
};
const icon = (name) => `<svg viewBox="0 0 16 16" aria-hidden="true">${ICON[name]}</svg>`;
const pill = (tone, iconName, label, big) => `<span class="pill s-${tone}${big ? " big" : ""}">${icon(iconName)}${esc(label)}</span>`;

const HEADSET_TONE = { ready: ["good", "check"], due: ["warning", "clock"], redo: ["warning", "redo"], recalibrate: ["critical", "x"], uncalibrated: ["serious", "alert"] };
const WINDOW_TONE = {
  certified: ["good", "check", "Certified"], affected: ["critical", "x", "Affected"], unverified: ["warning", "alert", "Unverified"],
  open: ["neutral", "dot", "Open"], uncalibrated: ["serious", "alert", "Uncalibrated"],
};
const KIND_LABEL = { calib: "Full calibration", check: "Drift check", sync: "Pair sync", pose: "Pair pose check", work: "Work footage" };

function sessionPill(s) {
  // The backend sends every state it can emit (fleet.SESSION_STATES); anything
  // else is shown neutrally with its own name, never as a failure.
  const known = ((STATE && STATE.session_states) || {})[s.state];
  if (known) return pill(known[0], known[1], known[2]);
  if (s.state === "done") {
    if (s.result && s.result.passed) return pill("good", "check", "Pass");
    // A capture that measured nothing is a retry, not a failure (same rule as the headset page).
    if (s.result && s.result.fix === "redo") return pill("neutral", "redo", "Retry");
    return pill("critical", "x", "Fail");
  }
  return pill("neutral", "dot", s.state || "Unknown");
}
const hasMeasurement = (r) => (r.measured !== undefined ? !!r.measured : r.rotation_drift_deg !== undefined);

/* ----------------------------------------------------------------- time */
function ago(iso) {
  if (!iso) return "never";
  const s = (Date.now() - new Date(iso).getTime()) / 1000;
  if (s < 90) return "just now";
  if (s < 5400) return `${Math.round(s / 60)} min ago`;
  if (s < 172800) return `${Math.round(s / 3600)} h ago`;
  return `${Math.round(s / 86400)} days ago`;
}
const when = (iso) => (iso ? new Date(iso).toLocaleString([], { month: "short", day: "numeric", hour: "2-digit", minute: "2-digit" }) : "–");
const hrs = (h) => (h >= 10 ? h.toFixed(0) : h.toFixed(1)) + " h";

/* ------------------------------------------------------------------ api */
async function api(path, opts = {}) {
  const r = await fetch(path, { headers: { "Content-Type": "application/json" }, ...opts });
  const body = await r.json().catch(() => ({}));
  if (!r.ok) throw new Error(body.error || r.statusText);
  return body;
}
function toast(msg) {
  const t = $("#toast");
  t.textContent = msg;
  t.hidden = false;
  clearTimeout(toast._t);
  toast._t = setTimeout(() => (t.hidden = true), 3200);
}
async function runSession(key) {
  try {
    await api("/api/run", { method: "POST", body: JSON.stringify({ key }) });
    toast("Queued");
    refresh();
  } catch (e) {
    toast(e.message);
  }
}

/* --------------------------------------------------------------- tooltip */
document.addEventListener("mouseover", (e) => {
  const el = e.target.closest("[data-tip]");
  const tip = $("#tip");
  if (!el) return void (tip.hidden = true);
  tip.innerHTML = el.dataset.tip;
  tip.hidden = false;
});
document.addEventListener("mousemove", (e) => {
  const tip = $("#tip");
  if (tip.hidden) return;
  const x = Math.min(e.clientX + 14, window.innerWidth - tip.offsetWidth - 8);
  const y = e.clientY + 16 + tip.offsetHeight > window.innerHeight ? e.clientY - tip.offsetHeight - 10 : e.clientY + 16;
  tip.style.left = x + "px";
  tip.style.top = y + "px";
});
document.addEventListener("click", (e) => {
  const b = e.target.closest("[data-run]");
  if (b) { b.disabled = true; runSession(b.dataset.run); }
});

/* ---------------------------------------------------------------- views */
function viewFleet() {
  const hs = STATE.headsets;
  const count = (c) => hs.filter((h) => h.status.code === c).length;
  const running = STATE.sessions.filter((s) => s.state === "running" || s.state === "queued");
  if (!hs.length) {
    return `<div class="card empty"><h2>No headsets yet</h2>
      <p>Clips the dock uploads to <code>${esc(STATE.inbox)}</code> show up here once they are processed.</p>
      <p class="small">To try it with synthetic data: <code>duetcal demo-fleet --inbox ${esc(STATE.inbox)}</code></p>
      <p><a href="#/setup">Setup and file naming</a></p></div>`;
  }
  const order = { recalibrate: 0, uncalibrated: 1, redo: 2, due: 3, ready: 4 };
  const sorted = [...hs].sort((a, b) => order[a.status.code] - order[b.status.code] || a.serial.localeCompare(b.serial));
  return `
  <div class="page-head"><div><h1>Fleet</h1><p>Can each headset record data a buyer will accept, right now?</p></div>
    <a class="btn" href="/kiosk" target="_blank" rel="noopener">Open worker screen</a></div>
  <div class="strip">
    ${stat("Ready to record", count("ready"), "good", "check")}
    ${stat("Check due or redo", count("due") + count("redo"), "warning", "clock")}
    ${stat("Recalibrate", count("recalibrate"), "critical", "x")}
    ${stat("Not calibrated", count("uncalibrated"), "serious", "alert")}
  </div>
  ${running.length ? `<div class="card" style="margin-bottom:20px"><h2>Processing uploads</h2>${running.map(jobRow).join("")}</div>` : ""}
  <div class="fleet">${sorted.map(headsetCard).join("")}</div>`;
}
function stat(label, n, tone, ic) {
  return `<div class="stat">${pill(tone, ic, label)}<div class="v">${n}</div></div>`;
}
function jobRow(s) {
  const j = s.job || {};
  return `<div class="row" style="margin-top:10px"><span class="mono" style="min-width:230px">${esc(KIND_LABEL[s.kind])} · ${esc(s.serials.join(" + "))}</span>
    <div class="bar" style="flex:1"><i style="width:${Math.round((j.fraction || 0) * 100)}%"></i></div>
    <span class="small muted" style="min-width:280px">${esc(j.message || "")}</span></div>`;
}
function headsetCard(h) {
  const [tone, ic] = HEADSET_TONE[h.status.code];
  const lc = h.last_check;
  const hours = h.hours || {};
  const hourBits = ["certified", "affected", "unverified"].filter((k) => hours[k] > 0.01)
    .map((k) => `${hrs(hours[k])} ${k}`).join(" · ");
  return `<a class="hs c-${tone}" href="#/headset/${encodeURIComponent(h.serial)}">
    <div class="row" style="justify-content:space-between"><span class="serial">${esc(h.serial)}</span>${pill(tone, ic, h.status.label)}</div>
    <div class="action">${esc(h.status.action)}</div>
    <dl>
      <dt>Baseline</dt><dd>${h.baseline_mm ? fmt(h.baseline_mm) + " mm" : "–"}</dd>
      <dt>Last check</dt><dd>${lc ? `${ago(lc._meta.recorded_utc)} · ${lc.passed ? "pass" : "fail"}${hasMeasurement(lc) ? ` · ${fmt(lc.rotation_drift_deg, 3)}°` : ""}` : "none"}</dd>
      <dt>Hours</dt><dd>${hourBits || "–"}</dd>
    </dl>
    ${h.status.warnings.length ? `<div class="small" style="margin-top:10px;color:var(--warning-ink)">${icon("alert").replace("<svg", '<svg style="width:12px;height:12px;vertical-align:-1px"')} ${esc(h.status.warnings[0])}</div>` : ""}
  </a>`;
}

/* -------------------------------------------------------------- headset */
function viewHeadset(serial) {
  const d = headsetCache[serial];
  if (!d) return `<p class="muted">Loading ${esc(serial)}…</p>`;
  const [tone, ic] = HEADSET_TONE[d.status.code];
  const reps = d.reports;
  const cals = reps.filter((r) => r._meta.kind === "calib");
  const checks = reps.filter((r) => r._meta.kind === "check");
  const cal = [...cals].reverse().find((r) => r.passed) || cals[cals.length - 1];
  return `
  <div class="page-head"><div><p class="small"><a href="#/">Fleet</a> /</p><h1 class="mono">${esc(serial)}</h1></div>
    <div class="row no-print">
      <a class="btn" href="/api/headsets/${encodeURIComponent(serial)}/certificate">Download certificate (JSON)</a>
      <button class="btn" onclick="window.print()">Print</button>
    </div></div>
  <div class="stack">
    <div class="banner s-${tone}">${pill(tone, ic, d.status.label, true)}<div><div class="what">${esc(d.status.action)}</div>
      ${d.status.warnings.length ? `<ul class="warn-list">${d.status.warnings.map((w) => `<li>${esc(w)}</li>`).join("")}</ul>` : ""}</div></div>
    ${d.pending.length ? `<div class="card no-print"><h2>In the inbox</h2>${sessionTable(d.pending, false)}</div>` : ""}
    ${windowsCard(d.windows)}
    <div class="grid cols-2">
      ${cal ? calibrationCard(serial, cal) : `<div class="card"><h2>Calibration</h2><p class="muted">No calibration yet. Record the six-pose board session and dock the headset.</p></div>`}
      ${driftCard(checks)}
    </div>
    ${checksCard(serial, checks)}
    ${reportsCard(serial, reps)}
  </div>`;
}

function windowsCard(ws) {
  if (!ws.length) return "";
  const t0 = new Date(ws[0].start).getTime();
  const t1 = new Date(ws[ws.length - 1].end).getTime();
  const span = Math.max(t1 - t0, 1);
  const totals = {};
  ws.forEach((w) => (totals[w.status] = (totals[w.status] || 0) + (new Date(w.end) - new Date(w.start)) / 3.6e6));
  const segs = ws.map((w) => {
    const dur = (new Date(w.end) - new Date(w.start)) / 3.6e6;
    const pct = ((new Date(w.end) - new Date(w.start)) / span) * 100;
    const [, , label] = WINDOW_TONE[w.status];
    const tip = `<b>${esc(label)}</b> · ${hrs(dur)}<br>${esc(when(w.start))} → ${esc(when(w.end))}<br>${esc(w.reason)}`;
    return `<div class="seg ${w.status}" style="flex:${Math.max(pct, 0.6)}" data-tip="${esc(tip)}">${pct > 9 ? esc(label) : ""}</div>`;
  }).join("");
  const rows = ws.map((w) => {
    const [tone, ic, label] = WINDOW_TONE[w.status];
    return `<tr><td>${pill(tone, ic, label)}</td><td class="num">${esc(when(w.start))}</td><td class="num">${w.end_event ? esc(when(w.end)) : "now"}</td>
      <td class="num">${hrs((new Date(w.end) - new Date(w.start)) / 3.6e6)}</td><td>${esc(w.reason)}</td>
      <td class="mono small">${esc(w.calibration_id || "–")}</td></tr>`;
  }).reverse().join("");
  return `<div class="card"><h2>Which recorded hours are purchasable</h2>
    <p class="muted small" style="margin-top:-6px">Each window runs from one check to the next. Recordings inside a certified window were made with both cameras verified at both ends.</p>
    <div class="timeline" role="img" aria-label="Timeline of calibration windows">${segs}</div>
    <div class="axis"><span>${esc(when(ws[0].start))}</span><span>now</span></div>
    <div class="legend">${Object.entries(WINDOW_TONE).filter(([k]) => totals[k]).map(([k, [tone, , label]]) =>
      `<span><i class="seg ${k}" style="display:inline-block"></i>${label} ${hrs(totals[k])}</span>`).join("")}</div>
    <details style="margin-top:12px"><summary class="small muted" style="cursor:pointer">Table view</summary>
    <table style="margin-top:8px"><thead><tr><th>Status</th><th class="num">From</th><th class="num">To</th><th class="num">Length</th><th>Why</th><th>Calibration</th></tr></thead>
    <tbody>${rows}</tbody></table></details></div>`;
}

function mark(ok) { return ok ? `<span class="ok-mark">${icon("check").replace("<svg", '<svg style="width:13px;height:13px;vertical-align:-2px"')} ok</span>` : `<span class="bad-mark">${icon("x").replace("<svg", '<svg style="width:13px;height:13px;vertical-align:-2px"')} over</span>`; }

function calibrationCard(serial, c) {
  const th = c.thresholds || {};
  const st = c.stereo || {};
  const cov = Math.min(c.left?.coverage ?? 0, c.right?.coverage ?? 0);
  const pr = c.pairing || {};
  const dropped = (pr.left_frames_without_partner || 0) + (pr.right_frames_without_partner || 0);
  const base = th.baseline_mm;
  const row = (name, val, limit, ok) => `<tr><td>${name}</td><td class="num">${val}</td><td class="num muted">${limit}</td><td>${ok === null ? "" : mark(ok)}</td></tr>`;
  return `<div class="card"><div class="row" style="justify-content:space-between"><h2 style="margin:0">Calibration in use</h2>
      <a class="btn sm no-print" href="/api/reports/${encodeURIComponent(serial)}/${encodeURIComponent(c._meta.id)}">Download JSON</a></div>
    <p class="small muted">Recorded ${esc(when(c._meta.recorded_utc))} · ${esc(c.model || "")} lens model · ${c.passed ? "passed" : "<b>failed</b>"}
      ${c._meta.measured_square_mm ? ` · square ${fmt(c._meta.measured_square_mm, 2)} mm (measured)` : " · square size not measured"}</p>
    ${c.reasons && c.reasons.length ? `<ul class="reasons">${c.reasons.map((r) => `<li>${esc(r)}</li>`).join("")}</ul>` : ""}
    <table class="metrics"><thead><tr><th>Measure</th><th class="num">Value</th><th class="num">Limit</th><th></th></tr></thead><tbody>
      ${base ? row("Baseline (camera spacing)", fmt(st.baseline_mm) + " mm", `${base[0]} ± ${base[1]} mm`, Math.abs(st.baseline_mm - base[0]) <= base[1])
             : row("Baseline (camera spacing)", fmt(st.baseline_mm) + " mm", "–", null)}
      ${row("Left camera error", fmt(c.left?.rms_px) + " px", "≤ " + th.max_mono_rms_px, c.left?.rms_px <= th.max_mono_rms_px)}
      ${row("Right camera error", fmt(c.right?.rms_px) + " px", "≤ " + th.max_mono_rms_px, c.right?.rms_px <= th.max_mono_rms_px)}
      ${row("Stereo error", fmt(st.rms_px) + " px", "≤ " + th.max_stereo_rms_px, st.rms_px <= th.max_stereo_rms_px)}
      ${row("Rectified row mismatch", fmt(st.epipolar_median_px) + " px", "≤ " + th.max_epipolar_px, st.epipolar_median_px <= th.max_epipolar_px)}
      ${row("Image coverage", Math.round(cov * 100) + "%", "≥ " + Math.round(th.min_coverage * 100) + "%", cov >= th.min_coverage)}
      ${row("Stereo views", st.views ?? "–", "≥ " + th.min_views, (st.views ?? 0) >= th.min_views)}
      ${row("Frames dropped", dropped, pr.paired_by === "timestamp" ? "skipped by timestamp" : "paired by number", pr.paired_by === "timestamp" || dropped === 0)}
      ${row("Left/right skew (max)", pr.lr_skew_max_ms == null ? "–" : fmt(pr.lr_skew_max_ms) + " ms", "≤ 1 ms", pr.lr_skew_max_ms == null ? null : pr.lr_skew_max_ms <= 1)}
    </tbody></table></div>`;
}

function chart(points, { limit, unit, digits, title, symmetric }) {
  if (!points.length) return `<p class="muted small">No checks yet.</p>`;
  const W = 520, H = 180, L = 44, R = 70, T = 12, B = 26;
  const vals = points.map((p) => p.y);
  let hi = Math.max(limit * 1.4, ...vals.map(Math.abs)) * 1.05;
  let lo = symmetric ? -hi : 0;
  const x = (i) => L + (points.length === 1 ? (W - L - R) / 2 : (i * (W - L - R)) / (points.length - 1));
  const y = (v) => T + ((hi - v) * (H - T - B)) / (hi - lo);
  const ticks = [lo, (lo + hi) / 2, hi].map((v) => `<line class="grid-line" x1="${L}" x2="${W - R}" y1="${y(v)}" y2="${y(v)}"/>
    <text class="axis-text" x="${L - 6}" y="${y(v) + 4}" text-anchor="end">${v.toFixed(digits)}</text>`).join("");
  const lims = (symmetric ? [limit, -limit] : [limit]).map((l, k) => `<line class="limit" x1="${L}" x2="${W - R}" y1="${y(l)}" y2="${y(l)}"/>
    ${k === 0 ? `<text class="limit-text" x="${W - R + 6}" y="${y(l) + 4}">limit ${l.toFixed(digits)}${unit}</text>` : ""}`).join("");
  const path = points.map((p, i) => `${i ? "L" : "M"}${x(i).toFixed(1)},${y(p.y).toFixed(1)}`).join("");
  const dots = points.map((p, i) => {
    p = { ...p, fail: Math.abs(p.y) > limit };  // flag this measure only, not the whole check
    const tip = `<b>${esc(p.label)}</b><br>${esc(title)}: ${p.y.toFixed(digits)}${unit}<br>${p.fail ? "over the limit" : "within the limit"} of ${limit}${unit}`;
    return `<circle class="pt${p.fail ? " fail" : ""}" cx="${x(i)}" cy="${y(p.y)}" r="4.5"/>
      ${p.fail ? `<text class="limit-text" x="${x(i)}" y="${y(p.y) - 10}" text-anchor="middle">✕ over</text>` : ""}
      <circle class="hit" cx="${x(i)}" cy="${y(p.y)}" r="13" data-tip="${esc(tip)}"/>`;
  }).join("");
  const xl = points.map((p, i) => (points.length <= 8 || i % Math.ceil(points.length / 8) === 0)
    ? `<text class="axis-text" x="${x(i)}" y="${H - 6}" text-anchor="middle">${esc(p.short)}</text>` : "").join("");
  return `<div class="chart"><svg viewBox="0 0 ${W} ${H}" role="img" aria-label="${esc(title)} per check">${ticks}${lims}
    <path class="series" d="${path}"/>${dots}${xl}</svg></div>`;
}

function driftCard(checks) {
  const scored = checks.filter(hasMeasurement);
  const pts = (f) => scored.map((c) => ({
    y: f(c), label: `${when(c._meta.recorded_utc)}${c._meta.tag ? " · " + c._meta.tag : ""}`,
    short: new Date(c._meta.recorded_utc).toLocaleDateString([], { month: "numeric", day: "numeric" }) + (c._meta.tag ? " " + c._meta.tag.slice(0, 8) : ""),
  }));
  const th = (scored[0] && scored[0].thresholds) || { max_rotation_drift_deg: 0.1, max_baseline_drift_mm: 1.0 };
  return `<div class="card"><h2>Drift since calibration</h2>
    <h3>Rotation between the cameras (°)</h3>
    ${chart(pts((c) => c.rotation_drift_deg), { limit: th.max_rotation_drift_deg, unit: "°", digits: 2, title: "Rotation drift" })}
    <h3 style="margin-top:14px">Baseline change (mm)</h3>
    ${chart(pts((c) => c.baseline_mm_now - c.baseline_mm_saved), { limit: th.max_baseline_drift_mm, unit: " mm", digits: 1, title: "Baseline change", symmetric: true })}
  </div>`;
}

function checksCard(serial, checks) {
  if (!checks.length) return "";
  const rows = [...checks].reverse().map((c) => `<tr>
    <td>${c.passed ? pill("good", "check", "Pass") : c.fix === "redo" ? `<span data-tip="${esc("Board not seen well enough to measure. Not counted against the headset's hours.")}">${pill("neutral", "redo", "Retry")}</span>` : pill("critical", "x", "Fail")}</td>
    <td class="num">${esc(when(c._meta.recorded_utc))}</td><td class="mono small">${esc(c._meta.tag || "")}</td>
    <td class="num">${hasMeasurement(c) ? fmt(c.rotation_drift_deg, 3) + "°" : "–"}</td>
    <td class="num">${c.baseline_mm_now !== undefined ? (c.baseline_mm_now - c.baseline_mm_saved >= 0 ? "+" : "") + fmt(c.baseline_mm_now - c.baseline_mm_saved) + " mm" : "–"}</td>
    <td class="num">${c.cross_err_median_px !== undefined ? fmt(c.cross_err_median_px) + " px" : "–"}</td>
    <td class="num">${c.frames_scored ?? "–"}</td>
    <td>${c.reasons && c.reasons.length ? `<ul class="reasons" style="margin:0">${c.reasons.map((r) => `<li>${esc(r)}</li>`).join("")}</ul>` : `<span class="muted small">${esc(c.action || "")}</span>`}</td>
    <td class="no-print"><a class="small" href="/api/reports/${encodeURIComponent(serial)}/${encodeURIComponent(c._meta.id)}">JSON</a></td></tr>`).join("");
  return `<div class="card"><h2>Drift checks</h2><div style="overflow-x:auto"><table>
    <thead><tr><th>Result</th><th class="num">Recorded</th><th>Tag</th><th class="num">Rotation</th><th class="num">Baseline Δ</th><th class="num">Cross error</th><th class="num">Frames</th><th>Notes</th><th class="no-print"></th></tr></thead>
    <tbody>${rows}</tbody></table></div></div>`;
}

function reportsCard(serial, reps) {
  const cals = reps.filter((r) => r._meta.kind === "calib");
  if (!cals.length) return "";
  return `<div class="card no-print"><h2>Calibration history</h2><table><thead><tr><th>Result</th><th class="num">Recorded</th><th class="num">Baseline</th><th class="num">Stereo error</th><th>Notes</th><th></th></tr></thead><tbody>
    ${[...cals].reverse().map((c) => `<tr><td>${c.passed ? pill("good", "check", "Pass") : pill("critical", "x", "Fail")}</td>
      <td class="num">${esc(when(c._meta.recorded_utc))}</td><td class="num">${c.stereo ? fmt(c.stereo.baseline_mm) + " mm" : "–"}</td>
      <td class="num">${c.stereo ? fmt(c.stereo.rms_px) + " px" : "–"}</td>
      <td>${(c.reasons || []).map(esc).join("; ") || '<span class="muted">–</span>'}</td>
      <td><a class="small" href="/api/reports/${encodeURIComponent(serial)}/${encodeURIComponent(c._meta.id)}">JSON</a></td></tr>`).join("")}
  </tbody></table></div>`;
}

/* ---------------------------------------------------------------- inbox */
function sessionTable(sessions, showSerial = true) {
  const rows = sessions.map((s) => {
    const j = s.job;
    const busy = s.state === "running" || s.state === "queued";
    const detail = s.state === "running" && j ? `<div class="bar" style="margin-top:6px"><i style="width:${Math.round(j.fraction * 100)}%"></i></div><div class="small muted">${esc(j.message)}</div>`
      : s.state === "error" ? `<div class="small" style="color:var(--critical-ink)">${esc((s.result && s.result.error) || (j && j.message) || "")}</div>`
      : s.problems.length ? `<div class="small muted">${s.problems.map(esc).join("; ")}</div>` : "";
    const warn = s.warnings.length ? `<div class="small" style="color:var(--warning-ink)">${s.warnings.map(esc).join("; ")}</div>` : "";
    const btn = s.state === "clock" ? `<button class="btn sm" data-run="${esc(s.key)}" data-tip="Only if this computer's own clock was wrong when the clip was docked, and is right now.">Check again</button>`
      : busy || !s.complete ? "" : `<button class="btn sm" data-run="${esc(s.key)}">${s.state === "new" ? "Process" : "Rerun"}</button>`;
    return `<tr><td>${sessionPill(s)}</td><td>${esc(KIND_LABEL[s.kind])}</td>
      ${showSerial ? `<td class="mono">${s.serials.map((x) => `<a href="#/headset/${encodeURIComponent(x)}">${esc(x)}</a>`).join(" + ")}</td>` : ""}
      <td class="mono small">${esc(s.tag || "–")}</td><td class="num">${esc(when(s.recorded_utc))}${s.time_source !== "sidecar" ? ' <span class="muted small">(file date)</span>' : ""}</td>
      <td style="min-width:240px">${detail}${warn}</td><td class="no-print">${btn}</td></tr>`;
  }).join("");
  return `<div style="overflow-x:auto"><table><thead><tr><th>State</th><th>Type</th>${showSerial ? "<th>Headset</th>" : ""}<th>Tag</th><th class="num">Recorded</th><th>Details</th><th></th></tr></thead><tbody>${rows}</tbody></table></div>`;
}

function viewInbox() {
  const ss = STATE.sessions;
  const auto = STATE.settings.auto_process;
  return `<div class="page-head"><div><h1>Inbox</h1><p>Clips uploaded by the dock to <code>${esc(STATE.inbox)}</code></p></div>
    <div>${auto ? pill("good", "check", "Auto-processing on") : pill("neutral", "dot", "Auto-processing off")}</div></div>
  ${ss.length ? `<div class="card">${sessionTable(ss)}</div>` :
    `<div class="card empty"><h2>The inbox is empty</h2><p>Name clips like <code>HB-0042_check_d2start_L.mp4</code> with a <code>.ts.csv</code> sidecar each. See <a href="#/setup">Setup</a>.</p></div>`}`;
}

/* ---------------------------------------------------------------- pairs */
function poseView(v) {
  // One direction of a pose check: where this headset saw its partner's headband tag.
  if (!v) return "–";
  if (v.range_m === undefined) return `<span class="muted">tag ${esc(v.expected_tag)} not seen (${esc(v.frames_with_tag)} of ${esc(v.frames)} frames)</span>`;
  const side = Math.abs(v.right_deg) < 0.5 ? "straight ahead" : `${fmt(Math.abs(v.right_deg), 0)}° ${v.right_deg > 0 ? "right" : "left"}`;
  return `${fmt(v.range_m, 2)} m · ${side} <span class="muted small">· ${esc(v.frames_with_tag)} of ${esc(v.frames)} frames</span>`;
}
function poseTable(p) {
  if (!p.poses.length) return `<p class="muted small">No pose checks yet. Both workers look at each other's headsets for 5 seconds, then dock.</p>`;
  const rows = [...p.poses].reverse().map((s) => {
    const va = (s.views || {})[p.a], vb = (s.views || {})[p.b];
    const sizes = [va, vb].map((v) => (v && v.measured_tag_mm != null ? fmt(v.measured_tag_mm, 1) : "–")).join(" / ");
    return `<tr><td>${s.passed ? pill("good", "check", "Pass") : s.fix === "redo" ? `<span data-tip="${esc("A headband tag was not in view. Nothing was measured, so the workers just do it again.")}">${pill("neutral", "redo", "Retry")}</span>` : pill("critical", "x", "Fail")}</td>
      <td class="num">${esc(when(s._meta.recorded_utc))}</td><td class="mono small">${esc(s._meta.tag || "–")}</td>
      <td>${poseView(va)}</td><td>${poseView(vb)}</td><td class="num">${sizes} mm</td>
      <td class="small muted">${(s.reasons || []).concat(s.notes || []).map(esc).join("; ")}</td></tr>`;
  }).join("");
  return `<div style="overflow-x:auto"><table><thead><tr><th>Result</th><th class="num">Recorded</th><th>Tag</th><th>${esc(p.a)} sees ${esc(p.b)}</th><th>${esc(p.b)} sees ${esc(p.a)}</th>
    <th class="num" data-tip="${esc("Each headband tag's black square as measured by the partner's two cameras. It should match the size in Setup.")}">Tag size seen</th><th>Notes</th></tr></thead><tbody>${rows}</tbody></table></div>`;
}

function unreadableReports(p) {
  // Report files in this pair's folder that could not be read (a power cut, a partial copy, a hand edit).
  // Their results are in neither table and the worker screen cannot see them, so say so here.
  return (p.unreadable || []).map((f) => `<p class="bad-mark small">Report file ${esc(f)} could not be read. Its result is not shown below; do that sync or pose check again.</p>`).join("");
}

function viewPairs() {
  const ps = STATE.pairs;
  const pending = STATE.sessions.filter((s) => (s.kind === "sync" || s.kind === "pose") && s.state !== "done");
  if (!ps.length && !pending.length) {
    return `<div class="page-head"><div><h1>Pairs</h1></div></div><div class="card empty"><h2>No pair syncs or pose checks yet</h2>
      <p>At the start and end of each shift both workers look at the sync page on a phone for 10 seconds, then at each other's headsets for 5 seconds.<br>
      Upload <code>HB-0041_sync_d2start_L.mp4</code> and <code>HB-0042_sync_d2start_L.mp4</code> (same tag) and they are matched as a pair; pose clips work the same way (<code>HB-0041_pose_d2start_L.mp4</code> and <code>_R.mp4</code>). If two pairs use the same tag, give each pair its own (e.g. d2start-1, d2start-2).</p></div>`;
  }
  return `<div class="page-head"><div><h1>Pairs</h1><p>Clock offset between the two headsets of a pair, so their recordings line up to the frame, and where each worker's head is as seen by the other.</p></div></div>
  <div class="stack">
  ${pending.length ? `<div class="card"><h2>In the inbox</h2>${sessionTable(pending)}</div>` : ""}
  ${ps.map((p) => {
    const last = [...p.syncs].reverse().find((s) => s.passed);
    const dr = p.drift[p.drift.length - 1];
    const pose = [...p.poses].reverse().find((s) => s.passed);
    const ranges = pose ? Object.values(pose.views || {}).map((v) => v && v.range_m).filter((r) => typeof r === "number") : [];
    const apart = ranges.length ? ranges.reduce((x, y) => x + y, 0) / ranges.length : null;
    return `<div class="card"><div class="row" style="justify-content:space-between"><h2 class="mono" style="margin:0">${esc(p.a)} + ${esc(p.b)}</h2>
      ${last ? pill("good", "check", "Synced " + ago(last._meta.recorded_utc)) : pill("critical", "x", "No good sync")}</div>
      ${unreadableReports(p)}
      <div class="strip" style="grid-template-columns:repeat(4,1fr);margin:14px 0">
        <div class="stat"><div class="muted small">Offset (B − A)</div><div class="v">${last ? fmt(last.offset_ms, 1) : "–"}<span class="small muted"> ms</span></div></div>
        <div class="stat"><div class="muted small">Uncertainty</div><div class="v">${last ? "± " + fmt(last.std_err_ms, 1) : "–"}<span class="small muted"> ms</span></div></div>
        <div class="stat"><div class="muted small">Clock drift</div><div class="v">${dr && dr.drift_ppm != null ? fmt(dr.drift_ppm, 1) : "–"}<span class="small muted"> ppm</span></div>
          <div class="small muted">${!dr ? "needs two syncs" : dr.drift_ppm == null ? esc(dr.reason || "not comparable") : `over ${hrs(dr.hours)}, ≈ ${fmt(Math.abs(dr.drift_ppm) * 3.6, 0)} ms per hour`}</div></div>
        <div class="stat"><div class="muted small">Distance apart</div><div class="v">${apart != null ? fmt(apart, 2) : "–"}<span class="small muted"> m</span></div>
          <div class="small muted">${pose ? "headband tags read " + esc(ago(pose._meta.recorded_utc)) : "needs a pose check"}</div></div>
      </div>
      <h3>Syncs</h3>
      <table><thead><tr><th>Result</th><th class="num">Recorded</th><th>Tag</th><th class="num">Offset</th><th class="num">± err</th><th class="num">Code changes</th><th>Notes</th></tr></thead><tbody>
      ${[...p.syncs].reverse().map((s) => `<tr><td>${s.passed ? pill("good", "check", "Pass") : pill("critical", "x", "Fail")}</td>
        <td class="num">${esc(when(s._meta.recorded_utc))}</td><td class="mono small">${esc(s._meta.tag || "–")}</td>
        <td class="num">${fmt(s.offset_ms, 1)} ms</td><td class="num">${fmt(s.std_err_ms, 1)} ms</td><td class="num">${s.n_transitions}</td>
        <td class="small muted">${(s.notes || []).concat(s.reasons || []).map(esc).join("; ")}</td></tr>`).join("")}
      </tbody></table>
      <h3 style="margin-top:18px">Pose checks</h3>
      ${poseTable(p)}</div>`;
  }).join("")}</div>`;
}

/* -------------------------------------------------------------- footage */
const VERDICT = { good: ["good", "check", "Good"], warn: ["warning", "alert", "Look"], fail: ["critical", "x", "Problem"] };
function viewFootage() {
  const f = FOOTAGE;
  if (!f) return `<p class="muted">Loading…</p>`;
  const waiting = STATE.sessions.filter((s) => s.kind === "work" && s.state !== "done");
  const head = `<div class="page-head"><div><h1>Footage</h1><p>How much of what was recorded can be used. Look here before any card is wiped.</p></div></div>`;
  if (!f.parts.length && !waiting.length) {
    return `${head}<div class="card empty"><h2>No work footage yet</h2><p>Name the parts of a shift like <code>HB-0041_work_d2am-01_L.mp4</code> and <code>_R.mp4</code>, with a <code>.ts.csv</code> each.</p></div>`;
  }
  const h = (v) => `${(v || 0).toFixed(1)} h`;
  const days = f.days.map((d) => {
    const solo = !d.b;
    const steps = [d.both_h, d.usable_h, d.calibrated_h, d.synced_h];
    const why = solo ? "This headset has no partner on file. Do a pair sync, or list the pair in the settings"
      : d.both_h < 0.8 * Math.max(...Object.values(d.recorded_h)) ? "One headset recorded much less than the other"
      : d.usable_h < 0.8 * d.both_h ? "Too much covered, dark, still or broken footage; see the parts below"
      : d.calibrated_h < 0.8 * d.usable_h ? "A board check is missing before or after, or one failed"
      : d.synced_h < 0.8 * d.calibrated_h ? "No good pair sync both before and after, or a headset restarted in between" : !d.sync_within_target ? "Clocks matched, but not to within 5 ms; see Pairs" : "";
    return `<tr><td class="num">${esc(d.day)}</td><td class="mono">${esc(solo ? d.a : d.a + " + " + d.b)}</td>
      <td class="num">${Object.values(d.recorded_h).map(h).join(" / ")}</td>${steps.map((v, i) => `<td class="num">${i === 3 ? `<b>${h(v)}</b>` : h(v)}</td>`).join("")}
      <td class="num">${d.parts_failed ? `<span class="bad-mark">${d.parts_failed} of ${d.parts}</span>` : `0 of ${d.parts}`}</td><td class="small">${esc(why)}</td></tr>`;
  }).join("");
  const mins = (x) => `${(x / 60).toFixed(x < 600 ? 1 : 0)} min`;
  const rows = f.parts.slice(0, 300).map((r) => `<tr><td>${pill(...(VERDICT[r.verdict] || ["neutral", "dot", "Unknown"]))}</td>
    <td class="mono">${esc(r.serial)}</td><td class="mono small">${esc(r.tag || "–")}</td><td class="num">${esc(when(r.recorded_utc))}</td>
    <td class="num">${mins(r.usable_s)} of ${mins(r.duration_s)}</td>
    <td class="num">${r.hands && r.hands.measured ? Math.round(r.hands.in_view * 100) + "%" : `<span class="muted" data-tip="${esc((r.hands && r.hands.why) || "not looked for")}">not checked</span>`}</td>
    <td>${r.backed_up ? pill("good", "check", "Yes") : pill("neutral", "dot", "No")}</td>
    <td class="small" style="min-width:280px">${r.reasons.map((x) => `<div style="color:var(--critical-ink)">${esc(x)}</div>`).join("")}${r.notes.map((x) => `<div class="muted">${esc(x)}</div>`).join("")}</td>
    <td class="no-print"><a class="small" href="/api/footage/${encodeURIComponent(r.serial)}/${encodeURIComponent(r.id)}">JSON</a></td></tr>`).join("");
  return `${head}<div class="stack">
    ${waiting.length ? `<div class="card"><h2>Being checked</h2>${sessionTable(waiting)}</div>` : ""}
    ${f.unreadable.map((x) => `<p class="bad-mark small">Report file ${esc(x)} could not be read. Press Rerun on that clip in the Inbox.</p>`).join("")}
    ${days ? `<div class="card"><h2>Hours per pair and day</h2>
      <p class="muted small" style="margin-top:-6px">Each column keeps only what passed the one before it, so the biggest drop is the thing to fix. The last one is the number to count.</p>
      <div style="overflow-x:auto"><table class="nowrap"><thead><tr><th class="num">Day</th><th>Pair</th><th class="num">Recorded</th><th class="num">Both at once</th><th class="num">Usable</th><th class="num">Calibrated</th><th class="num">Synced</th><th class="num">Problem parts</th><th>Biggest loss</th></tr></thead><tbody>${days}</tbody></table></div></div>` : ""}
    ${rows ? `<div class="card"><h2>Recorded parts</h2><div style="overflow-x:auto"><table class="nowrap"><thead><tr><th>Result</th><th>Headset</th><th>Part</th><th class="num">Recorded</th><th class="num">Usable</th><th class="num">Hands seen</th><th>Backed up</th><th>Notes</th><th></th></tr></thead><tbody>${rows}</tbody></table></div>
      ${f.parts.length > 300 ? `<p class="small muted">Showing the newest 300 of ${f.parts.length}.</p>` : ""}</div>` : ""}
  </div>`;
}

function renderHealth() {
  const el = $("#health"), items = STATE.health || [];
  const html = items.map((i) => `<p class="${i.level === "stop" ? "stop" : ""}">${esc(i.text)}.</p>`).join("");
  if (el._html !== html) { el.innerHTML = html; el._html = html; }
  el.hidden = !items.length;
}

/* ---------------------------------------------------------------- setup */
function viewSetup() {
  const s = STATE.settings;
  const num = (k, step) => `<input type="number" step="${step}" name="${k}" value="${s[k] ?? ""}">`;
  return `<div class="page-head"><div><h1>Setup</h1><p>Settings apply to clips processed from now on.</p></div></div>
  <div class="grid cols-2">
  <form class="card" id="settings"><h2>Settings</h2><div class="form">
    <label>Measured square size (mm)</label>${num("measured_square_mm", "0.01")}
    <div class="hint">Caliper reading of one printed square. Printers scale 1 to 3%, which scales the baseline by the same amount.</div>
    <label>Expected baseline (mm)</label>${num("expected_baseline_mm", "0.1")}
    <label>Baseline tolerance (mm)</label>${num("baseline_tol_mm", "0.1")}
    <label>Check due after (hours)</label>${num("check_due_hours", "0.5")}
    <label>Measured headband tag size (mm)</label>${num("headband_tag_mm", "0.01")}
    <div class="hint">Caliper reading of the black square on a printed headband tag. The sheet prints it at 80 mm; a wrong size scales every distance by the same amount.</div>
    <label>Use every Nth frame</label>${num("step", "1")}
    <label>Lens model</label><select name="model"><option value="rational"${s.model === "rational" ? " selected" : ""}>Rational (wide lenses, default)</option><option value="standard"${s.model === "standard" ? " selected" : ""}>Standard</option></select>
    <label>Board spec file</label><input type="text" name="board_json" value="${esc(s.board_json || "")}" placeholder="default 11 × 8 board">
    <label>Supervisor name</label><input type="text" name="supervisor_name" maxlength="40" value="${esc(s.supervisor_name || "")}" placeholder="your supervisor">
    <div class="hint">Workers see "give this headset to …" on the worker screen.</div>
    <label>Process uploads automatically</label><div><input type="checkbox" name="auto_process"${s.auto_process ? " checked" : ""}></div>
    <div></div><div><button class="btn primary" type="submit">Save</button></div>
  </div></form>
  <div class="stack">
    <div class="card"><h2>Print and display</h2>
      <div class="row"><a class="btn" href="/api/assets/board.pdf">Board PDF (A3)</a><a class="btn" href="/api/assets/sync.html">Phone sync page</a><a class="btn" href="/api/assets/tags.pdf">Headband tags PDF (A4)</a></div>
      <p class="small muted">Print at 100% / actual size and check the 100 mm line. Mount the board flat on matte foam board and hold it 25 to 55 cm from the headset. Glue each headband tag flat on the front of its headset, label at the bottom.</p></div>
    ${tagCard(s.headband_tags || {}, STATE.headsets.map((h) => h.serial), STATE.tag_problem)}
    <div class="card"><h2>Worker screen</h2>
      <p class="small">A full-screen view for a tablet or TV at the dock: one colour and one instruction per headset, no numbers. It chimes when a headset needs attention (tap "Sound off" once to turn sound on).</p>
      <div class="row"><a class="btn" href="/kiosk" target="_blank" rel="noopener">Open worker screen</a></div>
      <p class="small muted">One screen per station: <code>/kiosk?serials=HB-0041,HB-0042&amp;station=Line%202</code>. Add <code>&amp;lang=ne</code> for Nepali or <code>&amp;lang=bn</code> for Bengali (first drafts; have a native speaker read them before use).</p></div>
    <div class="card"><h2>Field routine</h2><ol class="routine">
      <li><b>New headset, after a drop, or after a failed check:</b> full calibration, six board poses (2 min).</li>
      <li><b>Every shift start and end:</b> both workers look at the sync page for 10 s, look at each other's headsets for 5 s, then hold the board in front of each headset for 20 s.</li>
      <li><b>Dock the headsets.</b> Results appear here in about a minute.</li></ol></div>
    <div class="card"><h2>Upload file names</h2>
      <pre class="naming mono">&lt;SERIAL&gt;_&lt;calib|check|sync|pose|work&gt;[_&lt;tag&gt;]_&lt;L|R|SBS&gt;.mp4
&lt;same name&gt;.ts.csv

HB-0042_calib_L.mp4
HB-0042_check_d2start_R.mp4
HB-0041_sync_d2start_L.mp4
HB-0041_pose_d2start_L.mp4
HB-0041_work_d2am-01_L.mp4      (+ HB-0041_work_d2am-01.imu.csv)</pre>
      <p class="small muted">Tags have no underscores. Two headsets with sync (or pose) clips under the same tag are one pair; if two pairs would share a tag, give each pair its own (or list the pairs in settings). Each sidecar starts with <code># wall_clock_at_start_ns=…</code> so results land at the right time.</p></div>
  </div></div>`;
}

function tagCard(tags, known, problem) {
  // Every headset the dashboard knows, with or without an id, so a broken or full list can be repaired here.
  const serials = [...new Set([...Object.keys(tags), ...known.map((x) => x.toUpperCase())])].sort();
  return `<form class="card" id="tagform"><h2>Headband tags</h2>
    <p class="small muted" style="margin-top:-6px">Each headset wears one AprilTag (family tag36h11) so its partner's cameras can see where it is. A new headset gets the next free id by itself. Change an id only if the tag glued to that headset is a different one. Clear an id to free it for a headset that is gone; a cleared headset gets no id again until you type one.</p>
    ${problem ? `<p class="bad-mark small" id="tagproblem">${esc(problem)}</p>` : ""}
    ${serials.length ? `<table><thead><tr><th>Headset</th><th>Tag id (50 to 149)</th></tr></thead><tbody>
      ${serials.map((x) => `<tr><td class="mono">${esc(x)}</td><td><input type="number" min="50" max="149" step="1" name="${esc(x)}" value="${esc(tags[x])}" data-was="${esc(tags[x])}" style="width:90px"></td></tr>`).join("")}
      </tbody></table><div style="margin-top:12px"><button class="btn primary" type="submit">Save tag ids</button></div>`
      : `<p class="muted small">No headsets yet. They appear here when the dock first uploads a clip.</p>`}</form>`;
}

document.addEventListener("submit", async (e) => {
  if (e.target.id === "tagform") {
    e.preventDefault();
    // Only what the person changed is sent, and the server merges it into the list on file:
    // this form may be older than the list. An emptied field takes the headset off the list.
    // While the list has a problem every filled-in row is sent as well, but never a row that
    // was drawn blank and left blank: that would clear an id the form simply does not show.
    const tags = {}, sent = [];
    for (const el of e.target.querySelectorAll("input[name]")) {
      const v = el.value.trim();
      if (v !== el.dataset.was || (STATE.tag_problem && v !== "")) {
        tags[el.name] = v === "" ? null : Number(v);
        sent.push([el, v]);
      }
    }
    if (!sent.length) { toast("No tag ids changed"); return; }
    try {
      await api("/api/settings", { method: "POST", body: JSON.stringify({ headband_tags: tags }) });
      // This form is not redrawn while the cursor is in it, so note here what is now on file.
      // Without this, changing an id back to what it was before is taken for "nothing changed".
      for (const [el, v] of sent) el.dataset.was = v;
      toast("Tag ids saved");
      refresh();
    } catch (err) {
      toast(err.message);
    }
    return;
  }
  if (e.target.id !== "settings") return;
  e.preventDefault();
  const f = new FormData(e.target);
  const body = {};
  for (const k of ["measured_square_mm", "expected_baseline_mm", "baseline_tol_mm", "check_due_hours", "step", "model", "board_json", "supervisor_name", "headband_tag_mm"]) body[k] = f.get(k);
  body.auto_process = f.get("auto_process") === "on";
  try {
    await api("/api/settings", { method: "POST", body: JSON.stringify(body) });
    toast("Settings saved");
    refresh();
  } catch (err) {
    toast(err.message);
  }
});

/* --------------------------------------------------------------- router */
function parseRoute() {
  const h = location.hash.replace(/^#\/?/, "");
  const [a, b] = h.split("/");
  if (a === "headset" && b) return { name: "headset", serial: decodeURIComponent(b) };
  if (["inbox", "pairs", "footage", "setup"].includes(a)) return { name: a };
  return { name: "fleet" };
}

function render() {
  if (!STATE) return;
  renderHealth();
  // Don't re-render a form the user is typing in.
  if (route.name === "setup" && document.activeElement && document.activeElement.closest("#settings, #tagform")) return;
  const v = $("#view");
  const html = route.name === "headset" ? viewHeadset(route.serial) : route.name === "inbox" ? viewInbox()
    : route.name === "pairs" ? viewPairs() : route.name === "footage" ? viewFootage() : route.name === "setup" ? viewSetup() : viewFleet();
  if (v._html !== html) {
    const open = [...v.querySelectorAll("details[open]")].length;
    v.innerHTML = html;
    v._html = html;
    if (open) v.querySelectorAll("details").forEach((d) => (d.open = true));
  }
  document.querySelectorAll("nav a").forEach((a) => a.classList.toggle("on", a.dataset.nav === (route.name === "headset" ? "fleet" : route.name)));
  const n = STATE.sessions.filter((s) => s.state !== "done").length;
  const badge = $("#inbox-badge");
  badge.hidden = !n;
  badge.textContent = n;
  document.title = route.name === "headset" ? `${route.serial} · Duet calibration` : "Duet calibration";
}

// A refresh that gets no answer at all is given up after this long, so that one
// lost request cannot stop the 2 s poll below for good.
const POLL_GIVE_UP_MS = 30000;
let refreshing = 0;   // refreshes that are still unanswered

async function refresh() {
  refreshing++;
  const ctl = new AbortController();
  const giveUp = setTimeout(() => ctl.abort(), POLL_GIVE_UP_MS);
  try {
    const state = await api("/api/state", { signal: ctl.signal });
    if (ctl.signal.aborted) throw new Error("no answer");   // given up while the answer was still arriving
    STATE = state;
    if (route.name === "headset") {
      const serial = route.serial;
      const detail = await api(`/api/headsets/${encodeURIComponent(serial)}`, { signal: ctl.signal });
      if (ctl.signal.aborted) throw new Error("no answer");
      headsetCache[serial] = detail;
    }
    if (route.name === "footage") {
      const footage = await api("/api/footage", { signal: ctl.signal });
      if (ctl.signal.aborted) throw new Error("no answer");
      FOOTAGE = footage;
    }
    $("#conn").className = "conn";
    $("#conn").textContent = "live";
  } catch (e) {
    $("#conn").className = "conn down";
    $("#conn").textContent = "dashboard server not reachable";
  } finally {
    clearTimeout(giveUp);
    refreshing--;
  }
  render();
}

window.addEventListener("hashchange", () => {
  route = parseRoute();
  $("#view")._html = null;
  window.scrollTo(0, 0);
  refresh();
});
route = parseRoute();
refresh();
// The poll skips a turn while an earlier refresh is unanswered: on a slow server, asking
// again every 2 s only stacks requests up and makes every answer later.
setInterval(() => { if (!refreshing) refresh(); }, 2000);
