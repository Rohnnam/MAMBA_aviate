/* FleetState web UI (P10.H, DEC-83). One page, a hash router, three screens. No framework, no build step, no network except GET to this server.
   Every sentence comes from the server (serve/webui/copy.py); this file has none of its own. Text goes in with createTextNode and setAttribute only:
   never innerHTML, insertAdjacentHTML, document.write, eval or new Function (a test reads this file for that). Service output is untrusted. */
(() => {
"use strict";
const NS = "http://www.w3.org/2000/svg";
const main = document.getElementById("main");
const REFRESH_MS = 15000;
let ui = {}, lastJson = {}, lastAircraft = null, fleetTop = null, observers = [], openKeys = new Set(), routeKey = "";

/* ---------- dom helpers ---------- */
function build(node, attrs, kids) {
  for (const [k, v] of Object.entries(attrs || {})) {
    if (v === null || v === undefined || v === false) continue;
    if (/^on/i.test(k) || k === "style") throw new Error("attribute " + k + " is not allowed");
    node.setAttribute(k, v === true ? "" : String(v));
  }
  for (const kid of kids.flat(Infinity)) {
    if (kid === null || kid === undefined || kid === false) continue;
    node.append(kid.nodeType ? kid : document.createTextNode(String(kid)));
  }
  return node;
}
const el = (tag, attrs, ...kids) => build(document.createElement(tag), attrs, kids);
const sv = (tag, attrs, ...kids) => build(document.createElementNS(NS, tag), attrs, kids);
const fill = (tpl, vals) => String(tpl).replace(/\{(\w+)\}/g, (m, k) => (k in vals ? vals[k] : m));
const enc = encodeURIComponent;
const fmtNum = v => { const a = Math.abs(v); return a >= 100 ? Math.round(v).toLocaleString("en-US") : a >= 10 ? v.toFixed(1) : v.toFixed(2); };
const fmtTime = s => { s = Math.round(s); const h = Math.floor(s / 3600), m = Math.floor((s % 3600) / 60), r = s % 60; return (h ? h + ":" + String(m).padStart(2, "0") : m) + ":" + String(r).padStart(2, "0"); };

/* ---------- shapes: a state is never colour alone ---------- */
function glyph(shape, cx, cy, r, cls) {
  const a = { class: cls };
  if (shape === "triangle") return sv("polygon", { ...a, points: `${cx},${cy - r} ${cx + r},${cy + r * 0.8} ${cx - r},${cy + r * 0.8}` });
  if (shape === "diamond") return sv("polygon", { ...a, points: `${cx},${cy - r} ${cx + r},${cy} ${cx},${cy + r} ${cx - r},${cy}` });
  if (shape === "circle") return sv("circle", { ...a, cx, cy, r });
  return sv("rect", { ...a, x: cx - r, y: cy - r * 0.3, width: 2 * r, height: r * 0.6, rx: r * 0.3 });
}
function stateIcon(code, shape) {
  const g = sv("svg", { class: "ico s-" + code, viewBox: "0 0 18 18", width: 18, height: 18, "aria-hidden": "true", focusable: "false" });
  if (shape === "triangle") g.append(glyph("triangle", 9, 9, 8, "fill"), sv("rect", { class: "mark", x: 8.2, y: 6.2, width: 1.6, height: 4.2, rx: 0.8 }), sv("circle", { class: "mark", cx: 9, cy: 12.2, r: 1 }));
  else if (shape === "diamond") g.append(glyph("diamond", 9, 9, 8, "fill"), sv("rect", { class: "mark", x: 8.2, y: 5.6, width: 1.6, height: 4.4, rx: 0.8 }), sv("circle", { class: "mark", cx: 9, cy: 12, r: 1 }));
  else if (shape === "circle") g.append(sv("circle", { class: "ring", cx: 9, cy: 9, r: 7.2 }), sv("rect", { class: "fill", x: 5.6, y: 8.2, width: 6.8, height: 1.6, rx: 0.8 }));
  else g.append(sv("circle", { class: "ring dashed", cx: 9, cy: 9, r: 7.2 }));
  return g;
}
const pill = s => el("span", { class: "pill s-" + s.code }, stateIcon(s.code, s.shape), el("span", {}, s.label));
const live = o => (o.live ? el("span", { class: "live", "aria-label": o.live_label }, el("span", { class: "live-dot", "aria-hidden": "true" }), o.live_text) : null);

/* ---------- the drawn aircraft, the instrument ring, the round gauges (decorative: hidden from assistive technology; the sentence next to each says the same in words) ---------- */
const beacon = (x, y, r) => sv("g", {}, sv("circle", { class: "beacon", cx: x, cy: y, r }), sv("circle", { class: "beacon-ring", cx: x, cy: y, r })); // the anti-collision light, in the colour of the state
function planeArt() {
  return sv("svg", { class: "plane", viewBox: "0 0 640 260", "aria-hidden": "true", focusable: "false" },
    sv("ellipse", { class: "gshadow", cx: 338, cy: 240, rx: 270, ry: 8 }), sv("use", { href: "#cessna", width: 640, height: 260 }), beacon(132, 33, 7));
}
function scene(code, withPlane) {
  const g = sv("svg", { class: "art s-" + code, viewBox: "0 0 600 300", "aria-hidden": "true", focusable: "false" });
  g.append(sv("circle", { class: "rg faint", cx: 430, cy: 150, r: 142 }), sv("circle", { class: "rg tick", cx: 430, cy: 150, r: 142 }), sv("circle", { class: "rg", cx: 430, cy: 150, r: 98 }), sv("circle", { class: "rg faint", cx: 430, cy: 150, r: 54 }),
    sv("ellipse", { class: "cloud", cx: 110, cy: 270, rx: 150, ry: 26 }), sv("ellipse", { class: "cloud", cx: 310, cy: 292, rx: 210, ry: 30 }), sv("ellipse", { class: "cloud", cx: 540, cy: 276, rx: 120, ry: 22 }));
  if (withPlane) g.append(sv("path", { class: "trail", d: "M168 158C110 166 60 158 8 170", "stroke-dasharray": "1 11" }), sv("path", { class: "trail", d: "M180 170C130 180 90 176 40 188", "stroke-dasharray": "1 15", opacity: ".6" }),
    sv("g", { transform: "rotate(-6 340 150)" }, sv("use", { href: "#cessna", x: 130, y: 66, width: 420, height: 170 }), beacon(217, 88, 4.6)));
  else g.append(sv("polygon", { class: "bug", points: "430,2 438,18 422,18" }), sv("path", { class: "trail", d: "M430 150 L430 70 M430 150 L486 176" }), sv("circle", { class: "bug", cx: 430, cy: 150, r: 6 }));
  return g;
}
function arcXY(cx, cy, r, f) { const a = Math.PI * (1 - f); return [cx + r * Math.cos(a), cy - r * Math.sin(a)]; }
function gauge(score, big, text) { // a half-round dial from 0 to 1
  const f = Math.min(1, Math.max(0, Number(score) || 0)), cx = big ? 150 : 40, cy = big ? 150 : 42, r = big ? 110 : 32, [x, y] = arcXY(cx, cy, r, f);
  const g = sv("svg", { class: big ? "gauge" : "gauge-mini", viewBox: big ? "0 0 300 190" : "0 0 80 48", width: big ? 300 : 80, height: big ? 190 : 48, "aria-hidden": "true", focusable: "false" });
  g.append(sv("path", { class: "g-track", d: `M${cx - r} ${cy}A${r} ${r} 0 0 1 ${cx + r} ${cy}` }));
  if (f > 0) g.append(sv("path", { class: "g-val", d: `M${cx - r} ${cy}A${r} ${r} 0 0 1 ${x.toFixed(1)} ${y.toFixed(1)}` }));
  if (big) {
    for (let i = 0; i <= 10; i++) { const [a, b] = arcXY(cx, cy, r + 16, i / 10), [c, d] = arcXY(cx, cy, r + (i % 5 ? 22 : 28), i / 10); g.append(sv("line", { class: "g-tick", x1: a.toFixed(1), y1: b.toFixed(1), x2: c.toFixed(1), y2: d.toFixed(1) })); }
    g.append(sv("text", { class: "g-num", x: cx, y: cy - 6 }, text), sv("text", { class: "g-cap", x: cx - r, y: cy + 22 }, "0"), sv("text", { class: "g-cap", x: cx + r, y: cy + 22 }, "1"));
  }
  return g;
}

/* ---------- charts (hand drawn SVG, drawn at the width of their box) ---------- */
const watch = (box, draw) => { const ro = new ResizeObserver(() => draw()); ro.observe(box); observers.push(ro); };
function textEl(x, y, str, cls, anchor) { return sv("text", { x, y, class: cls, "text-anchor": anchor || "start" }, str); }

function miniHistory(pts, label) {
  const W = 132, H = 36, pad = 8, n = pts.length;
  const x = i => (n === 1 ? pad : pad + (i * (W - 2 * pad)) / (n - 1)), y = s => H - pad - s * (H - 2 * pad);
  const g = sv("svg", { class: "mini", viewBox: `0 0 ${W} ${H}`, width: W, height: H, role: "img", "aria-label": label });
  if (n > 1) g.append(sv("polyline", { class: "trace", points: pts.map((p, i) => `${x(i)},${y(p.score)}`).join(" ") }));
  pts.forEach((p, i) => g.append(glyph(p.shape, x(i), y(p.score), 5, "dot s-" + p.state)));
  return g;
}

function sensorChart(c) {
  const box = el("div", { class: "chartbox", tabindex: "0", role: "img", "aria-label": c.aria });
  const tip = el("div", { class: "tip", hidden: true, "aria-hidden": "true" });
  let W = 0, geo = null;
  const H = 180, L = 66, R = 6, T = 26, B = 24, ph = H - T - B;
  const phaseAt = t => { const p = c.phases.find(q => t >= q.start && t < q.end) || c.phases.find(q => t === q.end); return p ? p.phase : null; };
  function show(px) {
    if (!geo || !c.points.length) return;
    const t = Math.min(c.t_max, Math.max(0, ((px - L) / geo.pw) * c.t_max));
    let lo = 0, hi = c.points.length - 1;
    while (lo < hi) { const m = (lo + hi) >> 1; if (c.points[m][0] < t) lo = m + 1; else hi = m; }
    if (lo > 0 && Math.abs(c.points[lo - 1][0] - t) < Math.abs(c.points[lo][0] - t)) lo--;
    const [pt, pv] = c.points[lo], ph_ = phaseAt(pt), cx = geo.x(pt), cy = geo.y(pv);
    geo.cursor.setAttribute("x1", cx); geo.cursor.setAttribute("x2", cx); geo.dot.setAttribute("cx", cx); geo.dot.setAttribute("cy", cy);
    geo.cursor.removeAttribute("hidden"); geo.dot.removeAttribute("hidden");
    const val = fmtNum(pv) + (c.unit ? " " + c.unit : "");
    tip.textContent = fill(ph_ ? ui.sensor_hover : ui.sensor_hover_nophase, { time: fmtTime(pt), phase: ph_, value: val });
    tip.removeAttribute("hidden");
    tip.style.left = Math.min(Math.max(cx - tip.offsetWidth / 2, 0), Math.max(0, W - tip.offsetWidth)) + "px";
    tip.style.top = Math.max(0, cy - 38) + "px";
  }
  function hide() { if (geo) { geo.cursor.setAttribute("hidden", ""); geo.dot.setAttribute("hidden", ""); } tip.setAttribute("hidden", ""); }
  function draw() {
    const w = Math.floor(box.clientWidth);
    if (w < 40 || w === W) return;
    W = w;
    const pw = W - L - R, span = c.y_max - c.y_min || 1;
    const x = t => L + (c.t_max ? t / c.t_max : 0) * pw, y = v => T + ph - (c.y_max === c.y_min ? 0.5 : (v - c.y_min) / span) * ph;
    const svg = sv("svg", { viewBox: `0 0 ${W} ${H}`, width: W, height: H, class: "chart", "aria-hidden": "true", focusable: "false" });
    c.phases.forEach(p => {
      const x0 = x(p.start), x1 = x(p.end);
      svg.append(sv("rect", { class: "band p-" + String(p.key || "").replace(/[^a-z_]/g, ""), x: x0, y: T, width: Math.max(0, x1 - x0), height: ph })); // a colour for each phase; the name is written in the band

      if (x1 - x0 >= p.phase.length * 6.4 + 8) svg.append(textEl(x0 + 4, 16, p.phase, "cap"));
    });
    svg.append(sv("line", { class: "grid", x1: L, x2: W - R, y1: y(c.y_max), y2: y(c.y_max) }), sv("line", { class: "grid", x1: L, x2: W - R, y1: y(c.y_min), y2: y(c.y_min) }));
    let d = "", seg = null;
    for (const [t, v, s] of c.points) { d += (s !== seg ? "M" : "L") + x(t).toFixed(1) + " " + y(v).toFixed(1); seg = s; }
    svg.append(sv("path", { class: "trace", d }));
    svg.append(textEl(L - 8, y(c.y_max) + 4, c.hi_text, "cap", "end"), textEl(L - 8, y(c.y_min) + 4, c.lo_text, "cap", "end"),
      textEl(L, H - 7, c.t_start_text, "cap"), textEl(W - R, H - 7, c.t_end_text, "cap", "end"));
    const cursor = sv("line", { class: "cursor", y1: T, y2: T + ph, hidden: true }), dot = sv("circle", { class: "cdot", r: 4, hidden: true });
    svg.append(cursor, dot);
    box.replaceChildren(svg, tip);
    geo = { pw, x, y, cursor, dot };
  }
  box.addEventListener("pointermove", e => show(e.clientX - box.getBoundingClientRect().left));
  box.addEventListener("pointerleave", hide);
  box.addEventListener("blur", hide);
  box.addEventListener("keydown", e => {
    if (!geo) return;
    const step = e.key === "ArrowRight" ? 1 : e.key === "ArrowLeft" ? -1 : 0;
    if (e.key === "Escape") return hide();
    if (!step) return;
    e.preventDefault();
    const cur = geo.cursor.hasAttribute("hidden") ? L : Number(geo.cursor.getAttribute("x1"));
    show(cur + step * Math.max(4, geo.pw / 60));
  });
  watch(box, draw);
  return box;
}

function historyChart(h) {
  const box = el("div", { class: "chartbox hist" });
  let W = 0;
  function draw() {
    const w = Math.floor(box.clientWidth);
    if (w < 40 || w === W) return;
    W = w;
    const H = 150, L = 36, R = 12, T = 14, B = 16, n = h.points.length, pw = W - L - R, ph = H - T - B;
    const x = i => (n === 1 ? L + pw / 2 : L + (i * pw) / (n - 1)), y = s => T + ph - s * ph;
    const svg = sv("svg", { viewBox: `0 0 ${W} ${H}`, width: W, height: H, class: "chart", role: "img", "aria-label": h.aria });
    for (const g of [0, 0.5, 1]) svg.append(sv("line", { class: "grid", x1: L, x2: W - R, y1: y(g), y2: y(g) }), textEl(L - 6, y(g) + 4, g.toFixed(2), "cap", "end"));
    if (n > 1) svg.append(sv("polyline", { class: "trace", points: h.points.map((p, i) => `${x(i)},${y(p.score)}`).join(" ") }));
    h.points.forEach((p, i) => {
      const a = sv("a", { href: p.href, "aria-label": p.flight_id + " " + p.score_text + " (" + p.state_label + ")", class: "hit" });
      if (p.selected) a.append(sv("circle", { class: "sel", cx: x(i), cy: y(p.score), r: 9 }));
      a.append(sv("circle", { class: "hitarea", cx: x(i), cy: y(p.score), r: 14 }), glyph(p.shape, x(i), y(p.score), 5.5, "dot s-" + p.state));
      svg.append(a);
    });
    box.replaceChildren(svg);
  }
  watch(box, draw);
  return box;
}

/* ---------- building blocks ---------- */
const card = (id, title, ...kids) => el("section", { class: "card " + id, "aria-labelledby": id }, el("h2", { id }, title), ...kids);
const readout = (label, value, detail) => el("div", { class: "readout" }, el("dt", {}, label), el("dd", {}, value, detail ? el("span", { class: "sub" }, detail) : null));
const row = (label, value, detail) => el("div", { class: "kv" }, el("dt", {}, label), el("dd", {}, el("span", {}, value), detail ? el("span", { class: "sub" }, detail) : null));
function disclosure(key, summary, suffix, ...kids) { // `suffix`: words that only a screen reader hears, so that three "Show the numbers" are told apart
  return el("details", { class: "disc", "data-k": key, open: openKeys.has(key) }, el("summary", {}, summary, suffix ? el("span", { class: "vh" }, " " + suffix) : null), el("div", { class: "disc-body" }, ...kids));
}
function table(head, rows, keys) {
  return el("div", { class: "tablewrap" }, el("table", {}, el("thead", {}, el("tr", {}, keys.map(k => el("th", { scope: "col" }, head[k])))), el("tbody", {}, rows.map(r => el("tr", {}, keys.map((k, i) => el(i ? "td" : "th", i ? {} : { scope: "row" }, r[k])))))));
}

/* ---------- screens ---------- */
const panel = (code, text, art, ...more) => el("section", { class: "panel s-" + code }, el("div", { class: "panel-in" }, el("div", { class: "panel-text" }, ...text), art, ...more));

function renderFleet(v) {
  if (v.empty) return [panel("awaiting", [el("p", { class: "eyebrow" }, ui.nav_fleet), el("h1", { class: "display" }, v.empty.title), el("p", { class: "lead" }, v.empty.text)], scene("awaiting", true))];
  const top = (v.cards.find(c => c.state.code !== "broken") || v.cards[0]).state.code; // the beacon of the picture is the colour of the worst state in the fleet
  return [
    panel(top, [el("p", { class: "eyebrow" }, ui.nav_fleet), el("h1", { class: "display" }, v.hero), v.detail ? el("p", { class: "lead" }, v.detail) : null,
      el("ul", { class: "chips" }, v.legend.map(s => el("li", { class: "stat s-" + s.code }, stateIcon(s.code, s.shape), el("b", {}, s.count), el("span", {}, s.label))))], scene(top, true)),
    el("ul", { class: "tiles" }, v.cards.map(c => el("li", {}, el("article", { class: "tile s-" + c.state.code },
      el("div", { class: "tile-art" }, planeArt(), el("div", { class: "tile-top" }, pill(c.state), live(c))),
      el("div", { class: "tile-body" },
        el("h2", { class: "tile-id" }, el("a", { class: "tile-link", href: c.href }, el("span", { class: "plate" }, c.id))),
        el("p", { class: "tile-sub" }, c.state.sub), el("p", { class: "tile-meta" }, c.meta),
        c.history ? el("div", { class: "tile-hist" }, el("div", { class: "gauge-s" }, typeof c.score === "number" ? gauge(c.score, false) : null, c.score_text ? el("span", { class: "tile-score" }, c.score_text) : null), miniHistory(c.history, c.history_label)) : null,
        el("div", { class: "tile-foot" }, el("span", {}, c.maintenance))))))),
  ];
}

function sensorBlock(s, w) {
  const c = s.chart;
  return el("div", { class: "sensor" },
    el("h3", {}, s.name || s.raw, s.name ? el("span", { class: "sub" }, s.raw_label) : null),
    c && !c.empty ? [sensorChart(c), c.missing ? el("p", { class: "note" }, c.missing) : null,
      disclosure("num-" + s.raw, ui.show_numbers, c.numbers_for, table(c.table_head, c.table, ["phase", "from", "to", "lowest", "average", "highest"]))]
      : el("p", { class: "note" }, s.chart_message || (c && c.missing) || w.log_message || ""));
}

function renderAircraft(v) {
  const out = [el("a", { class: "back", href: "#/" }, "‹ " + ui.nav_fleet)];
  out.push(el("header", { class: "panel hdr s-" + v.state.code }, el("div", { class: "panel-in" },
    el("div", { class: "panel-text" }, el("p", { class: "eyebrow" }, ui.nav_aircraft),
      el("div", { class: "hdr-top" }, el("h1", { class: "plate" }, v.id), pill(v.state), live(v)),
      el("p", { class: "lead" }, v.headline), el("p", { class: "note" }, v.maintenance)), scene(v.state.code, true),
    v.flights.length ? el("nav", { class: "flights", "aria-label": v.flights_label }, el("ul", {}, v.flights.map(f => el("li", {}, el("a", { class: "chip s-" + f.state, href: f.href, "aria-label": f.aria, "aria-current": f.selected ? "true" : null },
      sv("svg", { class: "chipico", viewBox: "0 0 14 14", width: 14, height: 14, "aria-hidden": "true", focusable: "false" }, glyph(f.shape, 7, 7, 5.5, "dot s-" + f.state)),
      el("span", {}, f.flight_id), el("span", { class: "chip-score" }, f.score_text)))))) : null)));
  if (v.broken) out.push(el("p", { class: "card note" }, v.broken));
  const s = v.sections;
  if (!s) return out;
  if (s.where) {
    const w = s.where;
    out.push(card("h-where", w.title,
      el("dl", { class: "readouts" }, w.system ? readout(w.system.label, w.system.name, w.system.detail) : null, w.issue ? readout(w.issue.label, w.issue.name, w.issue.of) : null),
      w.no_system ? el("p", { class: "note" }, w.no_system) : null, w.issue_none ? el("p", { class: "note" }, w.issue_none) : null,
      w.issue && w.issue.all.length ? disclosure("issues", w.issue.all_label, null, el("ul", { class: "plain" }, w.issue.all.map(n => el("li", {}, n)))) : null,
      el("h3", { class: "sec" }, w.sensors_title), w.sensors_none ? el("p", { class: "note" }, w.sensors_none) : null,
      w.sensors.length ? el("div", { class: "sensors" }, w.sensors.map(x => sensorBlock(x, w))) : null,
      w.match ? el("p", {}, w.match) : null, w.units_note ? el("p", { class: "note" }, w.units_note) : null, el("p", { class: "note" }, w.draft), el("p", { class: "note" }, w.weak)));
  }
  const u = s.sure;
  const meter = el("div", { class: "gauge-box", role: "meter", "aria-valuemin": 0, "aria-valuemax": 1, "aria-valuenow": u.score, "aria-valuetext": u.score_text, "aria-label": u.label }, gauge(u.score, true, u.score_text), el("span", { class: "sub" }, u.label));
  const cSure = card("h-sure", u.title, meter, el("p", { class: "note" }, u.what), el("p", { class: "note" }, u.coverage + " " + u.holdout));
  const t = s.trust;
  const bar = t.bar ? el("div", { class: "stack", role: "img", "aria-label": t.bar.aria }, t.bar.segments.map(g => { const seg = el("div", { class: "seg-" + g.key }); seg.style.flexGrow = Math.max(g.share, 0.001); return seg; })) : null;
  const cTrust = card("h-trust", t.title,
    el("p", { class: "verdict" }, sv("svg", { class: "ico v-" + t.icon, viewBox: "0 0 18 18", width: 18, height: 18, "aria-hidden": "true", focusable: "false" },
      t.icon === "check" ? [sv("circle", { class: "fill", cx: 9, cy: 9, r: 8 }), sv("path", { class: "markline", d: "M5.2 9.3l2.5 2.5 5-5.4" })]
        : t.icon === "alert" ? [glyph("diamond", 9, 9, 8, "fill"), sv("rect", { class: "mark", x: 8.2, y: 5.6, width: 1.6, height: 4.4, rx: 0.8 }), sv("circle", { class: "mark", cx: 9, cy: 12, r: 1 })]
          : [sv("circle", { class: "ring", cx: 9, cy: 9, r: 7.2 }), sv("rect", { class: "fill", x: 5.6, y: 8.2, width: 6.8, height: 1.6, rx: 0.8 })]), el("span", {}, t.text)),
    t.bar ? [el("h3", { class: "sec" }, t.bar.title), bar, el("ul", { class: "legend" }, t.bar.segments.map(g => el("li", {}, el("span", { class: "sw sw-" + g.key, "aria-hidden": "true" }), el("span", {}, g.label), el("span", { class: "pct" }, g.percent))))] : null,
    t.no_shares ? el("p", { class: "note" }, t.no_shares) : null, t.basis ? el("p", { class: "note" }, t.basis) : null);
  const l = s.limits;
  const cEnv = card("h-env", l.title, el("p", { class: l.state === "some" ? "strong" : "" }, l.text), l.rows.length ? el("ul", { class: "plain" }, l.rows.map(r => el("li", {}, r.text))) : null, l.caution ? el("p", { class: "note" }, l.caution) : null);
  out.push(el("div", { class: "grid2" }, cSure, cTrust), el("div", { class: "grid2" }, cEnv, s.context ? card("h-ntsb", s.context.title, el("p", {}, s.context.text)) : null));
  const h = s.history;
  out.push(card("h-hist", h.title, h.points.length ? [historyChart(h), el("p", { class: "note" }, h.order),
    disclosure("hist", ui.show_numbers, h.numbers_for, table({ flight: h.table_head.flight, score: h.table_head.score, state: h.table_head.state }, h.points.map(p => ({ flight: p.flight_id, score: p.score_text, state: p.state_label })), ["flight", "score", "state"]))] : null));
  const k = s.technical;
  out.push(el("section", { class: "card", "aria-labelledby": "h-tech" }, el("h2", { id: "h-tech", class: "vh" }, k.title), disclosure("tech", k.title, null,
    el("h3", { class: "sec" }, k.summary_label), el("p", { class: "summary" }, k.summary),
    el("h3", { class: "sec" }, k.audit_label), el("dl", { class: "inset" }, k.audit.map(a => row(a.label, a.value))),
    el("h3", { class: "sec" }, k.model_label), el("p", { class: "mono" }, k.model),
    k.phases.length ? [el("h3", { class: "sec" }, k.phases_label), table({ phase: k.phase_head, start: k.phase_from, end: k.phase_to }, k.phases, ["phase", "start", "end"])] : null)));
  return out;
}

const BADGES = { binary: ["i-shield", "b0"], what: ["i-lens", "b1"], rule: ["i-rule", "b2"], valid: ["i-seal", "b3"] };
function renderAssurance(v) {
  return [panel("awaiting", [el("p", { class: "eyebrow" }, ui.nav_assurance), el("h1", { class: "display sm" }, v.hero || v.title), v.missing ? el("p", { class: "lead" }, v.missing) : null], scene("awaiting", false)),
    v.stats && v.stats.length ? el("ul", { class: "nums" }, v.stats.map(n => el("li", { class: "num n-" + n.key }, el("b", {}, n.value), el("span", {}, n.label)))) : null,
    el("div", { class: "grid2" }, v.cards.map((c, i) => { const b = BADGES[c.key] || BADGES.valid; return card("as" + i, c.title, el("span", { class: "badge " + b[1] }, sv("svg", { viewBox: "0 0 24 24", "aria-hidden": "true", focusable: "false" }, sv("use", { href: "#" + b[0] }))), el("p", {}, c.text)); })),
    card("as-limits", v.limits_title, el("ul", { class: "plain limits" }, v.limits.map(x => el("li", {}, x)))),
    v.engineering ? el("p", {}, el("a", { class: "link", href: v.engineering.url, rel: "noopener noreferrer" }, v.engineering.label)) : null];
}

function renderError(v) {
  const e = v.error;
  return [el("section", { class: "card errorcard", role: "alert" }, el("h1", { class: "title" }, e.title), el("p", {}, e.text),
    e.retry ? el("button", { type: "button", class: "btn", id: "retry" }, e.retry_label) : null, e.back ? el("a", { class: "btn", href: "#/" }, e.back_label) : null)];
}

/* ---------- router and loading ---------- */
function parse() {
  const p = location.hash.replace(/^#\/?/, "").split("/").filter(Boolean).map(decodeURIComponent);
  if (p[0] === "assurance") return { kind: "assurance", url: "/api/assurance", nav: "assurance", key: "assurance" };
  if (p[0] === "aircraft") {
    const id = p[1] || lastAircraft || fleetTop;
    if (!id) return { kind: "fleet", url: "/api/fleet", nav: "aircraft", key: "fleet" };
    return { kind: "aircraft", id, url: "/api/aircraft/" + enc(id) + (p[2] ? "/" + enc(p[2]) : ""), nav: "aircraft", key: "aircraft/" + id + "/" + (p[2] || "") };
  }
  return { kind: "fleet", url: "/api/fleet", nav: "fleet", key: "fleet" };
}

function paint(data, r) {
  const keep = new Set([...main.querySelectorAll("details[open]")].map(d => d.getAttribute("data-k")));
  openKeys = r.key === routeKey ? keep : new Set();
  routeKey = r.key;
  observers.forEach(o => o.disconnect());
  observers = [];
  let nodes;
  if (data.kind === "error") nodes = renderError(data);
  else if (data.kind === "aircraft") nodes = renderAircraft(data);
  else if (data.kind === "assurance") nodes = renderAssurance(data);
  else nodes = renderFleet(data);
  if (data.kind === "fleet" && data.cards && data.cards.length) fleetTop = data.cards[0].id;
  main.replaceChildren(el("div", { class: "screen k-" + data.kind }, nodes));
  main.setAttribute("aria-busy", "false");
  const retry = document.getElementById("retry");
  if (retry) retry.addEventListener("click", () => load(true, true));
  document.title = (data.kind === "aircraft" ? data.id : data.kind === "assurance" ? ui.nav_assurance : ui.nav_fleet) + " · " + ui.app_name;
  document.querySelectorAll(".seg a").forEach(a => (a.getAttribute("data-nav") === r.nav ? a.setAttribute("aria-current", "page") : a.removeAttribute("aria-current")));
}

function stamp() {
  const t = new Date().toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" });
  document.getElementById("updated").textContent = fill(ui.updated, { time: t });
  return t;
}

async function load(force, focus) {
  const r = parse();
  if (r.kind === "aircraft") lastAircraft = r.id;
  let data;
  try {
    const resp = await fetch(r.url, { headers: { accept: "application/json" }, cache: "no-store" });
    data = await resp.json();
  } catch (e) {
    data = { kind: "error", error: { code: "unreachable", title: ui.err_unreachable_title, text: fill(ui.err_unreachable, { url: location.origin }), retry: true, back: false, retry_label: ui.err_retry } };
  }
  const s = JSON.stringify(data);
  const changed = lastJson[r.key] !== s;
  lastJson[r.key] = s;
  if (force || changed) {
    paint(data, r);
    if (!force) document.getElementById("live").textContent = fill(ui.updates_announce, { time: stamp() });
  }
  stamp();
  if (focus) { main.focus({ preventScroll: true }); window.scrollTo(0, 0); }
}

function about() {
  const dlg = document.getElementById("about");
  dlg.replaceChildren(el("h2", { id: "about-title" }, ui.about_title), el("p", {}, ui.about_intro), el("ul", { class: "plain limits" }, ui.limits.map(x => el("li", {}, x))),
    el("button", { type: "button", class: "btn", id: "about-close" }, ui.close));
  document.getElementById("about-close").addEventListener("click", () => dlg.close());
  dlg.addEventListener("click", e => { if (e.target === dlg) dlg.close(); });
  document.getElementById("about-open").addEventListener("click", () => dlg.showModal());
}

function start() {
  const boot = JSON.parse(document.getElementById("boot").textContent);
  ui = boot.ui;
  about();
  const r = parse();
  if (r.kind === "fleet" && r.nav === "fleet") { lastJson[r.key] = JSON.stringify(boot.view); paint(boot.view, r); stamp(); } // the first view is inside the page: no wait, no spinner
  else load(true);
  window.addEventListener("hashchange", () => load(true, true));
  document.addEventListener("visibilitychange", () => { if (!document.hidden) load(false); });
  setInterval(() => { if (!document.hidden) load(false); }, REFRESH_MS);
}
start();
})();
