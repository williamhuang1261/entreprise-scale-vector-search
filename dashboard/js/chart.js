// Draws a published figure from its JSON description (written by scripts/plot.py, figure_spec) as
// interactive SVG: panels in a grid that stacks on narrow screens, a legend that toggles series,
// a tooltip on the nearest point, and a data table with every value.

const SVG = "http://www.w3.org/2000/svg";

// The published figures use the light palette; each hex maps to its role so dark mode can restep it.
export const LIGHT_SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#4a3aa7", "#e34948"];
const ROLES = { "#0b0b0b": "var(--text-primary)", "#52514e": "var(--text-secondary)", "#e4e3df": "var(--grid)" };

export function colorOf(hex) {
  const i = LIGHT_SERIES.indexOf(hex);
  return i >= 0 ? `var(--series-${i + 1})` : (ROLES[hex] ?? hex);
}

function el(name, attrs = {}, parent = null) {
  const node = document.createElementNS(SVG, name);
  for (const [k, v] of Object.entries(attrs)) node.setAttribute(k, v);
  if (parent) parent.appendChild(node);
  return node;
}

function html(tag, props = {}, parent = null) {
  const node = Object.assign(document.createElement(tag), props);
  if (parent) parent.appendChild(node);
  return node;
}

/// A number for people: thousands separators, about four significant digits.
export function fmt(v) {
  if (v === null || v === undefined || Number.isNaN(v)) return "–";
  const a = Math.abs(v);
  if (a >= 1000) return v.toLocaleString("en-US", { maximumFractionDigits: 0 });
  if (a >= 100) return v.toLocaleString("en-US", { maximumFractionDigits: 1 });
  if (a === 0) return "0";
  return Number(v.toPrecision(4)).toString();
}

function tickLabel(v) {
  const a = Math.abs(v);
  if (a >= 1000) return v.toLocaleString("en-US", { maximumFractionDigits: 0 });
  return Number(v.toPrecision(3)).toString();
}

// ---- scales -------------------------------------------------------------------------------------

function niceStep(span, target) {
  const raw = span / target;
  const mag = 10 ** Math.floor(Math.log10(raw));
  const norm = raw / mag;
  return (norm < 1.5 ? 1 : norm < 3 ? 2 : norm < 7 ? 5 : 10) * mag;
}

/// Maps data values to pixels over [0, size] (y grows upward unless the axis is inverted).
function scale(axis, size, vertical) {
  const [a, b] = axis.lim;
  const log = axis.scale === "log";
  const base = axis.base ?? 10;
  const t = (v) => (log ? Math.log(v) / Math.log(base) : v);
  const ta = t(a), tb = t(b);
  const map = (v) => {
    const f = (t(v) - ta) / (tb - ta);
    return vertical ? size - f * size : f * size;
  };
  let ticks;
  if (axis.ticks) {
    ticks = axis.ticks.map((tk) => ({ value: tk.value, label: tk.label }));
  } else if (log) {
    const lo = Math.min(a, b), hi = Math.max(a, b);
    const k0 = Math.floor(Math.log(lo) / Math.log(base)), k1 = Math.ceil(Math.log(hi) / Math.log(base));
    let vs = [];
    for (let k = k0; k <= k1; k++) vs.push(base ** k);
    if (base === 10 && vs.filter((v) => v >= lo && v <= hi).length < 3)
      vs = vs.flatMap((v) => [v, 2 * v, 5 * v]);
    ticks = vs.filter((v) => v >= lo * 0.999 && v <= hi * 1.001).map((v) => ({ value: v, label: tickLabel(v) }));
  } else {
    const lo = Math.min(a, b), hi = Math.max(a, b);
    const step = niceStep(hi - lo, vertical ? 5 : 6);
    ticks = [];
    for (let v = Math.ceil(lo / step) * step; v <= hi + step * 1e-9; v += step) {
      const r = Math.abs(v) < step * 1e-9 ? 0 : v;
      ticks.push({ value: r, label: tickLabel(r) });
    }
  }
  return { map, ticks, contains: (v) => v >= Math.min(a, b) - 1e-12 && v <= Math.max(a, b) + 1e-12 };
}

// ---- figure ---------------------------------------------------------------------------------------

/// Fill in labels the original left to its neighbors (a shared y label on the first column, column
/// titles on the first row), so each panel still says what it shows when panels are stacked.
function completeLabels(panels) {
  for (const p of panels) {
    const sameRow = panels.filter((q) => q.row === p.row);
    const sameCol = panels.filter((q) => q.col === p.col);
    p.ylabel ||= sameRow.find((q) => q.ylabel)?.ylabel ?? "";
    p.xlabel ||= [...sameCol].reverse().find((q) => q.xlabel)?.xlabel ?? "";
    if (!p.title && p.row > 0) {
      const top = sameCol.find((q) => q.row === 0 && q.title);
      if (top) p.title = top.title;
    }
  }
}

function legendEntries(spec) {
  const seen = new Map();
  for (const p of spec.panels)
    for (const s of p.series)
      if (s.label && !seen.has(s.label)) seen.set(s.label, s);
  const order = spec.legend.length ? spec.legend.filter((l) => seen.has(l)) : [...seen.keys()];
  for (const l of seen.keys()) if (!order.includes(l)) order.push(l);
  return order.map((label) => ({ label, series: seen.get(label) }));
}

function keySvg(series) {
  const svg = el("svg", { width: 18, height: 10, class: "key", "aria-hidden": "true" });
  const color = colorOf(series.color);
  if (series.kind === "scatter") {
    el("circle", { cx: 9, cy: 5, r: 4, fill: color }, svg);
  } else {
    el("line", { x1: 1, y1: 5, x2: 17, y2: 5, stroke: color, "stroke-width": 2, "stroke-linecap": "round",
                 "stroke-dasharray": series.dash ? "4 3" : "none" }, svg);
  }
  return svg;
}

let tooltip = null;
function showTooltip(x, y, rows) {
  if (!tooltip) tooltip = html("div", { className: "tooltip", role: "status" }, document.body);
  tooltip.replaceChildren();
  for (const r of rows) {
    const line = html("div", { className: "row" }, tooltip);
    if (r.key) line.appendChild(r.key);
    html("span", { className: r.cls ?? "", textContent: r.text }, line);
  }
  tooltip.style.display = "block";
  const pad = 14, w = tooltip.offsetWidth, h = tooltip.offsetHeight;
  tooltip.style.left = `${Math.min(x + pad, window.innerWidth - w - 8)}px`;
  tooltip.style.top = `${Math.max(8, y - h - pad)}px`;
}
function hideTooltip() {
  if (tooltip) tooltip.style.display = "none";
}

/// Render `spec` into `container`; `caption` names the figure (from the write-up).
export function renderFigure(container, spec, { caption = "", link = "", minPanelWidth = 300 } = {}) {
  const panels = spec.panels.map((p) => ({ ...p, row: p.row ?? 0, col: p.col ?? 0 }));
  completeLabels(panels);
  panels.sort((a, b) => a.row - b.row || a.col - b.col);
  const hidden = new Set();
  const entries = legendEntries(spec);

  container._observer?.disconnect();  // redrawn in place (the playground): drop the old watcher
  container.replaceChildren();
  container.classList.add("figure");
  const head = html("div", { className: "figure-head" }, container);
  // The figure's own title; a single-panel figure may carry it as its panel title instead.
  html("h3", { textContent: spec.title || (panels.length === 1 && panels[0].title) || caption }, head);
  const toggle = html("button", { type: "button", textContent: "Show data" }, head);
  if (link) html("a", { href: link, textContent: "In the write-up", target: "_blank", rel: "noopener" }, head);

  let legend = null;
  if (entries.length > 1) {
    legend = html("ul", { className: "legend" }, container);
    for (const { label, series } of entries) {
      const li = html("li", {}, legend);
      const b = html("button", { type: "button" }, li);
      b.setAttribute("aria-pressed", "true");
      b.title = "Show or hide this series";
      b.append(keySvg(series), document.createTextNode(label));
      b.addEventListener("click", () => {
        if (hidden.has(label)) hidden.delete(label);
        else hidden.add(label);
        b.setAttribute("aria-pressed", String(!hidden.has(label)));
        draw();
      });
    }
  }
  const grid = html("div", { className: "panels" }, container);
  const table = html("div", { className: "data-table", hidden: true }, container);
  toggle.addEventListener("click", () => {
    table.hidden = !table.hidden;
    toggle.textContent = table.hidden ? "Show data" : "Hide data";
    if (!table.hidden) drawTable(table, panels);
  });

  const cols = Math.max(1, spec.grid?.[1] ?? 1);
  let lastWidth = 0;
  function draw() {
    const width = grid.clientWidth || container.clientWidth;
    const fit = Math.max(1, Math.min(cols, Math.floor((width + 20) / (minPanelWidth + 20))));
    grid.style.gridTemplateColumns = `repeat(${fit}, minmax(0, 1fr))`;
    grid.replaceChildren();
    const panelWidth = (width - 20 * (fit - 1)) / fit;
    for (const p of panels) drawPanel(html("div", { className: "panel" }, grid), p, panelWidth, hidden, panels.length > 1);
  }
  const observer = new ResizeObserver(() => {
    const w = grid.clientWidth;
    if (Math.abs(w - lastWidth) > 4) {
      lastWidth = w;
      draw();
    }
  });
  observer.observe(grid);
  container._observer = observer;
  draw();
}

function drawPanel(host, p, width, hidden, titled) {
  if (titled && p.title) html("p", { className: "panel-title", textContent: p.title }, host);
  const bars = p.series.find((s) => s.kind === "bars");
  const yTicks = p.y.ticks ?? [];
  const longest = Math.max(0, ...yTicks.map((t) => t.label.length));
  const left = Math.min(width * 0.45, Math.max(48, 8 + longest * 6.6)) + (p.ylabel ? 18 : 0);
  const margin = { top: 10, right: 16, bottom: p.xlabel ? 44 : 26, left };
  const plotH = bars || (p.y.ticks && p.y.ticks.length > 4)
    ? Math.max(180, (p.y.ticks?.length ?? 6) * 34)
    : Math.round(Math.min(300, Math.max(200, width * 0.62)));
  const W = Math.max(200, width), H = plotH + margin.top + margin.bottom;
  const iw = W - margin.left - margin.right, ih = plotH;
  const sx = scale(p.x, iw, false), sy = scale(p.y, ih, true);

  const svg = el("svg", { class: "chart", viewBox: `0 0 ${W} ${H}`, role: "img" }, host);
  el("title", {}, svg).textContent = [p.title, p.ylabel && `${p.ylabel} vs. ${p.xlabel}`].filter(Boolean).join(": ");
  const g = el("g", { transform: `translate(${margin.left},${margin.top})` }, svg);
  const clipId = `clip-${Math.random().toString(36).slice(2)}`;
  el("rect", { x: -6, y: -6, width: iw + 12, height: ih + 12 }, el("clipPath", { id: clipId }, el("defs", {}, svg)));

  // grid and axes; x labels that would collide with the previous one are left out (gridline kept)
  let lastRight = -Infinity;
  for (const t of sx.ticks) {
    if (!sx.contains(t.value)) continue;
    const x = sx.map(t.value);
    el("line", { x1: x, y1: 0, x2: x, y2: ih, stroke: "var(--grid)", "stroke-width": 1 }, g);
    const half = (t.label.length * 6.2) / 2;
    if (x - half < lastRight + 6) continue;
    lastRight = x + half;
    const label = el("text", { x, y: ih + 16, "text-anchor": "middle", fill: "var(--text-muted)", "font-size": 11 }, g);
    label.textContent = t.label;
  }
  // Category labels longer than the margin are shortened; the full text stays in a tooltip.
  const maxChars = Math.max(4, Math.floor((left - (p.ylabel ? 26 : 8)) / 6.6));
  for (const t of sy.ticks) {
    if (!sy.contains(t.value)) continue;
    const y = sy.map(t.value);
    if (!bars) el("line", { x1: 0, y1: y, x2: iw, y2: y, stroke: "var(--grid)", "stroke-width": 1 }, g);
    const label = el("text", { x: -8, y: y + 4, "text-anchor": "end", fill: "var(--text-muted)", "font-size": 11 }, g);
    const short = t.label.length > maxChars;
    label.textContent = short ? `${t.label.slice(0, maxChars - 1)}…` : t.label;
    if (short) el("title", {}, label).textContent = t.label;
  }
  el("line", { x1: 0, y1: ih, x2: iw, y2: ih, stroke: "var(--axis)", "stroke-width": 1 }, g);
  if (p.xlabel) {
    const t = el("text", { x: iw / 2, y: ih + 36, "text-anchor": "middle", fill: "var(--text-secondary)", "font-size": 12 }, g);
    t.textContent = p.xlabel;
  }
  if (p.ylabel) {
    const t = el("text", { transform: `translate(${-left + 14},${ih / 2}) rotate(-90)`, "text-anchor": "middle",
                           fill: "var(--text-secondary)", "font-size": 12 }, g);
    t.textContent = p.ylabel;
  }

  const plot = el("g", { "clip-path": `url(#${clipId})` }, g);
  const points = [];  // hover targets: {x, y, series, point}
  const visible = p.series.filter((s) => !s.label || !hidden.has(s.label));
  for (const s of visible) {
    const color = colorOf(s.color);
    if (s.kind === "hline" || s.kind === "vline") {
      const at = s.kind === "hline" ? sy.map(s.value) : sx.map(s.value);
      const coords = s.kind === "hline" ? { x1: 0, y1: at, x2: iw, y2: at } : { x1: at, y1: 0, x2: at, y2: ih };
      el("line", { ...coords, stroke: color, "stroke-width": 1.25, "stroke-dasharray": s.dash ? "4 3" : "none" }, plot);
    } else if (s.kind === "line" || s.kind === "scatter") {
      const pts = s.points.filter(([x, y]) => x !== null && y !== null);
      if (s.kind === "line" && pts.length > 1) {
        const d = pts.map(([x, y], i) => `${i ? "L" : "M"}${sx.map(x).toFixed(1)},${sy.map(y).toFixed(1)}`).join("");
        el("path", { d, fill: "none", stroke: color, "stroke-width": 2, "stroke-linejoin": "round", "stroke-linecap": "round",
                     "stroke-dasharray": s.dash ? "5 4" : "none" }, plot);
      }
      for (const [x, y] of pts) {
        const px = sx.map(x), py = sy.map(y);
        if (s.kind === "scatter" || s.marker)
          el("circle", { cx: px, cy: py, r: s.kind === "scatter" ? 4.5 : 3.5, fill: color, stroke: "var(--surface)", "stroke-width": 2 }, plot);
        points.push({ px, py, s, x, y });
      }
    } else if (s.kind === "bars") {
      drawBars(plot, s, p, sx, sy, ih);
    }
  }
  for (const t of p.texts) {
    const x = t.coords === "data" ? sx.map(t.x) : t.x * iw;
    const y = t.coords === "data" ? sy.map(t.y) : (1 - t.y) * ih;
    // Keep the label inside the panel: one that would run past the right edge ends at its point.
    const overflows = x + 4 + t.text.length * 6.2 > iw + margin.right;
    const node = el("text", { x: overflows ? x - 4 : x + 4, y: y + 12, "text-anchor": overflows ? "end" : "start",
                              fill: "var(--text-secondary)", "font-size": 11 }, g);
    node.textContent = t.text;
  }

  // hover: the nearest point within 24 px
  if (points.length) {
    const ring = el("circle", { r: 6, fill: "none", stroke: "var(--text-primary)", "stroke-width": 1.5, visibility: "hidden" }, g);
    const hit = el("rect", { x: 0, y: 0, width: iw, height: ih, fill: "transparent" }, g);
    hit.addEventListener("pointermove", (ev) => {
      const box = svg.getBoundingClientRect();
      const k = W / box.width;
      const mx = (ev.clientX - box.left) * k - margin.left, my = (ev.clientY - box.top) * k - margin.top;
      let best = null, bestD = (24 * k) ** 2;
      for (const q of points) {
        const d = (q.px - mx) ** 2 + (q.py - my) ** 2;
        if (d < bestD) {
          bestD = d;
          best = q;
        }
      }
      if (!best) {
        ring.setAttribute("visibility", "hidden");
        hideTooltip();
        return;
      }
      ring.setAttribute("cx", best.px);
      ring.setAttribute("cy", best.py);
      ring.setAttribute("visibility", "visible");
      const rows = [{ text: `${p.ylabel || "y"}: ${fmt(best.y)}`, cls: "value" }, { text: `${p.xlabel || "x"}: ${fmt(best.x)}` }];
      if (best.s.label) rows.push({ text: best.s.label, key: keySvg(best.s) });
      if (p.title) rows.push({ text: p.title, cls: "context" });
      showTooltip(ev.clientX, ev.clientY, rows);
    });
    hit.addEventListener("pointerleave", () => {
      ring.setAttribute("visibility", "hidden");
      hideTooltip();
    });
  }
}

/// Bars with a 4 px rounded data end, square at the baseline, at most 24 px thick.
function drawBars(plot, s, p, sx, sy, ih) {
  const horizontal = s.orientation === "h";
  const cats = (horizontal ? p.y.ticks : p.x.ticks) ?? [];
  const band = cats.length > 1 ? Math.abs((horizontal ? sy : sx).map(cats[1].value) - (horizontal ? sy : sx).map(cats[0].value)) : 30;
  const thick = Math.min(24, band * 0.6);
  for (const item of s.items) {
    const cat = cats.reduce((best, c) => (Math.abs(c.value - item.at) < Math.abs(best.value - item.at) ? c : best), cats[0] ?? { label: "" });
    const color = colorOf(item.color);
    let path;
    if (horizontal) {
      const y = sy.map(item.at) - thick / 2, x0 = sx.map(Math.max(0, Math.min(...p.x.lim))), x1 = sx.map(item.value);
      const r = Math.min(4, Math.abs(x1 - x0));
      path = `M${x0},${y}H${x1 - r}Q${x1},${y} ${x1},${y + r}V${y + thick - r}Q${x1},${y + thick} ${x1 - r},${y + thick}H${x0}Z`;
    } else {
      const x = sx.map(item.at) - thick / 2, y0 = sy.map(Math.max(0, Math.min(...p.y.lim))), y1 = sy.map(item.value);
      const r = Math.min(4, Math.abs(y0 - y1));
      path = `M${x},${y0}V${y1 + r}Q${x},${y1} ${x + r},${y1}H${x + thick - r}Q${x + thick},${y1} ${x + thick},${y1 + r}V${y0}Z`;
    }
    const bar = el("path", { d: path, fill: color }, plot);
    bar.addEventListener("pointermove", (ev) =>
      showTooltip(ev.clientX, ev.clientY, [
        { text: `${fmt(item.value)}`, cls: "value" },
        { text: cat.label },
        { text: horizontal ? p.xlabel : p.ylabel, cls: "context" },
      ]));
    bar.addEventListener("pointerleave", hideTooltip);
    bar.style.cursor = "default";
  }
  void ih;
}

/// Every plotted value, per panel: what the tooltips show, without hovering.
function drawTable(host, panels) {
  host.replaceChildren();
  for (const p of panels) {
    const rows = [];
    for (const s of p.series) {
      if (s.kind === "line" || s.kind === "scatter")
        for (const [x, y] of s.points) rows.push([s.label || "", fmt(x), fmt(y)]);
      else if (s.kind === "hline") rows.push([s.label || "reference", "", fmt(s.value)]);
      else if (s.kind === "vline") rows.push([s.label || "reference", fmt(s.value), ""]);
      else if (s.kind === "bars") {
        const cats = (s.orientation === "h" ? p.y.ticks : p.x.ticks) ?? [];
        for (const item of s.items) {
          const cat = cats.reduce((best, c) => (Math.abs(c.value - item.at) < Math.abs(best.value - item.at) ? c : best), cats[0] ?? { label: "" });
          rows.push([cat.label, s.orientation === "h" ? fmt(item.value) : "", s.orientation === "h" ? "" : fmt(item.value)]);
        }
      }
    }
    if (!rows.length) continue;
    if (p.title) html("p", { className: "panel-title", textContent: p.title }, host);
    const t = html("table", {}, host);
    const head = html("tr", {}, html("thead", {}, t));
    for (const h of ["Series", p.xlabel || "x", p.ylabel || "y"]) html("th", { textContent: h }, head);
    const body = html("tbody", {}, t);
    for (const r of rows) {
      const tr = html("tr", {}, body);
      for (const c of r) html("td", { textContent: c }, tr);
    }
  }
}
