"use strict";

// ---------------------------------------------------------------- constants

const PRESETS = [
  { label: "Runge 1/(1+25x²)", expr: "1/(1+25x^2)", a: -1, b: 1 },
  { label: "1/(1+x²) on [−5, 5]", expr: "1/(1+x^2)", a: -5, b: 5 },
  { label: "cos(2πx)", expr: "cos(2 pi x)", a: 0, b: 1 },
  { label: "e³ˣ sin(2x)", expr: "exp(3x) sin(2x)", a: 0, b: 0.7853981633974483 },
  { label: "eˣ cos(4x)", expr: "exp(x) cos(4x)", a: -1, b: 1 },
  { label: "|x|", expr: "abs(x)", a: -1, b: 1 },
  { label: "step", expr: "heaviside(x)", a: -1, b: 1 },
];
const SERIES = ["--series-1", "--series-2", "--series-3", "--series-4"];
const DEBOUNCE_MS = 350;
const SLOW_MS = 1500; // after this, say the server may be waking up
const SLIDER_MAX = 60;

const $ = (id) => document.getElementById(id);
const state = {
  catalogue: null,
  methods: {},
  controller: null, // in-flight interpolate requests
  convController: null, // in-flight convergence request
  last: null, // last interpolate results
  lastKey: null, // the inputs those results belong to
  conv: null, // last convergence data
};

// ---------------------------------------------------------------- helpers

function css(name) {
  return getComputedStyle(document.documentElement).getPropertyValue(name).trim();
}

function fmt(v) {
  if (v === null || v === undefined) return "—";
  if (v === 0) return "0";
  const a = Math.abs(v);
  return a >= 1e4 || a < 1e-3 ? v.toExponential(3) : v.toPrecision(4);
}

function el(tag, attrs = {}, text) {
  const node = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs)) {
    if (k === "class") node.className = v;
    else node.setAttribute(k, v);
  }
  if (text !== undefined) node.textContent = text;
  return node;
}

function debounce(fn, ms) {
  let t;
  return (...args) => {
    clearTimeout(t);
    t = setTimeout(() => fn(...args), ms);
  };
}

function setStatus(message, kind = "") {
  const s = $("status");
  if (!message) {
    s.hidden = true;
    return;
  }
  s.hidden = false;
  s.className = "status " + kind;
  s.textContent = message;
}

async function api(path, body, signal) {
  const slow = setTimeout(
    () => setStatus("Computing… (the server may be waking up, this can take a few seconds)"),
    SLOW_MS,
  );
  try {
    const res = await fetch(path, {
      method: body ? "POST" : "GET",
      headers: body ? { "Content-Type": "application/json" } : {},
      body: body ? JSON.stringify(body) : undefined,
      signal,
    });
    const data = await res.json().catch(() => ({}));
    if (!res.ok) throw new Error(data.detail || `request failed (${res.status})`);
    return data;
  } finally {
    clearTimeout(slow);
  }
}

function katexInto(node, tex, display = false) {
  if (window.katex) {
    try {
      window.katex.render(tex, node, { throwOnError: false, displayMode: display });
      return;
    } catch (_) {
      /* fall through to plain text */
    }
  }
  node.textContent = tex;
}

// ---------------------------------------------------------------- controls

function methodSelectOptions(select, { allowNone = false } = {}) {
  select.replaceChildren();
  if (allowNone) select.append(el("option", { value: "" }, "— none —"));
  const families = {};
  for (const m of state.catalogue.methods) (families[m.family] ||= []).push(m);
  for (const [family, list] of Object.entries(families)) {
    const group = el("optgroup", { label: family });
    for (const m of list) group.append(el("option", { value: m.id }, m.name));
    select.append(group);
  }
}

function nodeTypeOptions(select, method, keep) {
  const allowed = state.methods[method]?.node_types || [];
  select.replaceChildren();
  for (const nt of state.catalogue.node_types) {
    if (allowed.includes(nt.id)) select.append(el("option", { value: nt.id }, nt.name));
  }
  if (allowed.includes(keep)) select.value = keep;
  else if (allowed.includes("chebyshev_extrema")) select.value = "chebyshev_extrema";
}

function renderParams() {
  const spec = state.methods[$("method").value];
  const box = $("params");
  box.replaceChildren();
  for (const p of spec.params) {
    const field = el("label", { class: "field" });
    field.append(el("span", {}, p.label));
    let input;
    if (p.kind === "choice") {
      input = el("select", { "data-param": p.name });
      for (const c of p.choices) input.append(el("option", { value: c }, c));
      input.value = p.default;
    } else {
      input = el("input", {
        type: "number",
        "data-param": p.name,
        step: p.kind === "int" ? "1" : "any",
        min: p.minimum ?? "",
        max: p.maximum ?? "",
        value: p.default,
      });
    }
    field.append(input);
    if (p.help) field.append(el("small", {}, p.help));
    box.append(field);
    input.addEventListener("input", scheduleRun);
  }
}

function readParams() {
  const params = {};
  for (const input of $("params").querySelectorAll("[data-param]")) {
    const spec = state.methods[$("method").value].params.find((p) => p.name === input.dataset.param);
    params[spec.name] = spec.kind === "choice" ? input.value : Number(input.value);
  }
  return params;
}

/** n as typed, clamped to [1, max_n] of the selected method; the field shows what is used. */
function currentN() {
  const spec = state.methods[$("method").value];
  const n = Math.min(Math.max(1, Math.round(Number($("n").value) || 1)), spec.max_n);
  if (String(n) !== $("n").value) $("n").value = n;
  return n;
}

function updateNLimits() {
  const spec = state.methods[$("method").value];
  $("n-meaning").textContent = "— " + spec.n_meaning;
  $("n").max = spec.max_n;
  $("n-range").max = Math.min(spec.max_n, SLIDER_MAX);
  if (Number($("n").value) > spec.max_n) $("n").value = spec.max_n;
  $("n-range").value = Math.min(Number($("n").value), Number($("n-range").max));
}

function renderMath() {
  const spec = state.methods[$("method").value];
  const body = $("math-body");
  body.replaceChildren();
  const formula = el("div", { class: "formula" });
  katexInto(formula, spec.formula, true);
  const dl = el("dl");
  for (const [k, v] of [
    ["What it does", spec.description],
    ["When to use it", spec.when_to_use],
    ["Cost", spec.complexity],
    ["n is", spec.n_meaning],
  ]) {
    dl.append(el("dt", {}, k), el("dd", {}, v));
  }
  body.append(formula, dl);
}

function buildCompareRows() {
  const box = $("compare-rows");
  for (let i = 0; i < 2; i++) {
    const row = el("div", { class: "compare-row" });
    const swatch = el("span", { class: "swatch", "aria-hidden": "true" });
    swatch.style.background = `var(${SERIES[i + 1]})`;
    const m = el("select", { "aria-label": `Comparison method ${i + 1}`, "data-compare-method": i });
    const nt = el("select", { "aria-label": `Comparison node type ${i + 1}`, "data-compare-nodes": i });
    methodSelectOptions(m, { allowNone: true });
    nt.disabled = true;
    m.addEventListener("change", () => {
      nt.disabled = !m.value;
      if (m.value) nodeTypeOptions(nt, m.value, $("node-type").value);
      else nt.replaceChildren();
      scheduleRun();
    });
    nt.addEventListener("change", scheduleRun);
    row.append(swatch, m, nt);
    box.append(row);
  }
}

/** The primary method plus any comparison methods, as API method choices. */
function selectedChoices() {
  const choices = [{ method: $("method").value, node_type: $("node-type").value, params: readParams() }];
  for (const m of document.querySelectorAll("[data-compare-method]")) {
    if (!m.value) continue;
    const nt = document.querySelector(`[data-compare-nodes="${m.dataset.compareMethod}"]`);
    choices.push({ method: m.value, node_type: nt.value, params: {} });
  }
  return choices;
}

function problem() {
  return { expr: $("expr").value, a: Number($("a").value), b: Number($("b").value) };
}

// ---------------------------------------------------------------- plotting

function baseLayout(extra = {}) {
  const axis = {
    gridcolor: css("--grid"),
    linecolor: css("--axis"),
    zerolinecolor: css("--axis"),
    tickfont: { color: css("--muted"), size: 11 },
    showline: true,
    automargin: true,
  };
  return {
    paper_bgcolor: css("--surface"),
    plot_bgcolor: css("--surface"),
    font: { family: css("--font"), color: css("--ink-2"), size: 12 },
    margin: { l: 56, r: 12, t: 8, b: 40 },
    hovermode: "x unified",
    hoverlabel: { bgcolor: css("--surface"), bordercolor: css("--border"), font: { color: css("--ink") } },
    legend: { orientation: "h", y: -0.18, font: { color: css("--ink-2") } },
    xaxis: { ...axis, title: { text: "x", font: { size: 12 } }, showspikes: true, spikecolor: css("--axis"), spikethickness: 1, spikemode: "across" },
    yaxis: { ...axis },
    ...extra,
  };
}

const PLOT_CONFIG = { responsive: true, displaylogo: false, modeBarButtonsToRemove: ["select2d", "lasso2d"] };

function seriesLabel(r) {
  const nodes = state.catalogue.node_types.find((t) => t.id === r.node_type)?.name.split(" (")[0] || r.node_type;
  return `${r.method_name} · ${nodes}`;
}

function drawResults(results) {
  const first = results[0];
  const traces = [
    {
      x: first.x, y: first.f, name: "f(x)", mode: "lines",
      line: { color: css("--ink"), width: 2 },
      hovertemplate: "%{y:.6g}",
    },
  ];
  const errTraces = [];
  results.forEach((r, i) => {
    const color = css(SERIES[i]);
    const label = seriesLabel(r);
    traces.push({
      x: r.x, y: r.p, name: label, mode: "lines",
      line: { color, width: 2 }, hovertemplate: "%{y:.6g}",
    });
    traces.push({
      x: r.nodes.x, y: r.nodes.y, name: `${label} nodes`, mode: "markers", showlegend: false,
      marker: { color, size: 8, line: { color: css("--surface"), width: 2 } },
      hoverinfo: "skip",
    });
    // log axis: exact zeros (at the nodes) are dropped rather than plotted at -inf
    errTraces.push({
      x: r.x, y: r.error.map((e) => (e > 0 ? e : null)), name: label, mode: "lines",
      line: { color, width: 2 }, connectgaps: false, hovertemplate: "%{y:.3e}",
    });
  });
  const fvals = first.f.filter((v) => v !== null);
  const lo = Math.min(...fvals), hi = Math.max(...fvals), pad = 0.25 * (hi - lo || 1);
  Plotly.react("plot-main", traces, baseLayout({ yaxis: { ...baseLayout().yaxis, range: [lo - pad, hi + pad] } }), PLOT_CONFIG);
  Plotly.react("plot-error", errTraces, baseLayout({ yaxis: { ...baseLayout().yaxis, type: "log", exponentformat: "power" }, showlegend: results.length > 1 }), PLOT_CONFIG);
}

function stat(label, value, note, color) {
  const box = el("div", { class: "stat" });
  const l = el("div", { class: "label" });
  if (color) {
    const key = el("span", { class: "key", "aria-hidden": "true" });
    key.style.background = color;
    l.append(key);
  }
  l.append(document.createTextNode(label));
  box.append(l, el("div", { class: "value" }, value));
  if (note) box.append(el("div", { class: "note" }, note));
  return box;
}

function drawStats(results) {
  const box = $("stats");
  box.replaceChildren();
  const many = results.length > 1;
  results.forEach((r, i) => {
    const color = many ? css(SERIES[i]) : null;
    const who = many ? ` · ${seriesLabel(r)}` : "";
    box.append(stat("max |f − p|" + who, fmt(r.max_error), null, color));
    if (!many) box.append(stat("L2 error", fmt(r.l2_error)));
    if (!many && state.methods[r.method].has_bound) {
      const note = r.bound_note || `max|f⁽ⁿ⁺¹⁾|/(n+1)! · max|ω|, exact arithmetic; rounding adds ~${fmt(r.rounding_floor)}`;
      box.append(stat("Error bound (estimate)", fmt(r.bound), note));
    }
    if (!many && r.extras.condition_number !== undefined) {
      box.append(stat("cond(M)", fmt(r.extras.condition_number), `ε = ${fmt(r.extras.epsilon)}`));
    }
    if (!many && r.extras.iterations !== undefined) {
      const h = r.extras.cost_history;
      box.append(stat("Descent", `${r.extras.iterations} steps`, `cost ${fmt(h[0])} → ${fmt(h[h.length - 1])}`));
    }
  });
  const warnings = $("warnings");
  warnings.replaceChildren();
  const all = results.flatMap((r) => r.warnings.map((w) => (many ? `${r.method_name}: ${w}` : w)));
  for (const w of all) warnings.append(el("li", {}, w));
  warnings.hidden = all.length === 0;
}

// ---------------------------------------------------------------- actions

async function runInterpolate() {
  if (!state.catalogue) return;
  state.controller?.abort();
  const controller = (state.controller = new AbortController());
  const n = currentN();
  const common = { ...problem(), n, points: 600 };
  const key = JSON.stringify({ ...problem(), n, choice: selectedChoices()[0] });
  document.body.classList.add("busy");
  try {
    const results = await Promise.all(
      selectedChoices().map((c) => {
        const spec = state.methods[c.method];
        return api("/api/interpolate", { ...common, ...c, n: Math.min(n, spec.max_n) }, controller.signal);
      }),
    );
    state.last = results;
    state.lastKey = key;
    setStatus("");
    $("expr").removeAttribute("aria-invalid");
    katexInto($("expr-preview"), "f(x) = " + results[0].expr_latex);
    drawStats(results);
    drawResults(results);
  } catch (err) {
    if (err.name === "AbortError") return;
    setStatus(state.last ? `${err.message} (the charts still show the last valid result)` : err.message, "error");
    if (/function|character|name|number|divides|constant/i.test(err.message)) {
      $("expr").setAttribute("aria-invalid", "true");
    }
  } finally {
    if (state.controller === controller) document.body.classList.remove("busy");
  }
}

const scheduleRun = debounce(runInterpolate, DEBOUNCE_MS);

async function runConvergence() {
  const from = Number($("conv-from").value), to = Number($("conv-to").value);
  const step = Math.max(1, Number($("conv-step").value));
  const nValues = [];
  for (let n = from; n <= to && nValues.length < 30; n += step) nValues.push(n);
  if (!nValues.length) {
    setStatus("Choose n from ≤ to.", "error");
    return;
  }
  const choices = selectedChoices();
  state.convController?.abort();
  const controller = (state.convController = new AbortController());
  document.body.classList.add("busy");
  try {
    const data = await api(
      "/api/convergence",
      { ...problem(), methods: choices, n_values: nValues },
      controller.signal,
    );
    setStatus("");
    state.conv = data;
    drawConvergence(data);
  } catch (err) {
    if (err.name !== "AbortError") setStatus(err.message, "error");
  } finally {
    if (state.convController === controller) document.body.classList.remove("busy");
  }
}

function drawConvergence(data) {
  const metric = $("conv-metric").value;
  const traces = data.series.map((s, i) => ({
    x: data.n_values,
    y: s[metric],
    name: seriesLabel(s),
    mode: "lines+markers",
    line: { color: css(SERIES[i]), width: 2 },
    marker: { color: css(SERIES[i]), size: 8, line: { color: css("--surface"), width: 2 } },
    hovertemplate: "%{y:.3e}",
  }));
  const layout = baseLayout({
    yaxis: { ...baseLayout().yaxis, type: "log", exponentformat: "power", title: { text: metric === "max_error" ? "max |f − p|" : "L2 error" } },
  });
  layout.xaxis.title = { text: "n" };
  Plotly.react("plot-conv", traces, layout, PLOT_CONFIG);

  // the same numbers as a table (also the accessible view of the chart)
  const table = $("conv-table");
  table.replaceChildren();
  const head = el("tr");
  head.append(el("th", {}, "n"));
  for (const s of data.series) head.append(el("th", {}, seriesLabel(s)));
  table.append(el("thead"));
  table.tHead.append(head);
  const body = el("tbody");
  data.n_values.forEach((n, row) => {
    const tr = el("tr");
    tr.append(el("td", {}, String(n)));
    for (const s of data.series) {
      const v = s[metric][row];
      const td = el("td", v === null ? { class: "na", title: s.notes[row] || "" } : {}, v === null ? "n/a" : fmt(v));
      tr.append(td);
    }
    body.append(tr);
  });
  table.append(body);
}

async function runCheck() {
  const c = selectedChoices()[0];
  const n = currentN();
  const key = JSON.stringify({ ...problem(), n, choice: c });
  const box = $("check-result");
  try {
    const r = await api("/api/evaluate", { ...problem(), ...c, n, x0: Number($("x0").value) });
    setStatus("");
    box.replaceChildren(
      stat("f(x₀)", fmt(r.f)),
      stat("p(x₀)", fmt(r.p)),
      stat("|f(x₀) − p(x₀)|", fmt(r.abs_error)),
      stat("Relative error", fmt(r.rel_error)),
    );
    // only compare with a bound computed for exactly these inputs
    const last = state.lastKey === key ? state.last[0] : null;
    if (last && last.bound !== null) {
      const tolerance = last.bound + (last.rounding_floor || 0);
      const ok = r.abs_error !== null && r.abs_error <= tolerance;
      box.append(
        stat("Within the error bound?", ok ? "Yes" : "No", `bound ${fmt(last.bound)} + rounding ~${fmt(last.rounding_floor)}`),
      );
    }
  } catch (err) {
    setStatus(err.message, "error");
  }
}

function runRungeDemo() {
  $("expr").value = "1/(1+25x^2)";
  $("a").value = -1;
  $("b").value = 1;
  $("method").value = "barycentric";
  onMethodChange();
  $("node-type").value = "equidistant";
  const [m1, m2] = document.querySelectorAll("[data-compare-method]");
  const [n1, n2] = document.querySelectorAll("[data-compare-nodes]");
  m1.value = "barycentric";
  n1.disabled = false;
  nodeTypeOptions(n1, "barycentric", "chebyshev_extrema");
  m2.value = "cubic_spline";
  n2.disabled = false;
  nodeTypeOptions(n2, "cubic_spline", "equidistant");
  $("conv-from").value = 2;
  $("conv-to").value = 60;
  $("conv-step").value = 2;
  scheduleRun();
  runConvergence();
}

function onMethodChange() {
  nodeTypeOptions($("node-type"), $("method").value, $("node-type").value);
  renderParams();
  updateNLimits();
  renderMath();
}

function selectTab(id) {
  for (const tab of document.querySelectorAll('[role="tab"]')) {
    const on = tab.id === id;
    tab.setAttribute("aria-selected", on);
    $(tab.getAttribute("aria-controls")).hidden = !on;
  }
  // Plotly needs a resize once a hidden chart becomes visible
  window.dispatchEvent(new Event("resize"));
  if (id === "tab-conv" && !state.conv) runConvergence();
}

function applyTheme(theme) {
  if (theme) document.documentElement.dataset.theme = theme;
  try {
    if (theme) localStorage.setItem("theme", theme);
  } catch (_) {
    /* storage unavailable: theme just isn't remembered */
  }
  // redraw from the data already on the page: only the colours change
  if (state.last) drawResults(state.last);
  if (state.conv) drawConvergence(state.conv);
}

// ---------------------------------------------------------------- start

async function init() {
  try {
    const saved = localStorage.getItem("theme");
    if (saved) document.documentElement.dataset.theme = saved;
  } catch (_) {
    /* ignore */
  }
  for (const p of PRESETS) {
    const chip = el("button", { type: "button", class: "chip" }, p.label);
    chip.addEventListener("click", () => {
      $("expr").value = p.expr;
      $("a").value = p.a;
      $("b").value = p.b;
      scheduleRun();
    });
    document.querySelector(".presets").append(chip);
  }
  try {
    state.catalogue = await api("/api/methods");
  } catch (err) {
    setStatus("Could not reach the API: " + err.message, "error");
    return;
  }
  for (const m of state.catalogue.methods) state.methods[m.id] = m;
  methodSelectOptions($("method"));
  $("method").value = "barycentric";
  buildCompareRows();
  onMethodChange();
  $("node-type").value = "equidistant";

  $("method").addEventListener("change", () => {
    onMethodChange();
    scheduleRun();
  });
  for (const id of ["expr", "a", "b", "node-type"]) $(id).addEventListener("input", scheduleRun);
  $("n-range").addEventListener("input", () => {
    $("n").value = $("n-range").value;
    scheduleRun();
  });
  $("n").addEventListener("input", () => {
    $("n-range").value = Math.min(Number($("n").value), Number($("n-range").max));
    scheduleRun();
  });
  $("n").addEventListener("change", currentN); // show the clamped value once editing ends
  $("conv-run").addEventListener("click", runConvergence);
  $("conv-metric").addEventListener("change", () => state.conv && drawConvergence(state.conv));
  $("runge-demo").addEventListener("click", () => {
    selectTab("tab-conv");
    runRungeDemo();
  });
  $("check-run").addEventListener("click", runCheck);
  for (const tab of document.querySelectorAll('[role="tab"]')) {
    tab.addEventListener("click", () => selectTab(tab.id));
  }
  $("theme-toggle").addEventListener("click", () => {
    const dark = css("--page") === "#0d0d0d";
    applyTheme(dark ? "light" : "dark");
  });
  window.matchMedia("(prefers-color-scheme: dark)").addEventListener("change", () => applyTheme());
  runInterpolate();
}

document.addEventListener("DOMContentLoaded", init);
