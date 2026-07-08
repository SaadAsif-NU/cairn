"use strict";

// A small force-directed graph, hand-rolled to match the "from scratch" spirit
// of the engine: O(n^2) repulsion, spring attraction along edges, and gravity to
// the centre, integrated each frame and rendered to a canvas.

const canvas = document.getElementById("graph");
const ctx = canvas.getContext("2d");
const tooltip = document.getElementById("tooltip");

const COMMUNITY_COLORS = [
  "#6366f1", "#22d3ee", "#f59e0b", "#34d399", "#f472b6",
  "#a78bfa", "#38bdf8", "#fb923c", "#4ade80", "#e879f9",
];

const state = {
  nodes: [],
  edges: [],
  byId: new Map(),
  scale: 1,
  offsetX: 0,
  offsetY: 0,
  alpha: 1,
  dragging: null,
  panning: false,
  hover: null,
  dashOffset: 0,
  highlighted: false,
};

function communityColor(community) {
  return COMMUNITY_COLORS[community % COMMUNITY_COLORS.length];
}

function radius(node) {
  return 5 + Math.sqrt(node.score) * 90;
}

// -- data loading -----------------------------------------------------

async function loadGraph() {
  const [graph, info] = await Promise.all([
    fetch("/api/graph").then((r) => r.json()),
    fetch("/api/info").then((r) => r.json()),
  ]);

  const cx = canvas.clientWidth / 2;
  const cy = canvas.clientHeight / 2;
  state.nodes = graph.nodes.map((n, i) => {
    const angle = (i / graph.nodes.length) * Math.PI * 2;
    return {
      ...n,
      x: cx + Math.cos(angle) * 220 + (Math.random() - 0.5) * 40,
      y: cy + Math.sin(angle) * 220 + (Math.random() - 0.5) * 40,
      vx: 0,
      vy: 0,
      active: true,
      onPath: false,
      pinned: false,
    };
  });
  state.byId = new Map(state.nodes.map((n) => [n.id, n]));
  state.edges = graph.edges
    .map((e) => ({
      ...e,
      s: state.byId.get(e.source),
      t: state.byId.get(e.target),
      onPath: false,
    }))
    .filter((e) => e.s && e.t);

  renderStats(info.stats);
  renderSamples(info.samples);
  document.getElementById("loading").classList.add("hidden");
  state.alpha = 1;
}

function renderStats(stats) {
  document.getElementById("stats").textContent =
    `${stats.entities} entities  ·  ${stats.relations} relations  ·  ${stats.communities} communities`;
}

function renderSamples(samples) {
  const container = document.getElementById("samples");
  container.innerHTML = "";
  samples.forEach((question) => {
    const chip = document.createElement("button");
    chip.className = "chip";
    chip.textContent = question;
    chip.addEventListener("click", () => {
      document.getElementById("question").value = question;
      runQuery(question);
    });
    container.appendChild(chip);
  });
}

// -- physics ----------------------------------------------------------

function simulate() {
  const nodes = state.nodes;
  const alpha = state.alpha;
  const REPULSION = 9000;
  const SPRING = 0.02;
  const LENGTH = 90;
  const GRAVITY = 0.015;
  const cx = canvas.clientWidth / 2;
  const cy = canvas.clientHeight / 2;

  for (let i = 0; i < nodes.length; i++) {
    const a = nodes[i];
    for (let j = i + 1; j < nodes.length; j++) {
      const b = nodes[j];
      let dx = a.x - b.x;
      let dy = a.y - b.y;
      let d2 = dx * dx + dy * dy + 0.01;
      const force = (REPULSION * alpha) / d2;
      const d = Math.sqrt(d2);
      const fx = (dx / d) * force;
      const fy = (dy / d) * force;
      a.vx += fx; a.vy += fy;
      b.vx -= fx; b.vy -= fy;
    }
  }

  for (const e of state.edges) {
    let dx = e.t.x - e.s.x;
    let dy = e.t.y - e.s.y;
    const d = Math.sqrt(dx * dx + dy * dy) + 0.01;
    const force = SPRING * (d - LENGTH) * alpha;
    const fx = (dx / d) * force;
    const fy = (dy / d) * force;
    e.s.vx += fx; e.s.vy += fy;
    e.t.vx -= fx; e.t.vy -= fy;
  }

  for (const n of nodes) {
    n.vx += (cx - n.x) * GRAVITY * alpha;
    n.vy += (cy - n.y) * GRAVITY * alpha;
    if (n === state.dragging || n.pinned) { n.vx = 0; n.vy = 0; continue; }
    n.vx *= 0.82;
    n.vy *= 0.82;
    n.x += n.vx;
    n.y += n.vy;
  }

  state.alpha = Math.max(0.02, state.alpha * 0.995);
}

// -- rendering --------------------------------------------------------

function toScreen(x, y) {
  return [x * state.scale + state.offsetX, y * state.scale + state.offsetY];
}
function toWorld(sx, sy) {
  return [(sx - state.offsetX) / state.scale, (sy - state.offsetY) / state.scale];
}

function draw() {
  const dpr = window.devicePixelRatio || 1;
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.clearRect(0, 0, canvas.clientWidth, canvas.clientHeight);

  // edges
  for (const e of state.edges) {
    const [x1, y1] = toScreen(e.s.x, e.s.y);
    const [x2, y2] = toScreen(e.t.x, e.t.y);
    const active = e.s.active && e.t.active;
    ctx.beginPath();
    ctx.moveTo(x1, y1);
    ctx.lineTo(x2, y2);
    if (e.onPath) {
      ctx.strokeStyle = "#f59e0b";
      ctx.lineWidth = 3;
      ctx.setLineDash([6, 6]);
      ctx.lineDashOffset = -state.dashOffset;
    } else {
      ctx.strokeStyle = active ? "rgba(148,163,184,0.35)" : "rgba(148,163,184,0.07)";
      ctx.lineWidth = Math.min(3, 0.6 + e.weight * 0.4);
      ctx.setLineDash([]);
    }
    ctx.stroke();
  }
  ctx.setLineDash([]);

  // nodes
  for (const n of state.nodes) {
    const [x, y] = toScreen(n.x, n.y);
    const r = radius(n) * state.scale;
    const dim = state.highlighted && !n.active;
    ctx.globalAlpha = dim ? 0.18 : 1;

    ctx.beginPath();
    ctx.arc(x, y, r, 0, Math.PI * 2);
    ctx.fillStyle = communityColor(n.community);
    ctx.fill();

    if (n.onPath || n.seed) {
      ctx.lineWidth = 3;
      ctx.strokeStyle = n.onPath ? "#f59e0b" : "#e6ebf5";
      ctx.stroke();
    }

    const showLabel = !dim && (r > 9 || n === state.hover || n.onPath);
    if (showLabel) {
      ctx.globalAlpha = dim ? 0.2 : 1;
      ctx.fillStyle = "#e6ebf5";
      ctx.font = "12px -apple-system, sans-serif";
      ctx.fillText(n.name, x + r + 4, y + 4);
    }
  }
  ctx.globalAlpha = 1;
}

function frame() {
  simulate();
  state.dashOffset = (state.dashOffset + 0.6) % 12;
  draw();
  requestAnimationFrame(frame);
}

// -- query ------------------------------------------------------------

async function runQuery(question) {
  if (!question.trim()) return;
  const res = await fetch("/api/query", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ question }),
  });
  const data = await res.json();
  if (!data.ok) {
    showAnswer("No answer: " + (data.error || "unknown error"), "", []);
    return;
  }
  applyHighlight(data.subgraph);
  showAnswer(data.text, data.path, data.citations);
}

function applyHighlight(subgraph) {
  const activeIds = new Set(subgraph.nodes.map((n) => n.id));
  const pathIds = new Set(subgraph.path);
  const pathPairs = new Set();
  for (let i = 0; i < subgraph.path.length - 1; i++) {
    pathPairs.add(subgraph.path[i] + "|" + subgraph.path[i + 1]);
    pathPairs.add(subgraph.path[i + 1] + "|" + subgraph.path[i]);
  }
  const seeds = new Set(subgraph.nodes.filter((n) => n.seed).map((n) => n.id));

  for (const n of state.nodes) {
    n.active = activeIds.has(n.id);
    n.onPath = pathIds.has(n.id);
    n.seed = seeds.has(n.id);
  }
  for (const e of state.edges) {
    e.onPath = pathPairs.has(e.source + "|" + e.target);
  }
  state.highlighted = true;
  state.alpha = Math.max(state.alpha, 0.5); // reheat so the subgraph settles
}

function showAnswer(text, path, citations) {
  document.getElementById("answer").classList.remove("hidden");
  document.getElementById("answer-text").textContent = text;
  const pathEl = document.getElementById("answer-path");
  if (path && path.length) {
    pathEl.textContent = path.join("  →  ");
    pathEl.style.display = "block";
  } else {
    pathEl.style.display = "none";
  }
  const list = document.getElementById("sources-list");
  list.innerHTML = "";
  (citations || []).slice(0, 3).forEach((c) => {
    const div = document.createElement("div");
    div.className = "source";
    div.textContent = c.length > 220 ? c.slice(0, 219) + "…" : c;
    list.appendChild(div);
  });
  document.getElementById("answer-sources").style.display = citations && citations.length ? "block" : "none";
}

// -- interaction ------------------------------------------------------

function nodeAt(sx, sy) {
  for (let i = state.nodes.length - 1; i >= 0; i--) {
    const n = state.nodes[i];
    const [x, y] = toScreen(n.x, n.y);
    const r = radius(n) * state.scale;
    if ((sx - x) ** 2 + (sy - y) ** 2 <= (r + 3) ** 2) return n;
  }
  return null;
}

function resize() {
  const dpr = window.devicePixelRatio || 1;
  canvas.width = canvas.clientWidth * dpr;
  canvas.height = canvas.clientHeight * dpr;
}

canvas.addEventListener("mousedown", (e) => {
  const node = nodeAt(e.offsetX, e.offsetY);
  if (node) {
    state.dragging = node;
    node.pinned = true;
  } else {
    state.panning = true;
    state.panStart = [e.offsetX - state.offsetX, e.offsetY - state.offsetY];
  }
});

window.addEventListener("mousemove", (e) => {
  const rect = canvas.getBoundingClientRect();
  const sx = e.clientX - rect.left;
  const sy = e.clientY - rect.top;
  if (state.dragging) {
    const [wx, wy] = toWorld(sx, sy);
    state.dragging.x = wx;
    state.dragging.y = wy;
    state.alpha = Math.max(state.alpha, 0.3);
  } else if (state.panning) {
    state.offsetX = sx - state.panStart[0];
    state.offsetY = sy - state.panStart[1];
  } else {
    const node = nodeAt(sx, sy);
    state.hover = node;
    updateTooltip(node, e.clientX, e.clientY);
  }
});

window.addEventListener("mouseup", () => {
  if (state.dragging) state.dragging.pinned = false;
  state.dragging = null;
  state.panning = false;
});

canvas.addEventListener("wheel", (e) => {
  e.preventDefault();
  const factor = e.deltaY < 0 ? 1.1 : 0.9;
  const [wx, wy] = toWorld(e.offsetX, e.offsetY);
  state.scale = Math.min(4, Math.max(0.2, state.scale * factor));
  // keep the point under the cursor fixed
  state.offsetX = e.offsetX - wx * state.scale;
  state.offsetY = e.offsetY - wy * state.scale;
}, { passive: false });

function updateTooltip(node, clientX, clientY) {
  if (!node) {
    tooltip.classList.add("hidden");
    return;
  }
  tooltip.classList.remove("hidden");
  tooltip.style.left = clientX + 14 + "px";
  tooltip.style.top = clientY + 14 + "px";
  tooltip.innerHTML =
    `<div class="t-name">${escapeHtml(node.name)}</div>` +
    `<div class="t-type">${node.type}</div>` +
    `<div class="t-row">importance ${node.score.toFixed(4)} · ${node.mentions} mentions</div>`;
}

function escapeHtml(text) {
  const div = document.createElement("div");
  div.textContent = text;
  return div.innerHTML;
}

function resetView() {
  state.scale = 1;
  state.offsetX = 0;
  state.offsetY = 0;
  state.highlighted = false;
  for (const n of state.nodes) { n.active = true; n.onPath = false; }
  for (const e of state.edges) e.onPath = false;
  state.alpha = 0.8;
  document.getElementById("answer").classList.add("hidden");
}

document.getElementById("ask-form").addEventListener("submit", (e) => {
  e.preventDefault();
  runQuery(document.getElementById("question").value);
});
document.getElementById("reset").addEventListener("click", resetView);
window.addEventListener("resize", resize);

resize();
loadGraph().then(() => frame());
