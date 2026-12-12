// The "master" level (docs/DECISIONS.md D31, D32): P3's learned explorer and designer, two small
// convolutional networks trained by self-play (rl/), run here with a hand-written forward pass.
//
// The weights come from models/p3.json + models/p3.bin (exported by `python -m
// labyrinthe_rl.export_web`) and are loaded only when the level is played. Everything below mirrors
// rl/labyrinthe_rl: the maze as a (2N+1)×(2N+1) image (lattice.py, designer.py), the residual tower
// (network.py), and the designer's rule that keeps every maze valid (designer.next_wall_mask).
// tests/p3.test.js checks this code against logits computed by the Python on fixed positions.

import { allEdges, DIRS, edgeKey, neighbor } from '../game/grid.js';

const MODEL_URL = new URL('../../models/p3.json', import.meta.url);

// ------------------------------------------------------------------ loading

/** Build the two networks from the manifest and the raw float32 weights. */
export function parseModel(manifest, buffer) {
  const floats = new Float32Array(buffer, 0, manifest.floats);
  const net = (entry) => {
    const t = {};
    for (const { name, shape, offset } of entry.tensors) {
      t[name] = { shape, data: floats.subarray(offset, offset + shape.reduce((a, b) => a * b, 1)) };
    }
    return { ...entry, t };
  };
  return { explorer: net(manifest.explorer), designer: net(manifest.designer) };
}

let loading = null;

/** Fetch the model once (it is shared by every game). Rejects if the files can't be loaded. */
export function loadModel(url = MODEL_URL) {
  if (!loading) {
    loading = (async () => {
      const manifest = await (await fetch(url)).json();
      const res = await fetch(new URL(url.toString().replace(/\.json$/, '.bin')));
      if (!res.ok) throw new Error(`model weights: HTTP ${res.status}`);
      return parseModel(manifest, await res.arrayBuffer());
    })();
    loading.catch(() => (loading = null)); // a later game may retry
  }
  return loading;
}

// ------------------------------------------------------------------ the network (network.py)

/** 3×3 convolution, dilation d, zero "SAME" padding, on an L×L image with channels last. */
function conv3(x, L, cin, { data: w }, { data: b }, cout, d) {
  const y = new Float32Array(L * L * cout);
  for (let i = 0; i < L; i++) {
    for (let j = 0; j < L; j++) {
      const p = (i * L + j) * cout;
      for (let o = 0; o < cout; o++) y[p + o] = b[o];
      for (let ki = 0; ki < 3; ki++) {
        const ii = i + (ki - 1) * d;
        if (ii < 0 || ii >= L) continue;
        for (let kj = 0; kj < 3; kj++) {
          const jj = j + (kj - 1) * d;
          if (jj < 0 || jj >= L) continue;
          const q = (ii * L + jj) * cin;
          const wk = (ki * 3 + kj) * cin * cout;
          for (let c = 0; c < cin; c++) {
            const v = x[q + c];
            if (v === 0) continue;
            const wc = wk + c * cout;
            for (let o = 0; o < cout; o++) y[p + o] += v * w[wc + o];
          }
        }
      }
    }
  }
  return y;
}

const relu = (a) => {
  for (let i = 0; i < a.length; i++) if (a[i] < 0) a[i] = 0;
  return a;
};

/** The residual tower (network.trunk): features float32[L·L·C]. */
function trunk(net, obs, L) {
  const C = net.channels;
  const planes = net.planes.length;
  let h = relu(conv3(obs, L, planes, net.t['stem/w'], net.t['stem/b'], C, 1));
  for (let k = 0; k < net.blocks; k++) {
    const d = net.dilations[k % net.dilations.length];
    const g = (n) => net.t[`blocks/${k}/${n}`];
    const y = relu(conv3(h, L, C, g('c1/w'), g('c1/b'), C, d));
    // global pooling bias: mean and max over the board → dense → added to every pixel
    const pooled = new Float32Array(2 * C).fill(0);
    for (let c = 0; c < C; c++) pooled[C + c] = -Infinity;
    for (let p = 0; p < L * L; p++) {
      for (let c = 0; c < C; c++) {
        const v = y[p * C + c];
        pooled[c] += v;
        if (v > pooled[C + c]) pooled[C + c] = v;
      }
    }
    for (let c = 0; c < C; c++) pooled[c] /= L * L;
    const gw = g('g/w').data;
    const bias = Float32Array.from(g('g/b').data);
    for (let r = 0; r < 2 * C; r++) for (let c = 0; c < C; c++) bias[c] += pooled[r] * gw[r * C + c];
    for (let p = 0; p < L * L; p++) for (let c = 0; c < C; c++) y[p * C + c] += bias[c];
    const z = conv3(y, L, C, g('c2/w'), g('c2/b'), C, d);
    for (let i = 0; i < h.length; i++) h[i] = Math.max(0, h[i] + z[i]);
  }
  return h;
}

/** 1×1 head, output channel `o`, read at the given pixels. */
function head(net, h, pixels, o = 0) {
  const C = net.channels;
  const { shape, data: w } = net.t['head/w'];
  const out = shape[3];
  const b = net.t['head/b'].data[o];
  return pixels.map((p) => {
    let s = b;
    for (let c = 0; c < C; c++) s += h[p * C + c] * w[c * out + o];
    return s;
  });
}

// ------------------------------------------------------------------ the lattice (lattice.py)

const lattices = new Map();

/** Pixel of every edge and cell, and of the outer border's sides, cached per board size. */
function lattice(size) {
  let g = lattices.get(size);
  if (g) return g;
  const L = 2 * size + 1;
  const keys = allEdges(size);
  const sides = keys.map((k) => {
    const [a, b] = k.split('-').map(Number);
    const r = Math.floor(a / size);
    const c = a % size;
    return b === a + 1 ? (2 * r + 1) * L + 2 * c + 2 : (2 * r + 2) * L + 2 * c + 1;
  });
  const cells = Array.from({ length: size * size }, (_, a) => (2 * Math.floor(a / size) + 1) * L + 2 * (a % size) + 1);
  const border = [];
  for (let k = 1; k < L; k += 2) border.push(k, (L - 1) * L + k, k * L, k * L + L - 1);
  // per cell and direction (U, R, D, L): the edge index, −1 on the border
  const index = new Map(keys.map((k, i) => [k, i]));
  const edgeOf = (cell, dir) => {
    const n = neighbor(cell, dir, size);
    return n < 0 ? -1 : index.get(edgeKey(cell, n));
  };
  g = { size, L, keys, index, sides, cells, border, edgeOf };
  lattices.set(size, g);
  return g;
}

// ------------------------------------------------------------------ the explorer (lattice.observe)

const X = { OPEN: 0, WALL: 1, UNKNOWN: 2, REACHED: 3, ENTRANCE: 4, EXIT: 5, CELL: 6, W_TOTAL: 7, W_FOUND: 8, SIZE: 9 };

/** The explorer's observation of a game in progress (`progress` as match.js progressOf builds it). */
export function explorerObservation(size, { visited, open, walls }, entrance, exit, wallCount, hits) {
  const g = lattice(size);
  const P = 10;
  const obs = new Float32Array(g.L * g.L * P);
  const set = (pixel, plane, v = 1) => (obs[pixel * P + plane] = v);
  g.keys.forEach((k, e) => set(g.sides[e], open.has(k) ? X.OPEN : walls.has(k) ? X.WALL : X.UNKNOWN));
  for (const p of g.border) set(p, X.WALL);
  g.cells.forEach((p, c) => {
    set(p, X.CELL);
    if (visited.has(c)) set(p, X.REACHED);
    if (c === entrance) set(p, X.ENTRANCE);
    if (c === exit) set(p, X.EXIT);
  });
  const M = g.keys.length;
  for (let p = 0; p < g.L * g.L; p++) {
    set(p, X.W_TOTAL, wallCount / M);
    set(p, X.W_FOUND, hits / M);
    set(p, X.SIZE, size / 10);
  }
  return obs;
}

/** Policy logits of every legal probe, by edge key (the network's own scale). */
export function explorerLogits(model, size, progress, entrance, exit, wallCount) {
  const g = lattice(size);
  const net = model.explorer;
  const h = trunk(net, explorerObservation(size, progress, entrance, exit, wallCount, progress.hits), g.L);
  const logits = head(net, h, g.sides, 0);
  const out = new Map();
  g.keys.forEach((k, e) => {
    if (progress.open.has(k) || progress.walls.has(k)) return;
    const [a, b] = k.split('-').map(Number);
    if (progress.visited.has(a) || progress.visited.has(b)) out.set(k, logits[e]);
  });
  return out;
}

/** The master explorer's probe: the most likely legal one (greedy, as measured in D31). */
export function masterProbe(model, { size, progress, entrance, exit, wallCount }) {
  let best = null;
  let top = -Infinity;
  for (const [k, v] of explorerLogits(model, size, progress, entrance, exit, wallCount)) {
    if (v > top) [best, top] = [k, v];
  }
  if (!best) return null;
  const [a, b] = best.split('-').map(Number);
  const from = progress.visited.has(a) ? a : b;
  const to = from === a ? b : a;
  return { from, dir: DIRS.find((d) => neighbor(from, d, size) === to) };
}

// ------------------------------------------------------------------ the designer (designer.py)

const D = { WALL: 0, SETTLED: 1, PENDING: 2, LEGAL: 3, ENTRANCE: 4, EXIT: 5, CELL: 6, DIST_E: 7, DIST_S: 8, PHASE_E: 9, PHASE_S: 10, W_TOTAL: 11, W_LEFT: 12, PATH: 13, SIZE: 14 };

/** BFS distances from `start` through the sides without a wall (−1 = unreachable). */
function distances(g, walls, start) {
  const dist = new Array(g.size * g.size).fill(-1);
  dist[start] = 0;
  const queue = [start];
  for (let i = 0; i < queue.length; i++) {
    const c = queue[i];
    for (const d of DIRS) {
      const e = g.edgeOf(c, d);
      if (e < 0 || walls[e]) continue;
      const n = neighbor(c, d, g.size);
      if (dist[n] < 0) {
        dist[n] = dist[c] + 1;
        queue.push(n);
      }
    }
  }
  return dist;
}

/**
 * The sides that can take the next wall (designer.next_wall_mask): after the last wall, and such that
 * the walls left still fit after it with the exit reachable, i.e. (sides after e) − (fewest sides
 * after e on an E→S path, settled open sides free) ≥ walls left − 1.
 */
export function nextWallMask(size, walls, last, entrance, exit, left) {
  const g = lattice(size);
  const M = g.keys.length;
  const mask = new Array(M).fill(false);
  for (let cand = last + 1; cand < M; cand++) {
    if (walls[cand]) continue;
    // 0-1 BFS: walls and cand impassable, sides before cand free, sides after cost 1
    const dist = new Array(g.size * g.size).fill(Infinity);
    dist[entrance] = 0;
    const dq = [entrance];
    while (dq.length) {
      const c = dq.shift();
      for (const d of DIRS) {
        const e = g.edgeOf(c, d);
        if (e < 0 || walls[e] || e === cand) continue;
        const n = neighbor(c, d, g.size);
        const w = e > cand ? 1 : 0;
        if (dist[c] + w < dist[n]) {
          dist[n] = dist[c] + w;
          if (w === 0) dq.unshift(n);
          else dq.push(n);
        }
      }
    }
    mask[cand] = dist[exit] < Infinity && M - 1 - cand - dist[exit] >= left - 1;
  }
  return mask;
}

/** A designer state: { budget, t, entrance, exit, walls: bool[E], placed, last }. */
export function designerStart(size, budget) {
  return { budget, t: 0, entrance: -1, exit: -1, walls: new Array(lattice(size).keys.length).fill(false), placed: 0, last: -1 };
}

/** (observation, legal actions) of a designer state; actions are the N² cells, then the edges. */
export function designerObservation(size, s) {
  const g = lattice(size);
  const P = 15;
  const N2 = size * size;
  const M = g.keys.length;
  const obs = new Float32Array(g.L * g.L * P);
  const set = (pixel, plane, v = 1) => (obs[pixel * P + plane] = v);
  const walling = s.t >= 2;
  const e = Math.max(s.entrance, 0);
  const x = Math.max(s.exit, 0);
  const nxt = walling ? nextWallMask(size, s.walls, s.last, e, x, s.budget - s.placed) : new Array(M).fill(false);
  for (let k = 0; k < M; k++) {
    const p = g.sides[k];
    if (s.walls[k]) set(p, D.WALL);
    else if (k <= s.last) set(p, D.SETTLED);
    if (k > s.last) set(p, D.PENDING);
    if (nxt[k]) set(p, D.LEGAL);
  }
  for (const p of g.border) set(p, D.WALL);
  const hasE = s.entrance >= 0;
  const hasS = s.exit >= 0;
  const de = distances(g, s.walls, e);
  const ds = distances(g, s.walls, x);
  g.cells.forEach((p, c) => {
    set(p, D.CELL);
    if (hasE && c === e) set(p, D.ENTRANCE);
    if (hasS && c === x) set(p, D.EXIT);
    if (hasE && de[c] >= 0) set(p, D.DIST_E, (de[c] + 1) / N2);
    if (hasS && ds[c] >= 0) set(p, D.DIST_S, (ds[c] + 1) / N2);
  });
  const path = hasE && hasS ? Math.max(de[x], 0) / N2 : 0;
  const constants = [[D.PHASE_E, s.t === 0 ? 1 : 0], [D.PHASE_S, s.t === 1 ? 1 : 0], [D.W_TOTAL, s.budget / M],
    [D.W_LEFT, (s.budget - s.placed) / M], [D.PATH, path], [D.SIZE, size / 10]];
  for (let p = 0; p < g.L * g.L; p++) for (const [plane, v] of constants) set(p, plane, v);
  const legal = [];
  if (s.t === 0) {
    for (let c = 0; c < N2; c++) legal.push(c);
  } else if (s.t === 1) {
    for (let c = 0; c < N2; c++) if (c !== e) legal.push(c);
  } else {
    nxt.forEach((ok, k) => ok && legal.push(N2 + k));
  }
  return { obs, legal };
}

/** Designer logits of the legal actions of a state. */
export function designerLogits(model, size, s) {
  const g = lattice(size);
  const { obs, legal } = designerObservation(size, s);
  const net = model.designer;
  const h = trunk(net, obs, g.L);
  const N2 = size * size;
  const pixels = legal.map((a) => (a < N2 ? g.cells[a] : g.sides[a - N2]));
  return { legal, logits: head(net, h, pixels, 0) };
}

export function designerStep(size, s, action) {
  const N2 = size * size;
  const n = { ...s, walls: s.walls.slice(), t: s.t + 1 };
  if (s.t === 0) n.entrance = action;
  else if (s.t === 1) n.exit = action;
  else {
    n.walls[action - N2] = true;
    n.placed++;
    n.last = action - N2;
  }
  return n;
}

/**
 * A maze from the master designer: it samples its policy (so its mazes vary), E then S then the walls
 * in increasing edge order. Returns null if the budget doesn't fit (more than (N−1)² walls).
 */
export function masterMaze(model, { size, walls: budget }, rng = Math.random) {
  let s = designerStart(size, budget);
  while (s.t < 2 || s.placed < budget) {
    const { legal, logits } = designerLogits(model, size, s);
    if (!legal.length) return null;
    const top = Math.max(...logits);
    const p = logits.map((v) => Math.exp(v - top));
    let u = rng() * p.reduce((a, b) => a + b, 0);
    let i = 0;
    while (i < p.length - 1 && (u -= p[i]) > 0) i++;
    s = designerStep(size, s, legal[i]);
  }
  const keys = lattice(size).keys;
  return { walls: keys.filter((_, k) => s.walls[k]), entrance: s.entrance, exit: s.exit };
}
