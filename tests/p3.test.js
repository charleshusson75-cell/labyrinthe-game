// The master level's networks (src/bot/p3.js) against the Python that trained them: same legal
// moves and same logits on fixed positions (tests/fixtures/p3-parity.json, written by
// `python -m labyrinthe_rl.export_web`), and valid mazes / finished explorations in play.

import { test } from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';

import { allEdges } from '../src/game/grid.js';
import { mazeIssues, isOpen, randomMaze } from '../src/game/maze.js';
import { progressOf } from '../src/game/match.js';
import { seededRng } from '../src/game/random.js';
import { designerLogits, designerStart, explorerLogits, masterMaze, masterProbe, parseModel } from '../src/bot/p3.js';

const root = new URL('../', import.meta.url);
const manifest = JSON.parse(readFileSync(new URL('models/p3.json', root)));
const bin = readFileSync(new URL('models/p3.bin', root));
const model = parseModel(manifest, bin.buffer.slice(bin.byteOffset, bin.byteOffset + bin.byteLength));
const fixtures = JSON.parse(readFileSync(new URL('tests/fixtures/p3-parity.json', root)));

const TOL = 2e-3; // float32 in JAX vs float32 storage with double products here, logits rounded to 1e-6

test('explorer logits match the Python on fixed positions', () => {
  assert.ok(fixtures.explorer.length > 50);
  for (const f of fixtures.explorer) {
    const progress = { visited: new Set(f.visited), open: new Set(f.open), walls: new Set(f.known_walls), hits: f.hits };
    const got = explorerLogits(model, f.size, progress, f.entrance, f.exit, f.walls);
    assert.deepEqual([...got.keys()].sort(), Object.keys(f.logits).sort());
    for (const [k, v] of Object.entries(f.logits)) assert.ok(Math.abs(got.get(k) - v) < TOL, `${k}: ${got.get(k)} vs ${v}`);
    const best = Object.entries(f.logits).sort((a, b) => b[1] - a[1]);
    if (best.length < 2 || best[0][1] - best[1][1] > 10 * TOL) {
      const p = masterProbe(model, { size: f.size, progress, entrance: f.entrance, exit: f.exit, wallCount: f.walls });
      const keys = allEdges(f.size);
      const n = p.dir === 'R' ? p.from + 1 : p.dir === 'L' ? p.from - 1 : p.dir === 'D' ? p.from + f.size : p.from - f.size;
      assert.equal(keys.find((k) => k === `${Math.min(p.from, n)}-${Math.max(p.from, n)}`), f.best);
    }
  }
});

test('designer legal moves and logits match the Python', () => {
  assert.ok(fixtures.designer.length > 50);
  for (const f of fixtures.designer) {
    const s = designerStart(f.size, f.budget);
    Object.assign(s, { t: f.t, entrance: f.entrance, exit: f.exit, last: f.last, placed: f.walls.length });
    for (const e of f.walls) s.walls[e] = true;
    const { legal, logits } = designerLogits(model, f.size, s);
    assert.deepEqual(legal, f.legal);
    logits.forEach((v, i) => assert.ok(Math.abs(v - f.logits[i]) < TOL, `t=${f.t} action ${legal[i]}: ${v} vs ${f.logits[i]}`));
  }
});

test('the master designer makes valid, varied mazes', () => {
  const rng = seededRng(3);
  for (const [size, walls] of [[4, 7], [5, 12], [5, 8], [6, 19]]) {
    const seen = new Set();
    for (let i = 0; i < 6; i++) {
      const maze = masterMaze(model, { size, walls }, rng);
      assert.deepEqual(mazeIssues(maze, { size, walls }), []);
      seen.add(JSON.stringify(maze));
    }
    assert.ok(seen.size >= 5, `${size}×${size}: ${seen.size} distinct of 6`);
  }
  // more walls than (N−1)² can leave no room: the designer says so instead of breaking a rule
  const crowded = masterMaze(model, { size: 4, walls: 13 }, rng);
  assert.ok(crowded === null || mazeIssues(crowded, { size: 4, walls: 13 }).length === 0);
});

test('the master explorer finishes explorations', () => {
  const rng = seededRng(5);
  for (const size of [4, 5, 6]) {
    const settings = { size, walls: Math.round(0.75 * (size - 1) ** 2) };
    for (let i = 0; i < 3; i++) {
      const maze = randomMaze(settings, rng);
      const walls = new Set(maze.walls);
      const probes = [];
      let done = false;
      for (let guard = 0; guard < 4 * size * size && !done; guard++) {
        const progress = progressOf(probes, maze.entrance, size);
        if (progress.visited.has(maze.exit)) done = true;
        else {
          const p = masterProbe(model, { size, progress, entrance: maze.entrance, exit: maze.exit, wallCount: walls.size });
          probes.push({ from: p.from, dir: p.dir, open: isOpen(walls, p.from, p.dir, size) });
        }
      }
      assert.ok(done, `${size}×${size}: exit not reached`);
    }
  }
});
