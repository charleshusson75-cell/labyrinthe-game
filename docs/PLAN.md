# Implementation plan

Living checklist. ✅ done · 🟡 partial · ⬜ todo. Design rationale lives in [DECISIONS.md](DECISIONS.md).

## Milestone 1 — Core game logic (pure, tested) ✅
- ✅ `grid.js` — cells, directions, edges, coordinates (A1…E5)
- ✅ `maze.js` — validation, BFS / shortest path, random maze generator (no E→S shortcuts), settings bounds
- ✅ `sha256.js` + commitment helpers (tested against `node:crypto`)
- ✅ `match.js` — derived game view: phase, turn order, progress, winner, verification
- ✅ Unit tests (`node --test`)

## Milestone 2 — Networking ✅
- ✅ `session.js` — state, snapshot sync, moves, rematch, resign, chat, heartbeat, persistence hook
- ✅ Transports: PeerJS (online), BroadcastChannel (`?net=local`), in-memory pipe (bot/tests)
- ✅ Host seat binding, room-full rejection, reconnection, seat hand-over before the game starts
- ✅ Self-healing: digest in pings → `resync`; pending move re-sent
- ✅ Protocol tests: full game, lost messages, disconnects, reload, intruder, tampering, resign, chat

## Milestone 3 — Bot ✅
- ✅ Maze designer (easy: random · normal: best of 6 · hard: best of 30 by simulated wall hits)
- ✅ Solver (optimistic planner + noise by difficulty)
- ✅ Expert explorer: Bayesian search over particle beliefs, counts walls, infers the designer's style ([D21](DECISIONS.md))
- ✅ Controller (thinking delays, auto-rematch, banter)
- ✅ Bot-vs-bot test

## Milestone 4 — UI ✅
- ✅ Home: name, create / join / vs computer, settings, saved games, rules
- ✅ Design: wall painting (click/drag), E/S tools, random, clear, live validation, path preview
- ✅ Play: explore board (cursor, click/arrows/WASD/ZQSD/d-pad), own maze with opponent progress, banner, log
- ✅ End: reveal with undiscovered walls dashed, verification, stats, rematch, scoreboard
- ✅ Chat + quick taunts, synthesized sounds (mutable), tab-title turn alerts
- ✅ EN/FR, light (notebook) / dark (chalkboard), phone layout
- ✅ Tab lock, invite link copy/share

## Milestone 5 — Publishing ✅
- ✅ README (rules, run locally, deploy to GitHub Pages, TURN/self-hosting notes)
- ✅ PROTOCOL.md
- ✅ LICENSE, .gitignore, .nojekyll, CI workflow running tests
- ✅ Manual browser test: bot game (incl. reload + rematch), two-tab local game, two-tab PeerJS game
  (incl. guest reload mid-game), tab takeover, mobile layout, light/dark

## Testing log
- 2026-10-21 — 18 automated tests green. Browser: full bot round + rematch; `?net=local` two-tab round;
  real WebRTC two-tab round through the public PeerJS server with a guest reload mid-game — reconnected
  and verified on both sides.
- 2026-10-21 — Published on GitHub Pages; CI green. Live site: two-tab online round over WebRTC,
  guest join screen, fair-play verification ✓.
- 2026-10-21 — First real remote test (friend in France → Safari): guest stuck on "Waiting for the
  host"; host page was not registered on the signaling server. Fixed per D13; reproduced locally
  (guest first, host reopens from "Your games" → auto-connect ~11 s; host reload → back in 2 s).
- 2026-10-21 — Retry: host online, but the connection fails (guest on home Wi-Fi and on a hotspot,
  host on school Wi-Fi): the school network blocks WebRTC incl. PeerJS's relay on port 3478 → D14.
  Added `iceServersUrl` support (tested: connects with a relay list, and falls back when the URL is
  broken). Waiting on a TURN provider account.
- 2026-10-22 — Expert level: 23 automated tests green (5 new for the particle sampler and the
  explorer; the bot-vs-bot protocol test now runs the expert). Browser: level picker shows four levels,
  the expert plays its turns; 5×5 moves take 13 ms median, 47 ms max (budget 150 ms).
- 2026-10-22 — RL P1 (`rl/`): 248 pytest tests green, 205 of them parity checks against JS fixtures;
  `npm test` unchanged and green; CI gains a Python job.
- 2026-10-22 — Expert in `bench` (D22): 251 pytest tests green (3 new, skipped without Node) and 24
  `npm test` tests (1 new: the bridge plays exactly like `simulateSolve`).
- 2026-10-25 — RL P2 learned explorer (D23): 259 pytest tests green (9 new: network on any
  board, planner prior, checkpoint round trip, a tiny training run that saves, resumes and plays in
  `bench`, the adversarial pick); `npm test` unchanged and green (24).
- 2026-10-26 — RL P3 (D25–D27): 272 pytest tests green (13 new: the designer's look-ahead mask
  against brute force on 3×3, BFS distances, valid mazes at every budget, observation and legal
  moves, advantages, the designer learning against a fixed explorer, the entropy controller,
  diversity statistics, PFSP weights, a tiny league that trains, resumes, absorbs exploiters and
  plays in `bench` and `exploit`, the exploiter worker and `--designer-vs`, every Kaggle job's
  command line); `npm test` unchanged and green (24). Kaggle: calibration, stage 0 and league
  run 1 pushed with `rl/kaggle/drive.py`.
- Not yet tested: two different devices / networks end-to-end, Safari iOS as host.

## Bot strength and luck (2026-10-21)

Measured with `node scripts/benchmark.mjs` (bot vs bot; a player finishes on turn *walls hit + 1*,
the starter wins ties):

| | 5×5, 12 walls (default) | 7×7, 27 walls |
|---|---|---|
| hard beats normal | 80% | 93% |
| normal beats easy | 86% | 93% |
| hard vs hard: rounds won by the starter | **74%** | 51% |
| hard vs hard: equal number of turns needed | **49%** | 18% |

- Levels are real, but they are hand-tuned settings (randomness + number of candidate mazes), not
  measured ratings.
- A wall can't be hit twice, so good designs make the explorer hit nearly every wall (11.6 / 12).
  On 5×5 between strong players, half the rounds end in equal turns and the starter takes them.
  "Loser starts next" balances this over a match, not within a round. Bigger boards fix most of it.
- Open decision: default board size, or scoring matches as pairs of rounds (each player starts once).

**Expert level (2026-10-22, [D21](DECISIONS.md)).** Walls hit when exploring each designer's mazes
(`node scripts/benchmark.mjs 4 7 200` / `5 12 200`):

| explorer | 4×4, 7 walls: easy / normal / hard | 5×5, 12 walls: easy / normal / hard |
|---|---|---|
| hard | 4.7 / 6.3 / 6.9 | 7.8 / 10.6 / 11.5 |
| expert | 2.5 / 1.9 / 1.9 | 5.3 / 5.4 / 5.3 |

- Expert beats hard in 100% (4×4) and 99% (5×5) of rounds.
- Expert vs expert on 5×5: the starter wins 61% and turns are equal 15% of the time (hard vs hard:
  80% and 55%). A stronger explorer makes rounds less of a coin toss.

## Next: self-improving bot

Full design: [RL_DESIGN.md](RL_DESIGN.md); decisions D15–D20 (2026-10-22), D21–D23. Ground truth:
`research/exact_solve.mjs` (exact equilibrium on 3×3). Revised phases:
- P1: JAX engine + fixtures + baselines ✅ (2026-10-22): `rl/` ([README](../rl/README.md)). Parity green
  on 203 JS fixtures. Explorer steps/s on one CPU core: 2.5 M on 5×5 (target 10⁵), 0.46 M with the
  hard planner as policy; 10×10: 0.59 M / 0.11 M. Duplicate-format evaluator in place
- P2: explorer learning — step 0 ✅ (2026-10-22): no-learning Bayesian explorer shipped as the
  "expert" level ([D21](DECISIONS.md)); the learned explorer now has to beat it
  - ✅ The expert in the Python evaluator (2026-10-22, [D22](DECISIONS.md)):
    `python -m labyrinthe_rl.bench --pairs expert:hard` runs expert.js through Node
    (`scripts/expert-solve.mjs`). 5×5, 1,000 deals: expert 5.29 walls vs hard 11.54; it hits fewer
    walls in 99.7% of rounds as played, as in D21. 2 minutes on an M1
  - ✅ Learned explorer, first runs (2026-10-25, [D23](DECISIONS.md)): `python -m
    labyrinthe_rl.train_explorer` (PPO, convolutional network with policy / belief / value heads,
    designers uniform + randomMaze + normal + hard + an adversary aimed at the learner). Played in
    `bench` as `learned` (checkpoints in `rl/checkpoints/`). Walls hit on hard's mazes, 1,000 deals:
    - 4×4 (1.45 M steps, 65 min): learned 1.70 vs expert 1.88 (56% of seats) and vs hard 6.86;
    - 5×5 (2.06 M steps, 141 min): learned 4.17 vs expert 5.25 (64% of seats) and vs hard 11.54.
  - 🟡 Still open in P2:
    - uniform mazes: the learned explorer is far behind hard there (5×5: 3.20 walls vs 1.58; the
      expert 2.65);
    - the adversarial pick (worst of 32 mazes) still pushes it near the budget, like the expert;
    - the belief head barely beats the base rate, so planning on it (`--plan`) doesn't help yet;
    - ≈ equilibrium values on 3×3 (needs boards < 4 in training).
- P3: league self-play on 5×5 — runs on Kaggle T4 × 2 (D24); evaluation on the Mac
  - ✅ Code (2026-10-26, [D25](DECISIONS.md)): the learned designer (`designer.py`: E, S, then walls,
    cut sides masked), the league (`league.py`: PFSP over snapshots, exploiters and anchors, magnet
    regularization, exploiter worker on the second GPU), `bench --designers`, the `p3` bots, the
    Kaggle runner (`rl/kaggle/`: kernel template, `drive.py`, private dataset `labyrinthe-p3`)
  - ✅ GPU calibration (2026-10-26, [D26](DECISIONS.md)): T4 trains 6,330 probes/s with 32 × 4,
    1,936 with 64 × 6, 724 with 96 × 8 (Mac: 462 / 81). Only 32 × 4 clears 5,000 → P3 keeps P2's
    network size, in fp32 (fp16 gained nothing). 0.24 GPU h
  - ✅ Stage 0 (2026-10-26, [D27](DECISIONS.md)): P2's recipe from scratch on one T4, 12 M probes in
    38 min. Bench on hard's mazes (1,000 deals): 3.36 walls vs P2's 4.09 (59% of seats) and the
    expert's 5.29 (75%); worse than P2 on uniform mazes (3.83 vs 3.20). 0.66 GPU h
  - ✅ A learned designer against P2's frozen explorer pushes it to 11.9 of 12 walls within 51 k
    mazes, collapsing onto a few mazes ([D27](DECISIONS.md))
  - ✅ Designer fixes ([D27](DECISIONS.md)): canonical wall order (the policy entropy is the maze
    entropy) and an entropy floor of 0.5 nats per wall decision (dual ascent)
  - ✅ League run 1 (2026-10-26, [D28](DECISIONS.md)): 128.6 M probes, 4.0 M mazes, 15 generations,
    10.7 GPU h. P3's designer makes the expert hit 6.65 walls of 12 (earlier designers ≤ 5.4) and P2
    7.83; P3 wins 82% of rounds as played against P2 and 76% against the expert. But its explorer is
    no more robust (worst of 32: 9.45; P2 9.55), designer exploiters still push it to 11+, and only
    65% of P3's mazes are distinct
  - ✅ League run 2 (2026-12-07, [D29](DECISIONS.md), [D30](DECISIONS.md)): exploiter designers
    under the entropy floor, fixed shares, an E/S floor; 262.8 M probes and 8.2 M mazes in all, 31
    generations, 10.7 GPU h. Exploitability +7.6 → +5.2 walls; the designer's mazes 90% distinct over
    ~118 E/S pairs. Its explorer specialized (best on P3's mazes, worse on the classic ones)
  - ✅ Explorer consolidation (2026-12-08, [D31](DECISIONS.md)): designer frozen, the explorer trained
    3.4 h against the whole population. Best all-rounder: 4.34 walls on average over six designers
    (stage 0 4.80, run 1 4.81, expert 5.29), worst of 32 9.29. **Final P3** = this explorer + run 2's
    designer (`rl/checkpoints/p3-*-5x5.npz`): it wins 76% of rounds as played against P2, 78% against
    the expert, 77% against stage 0, 60% against run 1's bot. GPU: 25.85 h over two weeks
  - P3 ends here (D31): worst of 32 (9.29) and the expert's ≥ 7 walls (6.50) not met; the remaining
    exploitability (+5 walls) needs play-time search (P6) rather than more of the same training
- P4: ship ✅ (2026-12-12, [D32](DECISIONS.md)): level **master** on the site. P3's networks run in
  the browser through a hand-written forward pass (`src/bot/p3.js`, weights in `models/p3.*`, 688 kB,
  loaded only for this level), checked against the Python's logits (`tests/p3.test.js`). Learned
  networks on 4×4–6×6; expert's search and hard's designer on bigger boards
- P5: scale to 8×8/10×10
- P6: play-time search
- P7: per-player adaptation from real logs

- 2026-10-22 — Boards up to 10×10 in the game (bot design effort scaled with size, ≤ ~150 ms).

## Ideas / later
- Spectator mode
- Optional turn timer
- Change settings between rounds (today: create a new room)
- WebSocket relay fallback for networks where WebRTC fails
- Hot-seat mode (two players, one device, screens hidden in turn)
- Move-by-move replay at the end of a round
- PWA (installable, offline bot games)
- Edit your name from inside a game
