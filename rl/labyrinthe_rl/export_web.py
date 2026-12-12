"""Export P3's agents for the website (P4, DECISIONS.md D32): the networks' weights as one binary file
the browser loads, and fixtures that pin the browser's forward pass to this one.

    python -m labyrinthe_rl.export_web [--explorer rl/checkpoints/p3-explorer-5x5.npz]
                                       [--designer rl/checkpoints/p3-designer-5x5.npz]
                                       [--out models/p3] [--fixtures tests/fixtures/p3-parity.json]

Writes `<out>.bin` (every parameter as little-endian float32, one after the other) and `<out>.json`
(for each network: its shape, dilations, input planes and every tensor's name, shape and offset in
the .bin, plus where the weights came from). src/bot/p3.js reads them; the game loads them only
when someone picks the level that uses them.

The fixtures hold explorer and designer positions with the logits this network gives on them
(tests/p3.test.js checks the browser code against them): explorer positions from greedy explorations
of uniform and randomMaze mazes on 4×4 to 6×6, designer positions from sampled designs.
"""

import argparse
import hashlib
import json
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from . import designer, lattice, learned, network
from .engine import init, legal_mask, step
from .geometry import default_wall_budget, geometry
from .mazes import sample_mazes

ROOT = Path(__file__).resolve().parents[2]


def tensors(params: dict) -> list:
    """(name, array) for every parameter, in a fixed order."""
    flat = learned.flatten(params, "p")
    return sorted(((k[2:], np.asarray(v, dtype="<f4")) for k, v in flat.items()), key=lambda kv: kv[0])


def export(explorer_path, designer_path, out) -> dict:
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    blobs, manifest, offset = [], {"version": 1, "format": "float32 little-endian, offsets in floats"}, 0
    for role, path, planes in (("explorer", explorer_path, lattice.PLANES), ("designer", designer_path, designer.D_PLANES)):
        params, meta, _ = learned.load(path)
        entry = {
            "channels": meta["net"]["channels"], "blocks": meta["net"]["blocks"], "dilations": meta["net"]["dilations"],
            "planes": list(planes), "trained_size": meta["size"], "iteration": meta.get("iteration"),
            "env_steps": meta.get("env_steps"), "source": str(Path(path).name),
            "sha256": hashlib.sha256(Path(path).read_bytes()).hexdigest()[:16], "tensors": [],
        }
        for name, a in tensors(params):
            entry["tensors"].append({"name": name, "shape": list(a.shape), "offset": offset})
            blobs.append(a.ravel())
            offset += a.size
        manifest[role] = entry
    data = np.concatenate(blobs).astype("<f4")
    out.with_suffix(".bin").write_bytes(data.tobytes())
    manifest["floats"] = int(data.size)
    out.with_suffix(".json").write_text(json.dumps(manifest, indent=1) + "\n")
    return manifest


# ------------------------------------------------------------------ fixtures


def _explorer_cases(params, dil, rng) -> list:
    apply = jax.jit(lambda p, o, l: network.apply(p, o, l, dil).logits)
    cases = []
    for size, kind in ((4, "uniform"), (5, "random"), (5, "uniform"), (6, "random")):
        g = geometry(size)
        w = default_wall_budget(size)
        walls, ent, ext = sample_mazes(kind, size, w, 3, seed=int(rng.integers(1 << 30)))
        for m in range(3):
            s = init(jnp.asarray(walls[m]), int(ent[m]), int(ext[m]))
            probes = []
            for t in range(4 * g.n_edges):
                if bool(s.done):
                    break
                obs = lattice.observe(s)[None]
                legal = legal_mask(s)[None]
                logits = np.asarray(apply(params, obs, legal))[0]
                edge = int(np.argmax(logits))
                if t % 3 == 0:
                    known_open = [g.keys[e] for e in np.flatnonzero(np.asarray(s.known_open))]
                    known_wall = [g.keys[e] for e in np.flatnonzero(np.asarray(s.known_wall))]
                    cases.append({
                        "size": size, "walls": w, "entrance": int(ent[m]), "exit": int(ext[m]),
                        "visited": [int(c) for c in np.flatnonzero(np.asarray(s.reached))],
                        "open": known_open, "known_walls": known_wall, "hits": int(s.hits),
                        "logits": {g.keys[e]: round(float(logits[e]), 6) for e in np.flatnonzero(np.asarray(legal[0]))},
                        "best": g.keys[edge],
                    })
                probes.append(edge)
                s, _ = step(s, edge)
    return cases


def _designer_cases(params, dil, rng) -> list:
    apply = jax.jit(lambda p, o, l: designer.apply(p, o, l, dil)[0])
    cases = []
    for size, budget in ((4, 7), (5, 12), (5, 10), (6, 19)):
        n_c = size * size
        for _ in range(2):
            s = designer.init(budget, size)
            for t in range(budget + 2):
                obs, legal = designer.observe(s, size)
                logits = np.asarray(apply(params, obs[None], legal[None]))[0]
                legal = np.asarray(legal)
                cases.append({
                    "size": size, "budget": budget, "t": int(s.t), "entrance": int(s.entrance), "exit": int(s.exit),
                    "walls": [int(e) for e in np.flatnonzero(np.asarray(s.walls))], "last": int(s.last),
                    "legal": [int(a) for a in np.flatnonzero(legal)],
                    "logits": [round(float(logits[a]), 6) for a in np.flatnonzero(legal)],
                })
                p = np.exp(logits[legal] - logits[legal].max())
                a = int(rng.choice(np.flatnonzero(legal), p=p / p.sum()))
                s = designer.step(s, a, size)
            assert bool(s.done) and int(s.walls.sum()) == budget and n_c
    return cases


def fixtures(explorer_path, designer_path, out, seed: int = 0) -> dict:
    rng = np.random.default_rng(seed)
    xp, xm, _ = learned.load(explorer_path)
    dp, dm, _ = learned.load(designer_path)
    data = {
        "explorer": _explorer_cases(xp, tuple(xm["net"]["dilations"]), rng),
        "designer": _designer_cases(dp, tuple(dm["net"]["dilations"]), rng),
    }
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    Path(out).write_text(json.dumps(data, separators=(",", ":")) + "\n")
    return data


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--explorer", default=str(learned.DEFAULT_DIR / "p3-explorer-5x5.npz"))
    ap.add_argument("--designer", default=str(learned.DEFAULT_DIR / "p3-designer-5x5.npz"))
    ap.add_argument("--out", default=str(ROOT / "models" / "p3"))
    ap.add_argument("--fixtures", default=str(ROOT / "tests" / "fixtures" / "p3-parity.json"))
    args = ap.parse_args(argv)
    m = export(args.explorer, args.designer, args.out)
    print(f"{args.out}.bin: {m['floats']:,} floats ({4 * m['floats'] / 1e3:.0f} kB); {args.out}.json")
    d = fixtures(args.explorer, args.designer, args.fixtures)
    print(f"{args.fixtures}: {len(d['explorer'])} explorer and {len(d['designer'])} designer positions")


if __name__ == "__main__":
    main()
