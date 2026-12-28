"""Score fourth-seat raises in frozen Echo self-play, separately from the trainer."""
import argparse
import json
from pathlib import Path
import subprocess
import sys
import time

import numpy as np

from house import RULES
from storage import write

FOLDER = Path("runs/Echo")
REPORT = FOLDER / "fourth-bids.json"
GAMES = 2048


def counts(bids):
    """Pass is 28. Each successive bid code raises the price by 25."""
    high = bids[:, :3].max(axis=1)
    last = bids[:, 3]
    won = last > 28
    if np.any(high < 29) or np.any(last[won] <= high[won]):
        raise ValueError("Invalid auction")
    return dict(hands=len(last), won=int(won.sum()), jumps=int((last > high + 1).sum()))


def measure(panels, report):
    from gpu import Network, cp
    from gpu_train import stream
    from match_gpu import Matches

    class Auctions(Matches):
        def play(self, *args, match, **kwargs):
            info = super().play(*args, match=match, **kwargs)
            self.parts.append(self.moves[:len(match[0]), :4].copy())
            return info

    arena = Auctions(2 * GAMES, 64)
    arena.unguided = arena.unguided_opponent = True
    net = Network(1024, 0, 1024)
    seed = stream("Echo/fourth-bid/v5/1")
    for panel in panels:
        k = panel["checkpoint"]
        path = FOLDER / f"model-{k:04}.npz"
        if not path.exists():
            continue
        with np.load(path) as saved:
            if int(saved["updates"]) != panel["step"]:
                raise ValueError("Unexpected Echo checkpoint")
        net.load(path)
        weights = net.frozen()
        row = dict(matches=panel["matches"], step=panel["step"], games=GAMES, rules=RULES)
        for label, mode in [("play", 3), ("sampled", 7)]:
            arena.parts = []
            games = arena.play_games(weights, seed, mode=mode, prior=0., other=weights,
                                     other_prior=0., capture=True)[0].get()
            bids = cp.concatenate(arena.parts).get()
            # Both partnerships are identical. The paired scheduler duplicates each deal
            # and mode 7 shares draws across orientations. Count each game once.
            if (len(bids) != games[:, 2].sum() or not np.array_equal(bids[::2], bids[1::2])
                    or not np.array_equal(games[::2, :3], games[1::2, :3])):
                raise ValueError("Self-play orientations diverged")
            row[label] = counts(bids[::2])
        report[str(k)] = row
        write(REPORT, report)
        print(k, row, flush=True)


def pending():
    panels = [json.loads(line) for line in (FOLDER / "evals.jsonl").read_bytes().splitlines(True)
              if line.endswith(b"\n")]
    report = json.loads(REPORT.read_bytes()) if REPORT.exists() else {}
    saved = {p.name for p in FOLDER.glob("model-*.npz")}
    todo = [p for p in reversed(panels) if f"model-{p['checkpoint']:04}.npz" in saved and p["matches"]
            and str(p["checkpoint"]) not in report]
    return todo, report


def run(watch):
    cfg = json.loads((FOLDER / "config.json").read_bytes())
    if (cfg["rules"] != RULES or cfg["parameters"] != 19549328 or not cfg["spec"]["unguided"]
            or cfg["plan"]["match_cap"] != 64 or cfg["seed"] != 963731):
        raise ValueError("Expected the Echo v5 continuation")
    if not watch:
        measure(*pending())
        return
    while True:
        state = json.loads((FOLDER / "status.json").read_bytes())
        if pending()[0]:
            # Release the entire GPU context between evaluations.
            subprocess.run([sys.executable, "-B", "-m", "tools.fourth_bids"], check=True)
        if state["state"] in ("Complete", "Stopped", "Failed") or time.time() - state["now"] > 1800:
            break
        time.sleep(15)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--watch", action="store_true")
    run(parser.parse_args().watch)
