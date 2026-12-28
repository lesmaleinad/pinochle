"""Stream Python reference deals to test_online.mjs. No model files needed."""
from copy import deepcopy
import hashlib
import json
import random
import sys

from house import Match
from echo_player import observation, archive

for seed in range(int(sys.argv[1])):
    rand = random.Random(seed + 8812)
    match = Match(seed, seed % 4)
    while not match.done:
        h = match.hand
        data = dict(dealer=h.dealer, hands=deepcopy(h.hands), steps=[])
        digest = hashlib.sha256()
        before = match.scores.copy()
        while h.phase != "Done":
            actions = []
            data["steps"].append([h.phase, h.seat, h.legal(), actions])
            digest.update(observation(match).tobytes())
            for _ in range(4 if h.phase in ("Send", "Return") else 1):
                choices = h.legal()
                a = rand.choice(choices)
                if h.phase == "Auction" and seed % 2:
                    a = rand.choice(choices[:3])
                actions.append(a)
                match.step(a)
        digest.update(archive(h, before).tobytes())
        data.update(points=h.points, melds=h.melds, shown=h.shown, delta=h.scores,
                    scores=match.scores, winner=match.winner, done=match.done,
                    digest=digest.hexdigest())
        print(json.dumps(data,separators=(',',':')))
