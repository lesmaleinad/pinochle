"""Generate short-lived evaluation students from separate training deals."""
import json
import random
from time import perf_counter

from gpu import Network, cp, sync
from storage import write


def legal_columns(records):
    # Absolute bids in Record.legal, relative raise sizes in the policy head.
    bits = records[:, :8].copy().view(cp.uint64)
    shift = records[:, 28:32].copy().view('i')
    column = cp.arange(60, dtype='i')[None, :]
    action = column + (column > 28) * shift
    return ((bits >> cp.minimum(action, 60).astype(cp.uint64)) & 1).astype(bool)


def policy(y, legal):
    # The same bounded logits as unguided match play.
    t = cp.tanh(y[:, :60] * .2)
    p = cp.where(legal, cp.exp(5 * t), 0.)
    return p / p.sum(1, keepdims=True), t


def targets(arena, teacher):
    result = cp.empty((arena.used, 61), 'f')
    legal = cp.empty((arena.used, 60), '?')
    for i in range(0, arena.used, 4096):
        idx = cp.arange(i, min(i + 4096, arena.used), dtype='i')
        prior = arena.prior_hands(idx).astype('e')
        context = prior @ teacher[8][:prior.shape[1]]
        y = Network.forward(arena.states[idx], teacher, cache=[], context=context)
        legal[idx] = legal_columns(arena.actions[idx])
        result[idx, :60] = policy(y, legal[idx])[0]
        result[idx, 60] = y[:, 60]
    return result, legal


def distill(arena, teacher, students, rng):
    # Share each shuffled minibatch and the actor's history across students.
    arena.play_games(teacher, rng.getrandbits(63), prior=0.)
    labels, masks = targets(arena, teacher)
    mini = 4096
    for epoch in range(4):
        order = cp.random.RandomState(rng.getrandbits(32)).permutation(arena.used).astype('i')
        for j, history in enumerate(arena.history_batches(order, mini)):
            idx = order[j * mini:(j + 1) * mini]
            x = arena.states[idx].astype('f')
            legal = masks[idx]
            target = labels[idx]
            # Stop halfway through decay while students still bid actively.
            progress = (epoch + j * mini / arena.used) / 8
            for model in students:
                cache = []
                context = model.history_context(history)
                y = model.forward(x, model.weights, cache, context)
                p, t = policy(y, legal)
                g = cp.zeros_like(y)
                g[:, :60] = (p - target[:, :60]) * (1 - t * t) / len(idx)
                g[:, 60] = .25 * (y[:, 60] - target[:, 60]) / len(idx)
                model.step(cache, g, .001 * (1 - .94 * progress), history)


def generate(arena, teacher, count, seed, folder, checkpoint):
    """Publish a fresh cohort without replacing the last one until fully saved."""
    sync()
    start = perf_counter()
    rng = random.Random(seed)
    students = [Network(384, rng.getrandbits(63), 32) for _ in range(count)]
    distill(arena, teacher, students, rng)
    sync()
    learned = perf_counter()
    for model in students:
        for _ in range(2):
            arena.train_games(model, rng.getrandbits(63), 4e-5, 0., 8192, 0., .012, 0, 1.)
        if not all(bool(cp.isfinite(w).all()) for w in model.weights):
            raise FloatingPointError('Nonfinite student weights')
    publish(folder, students, dict(checkpoint=checkpoint, seed=seed,
          width=384, memory=32, rules=arena.rules, teacher_games=arena.n,
          samples=arena.samples, self_play_games=2 * arena.n))
    return dict(count=count, seconds=round(perf_counter()-start, 3),
                distillation_seconds=round(learned-start, 3))


def publish(folder, students, metadata):
    # A stop panel can skip generation. Always alternate from the published slot.
    manifest = folder / 'latest.json'
    slot = 1 - json.loads(manifest.read_text())['slot'] if manifest.exists() else 0
    (folder / str(slot)).mkdir(parents=True, exist_ok=True)
    files = [f'{slot}/{i}.npz' for i in range(len(students))]
    for path, model in zip(files, students):
        model.save(folder / path, evaluation=True)
    write(manifest, dict(metadata, slot=slot, files=files))
