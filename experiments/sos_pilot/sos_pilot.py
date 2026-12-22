"""First-move learning experiment. Run with Python 3 and NumPy next to sos_probe.py."""
from itertools import combinations_with_replacement, product
from math import gcd

import numpy as np

from sos_probe import QUARTIC, expand, factors, verify


def grid_matrix(radius):
    points = [p for p in product(range(-radius, radius + 1), repeat=3)
              if p > (0, 0, 0) and gcd(*p) == 1]
    return np.array([[x**i * y**j * z**k for x, y, z in points]
                     for i, j, k in QUARTIC], dtype=np.int32)


def admissible(targets, squares, radius):
    grid = grid_matrix(radius)
    square_values = squares @ grid
    keep = np.ones((len(targets), len(squares)), dtype=bool)
    for value, terms in zip((targets @ grid).T, square_values.T):
        # Each point provides a necessary condition on the two missing squares.
        possible = np.zeros(3 * int(terms.max()) + 1, dtype=bool)
        distinct = np.unique(terms)
        possible[np.add.outer(distinct, distinct)] = True
        residual = value[:, None] - terms
        keep &= (residual >= 0) & possible[residual.clip(min=0)]
    return keep


def generate(indices, squares):
    triples = np.array(list(combinations_with_replacement(indices, 3)))
    return np.unique(squares[triples].sum(1, dtype=np.int32), axis=0)


def features(residuals):
    # Sign-insensitive magnitudes and point evaluations, with no solution-table features.
    raw = np.column_stack((np.abs(residuals) / 4, residuals @ grid_matrix(1) / 12))
    return np.column_stack((raw, raw**2)).astype(np.float32)


def training_pairs(targets, squares, valid_pairs, withheld):
    wins, losses, groups = [], [], []
    for batch in np.array_split(targets, 24):
        rows, moves = np.where(admissible(batch, squares, 1))
        delta = batch[rows] - squares[moves]
        keys = [row.tobytes() for row in delta]
        permitted = np.array([x.tobytes() not in withheld for x in features(delta)])
        positive = np.array([key in valid_pairs for key in keys]) & permitted
        negative = np.array([key not in valid_pairs for key in keys]) & permitted
        start = np.flatnonzero(np.r_[True, rows[1:] != rows[:-1]])
        for a, b in zip(start, np.r_[start[1:], len(rows)]):
            good, bad = delta[a:b][positive[a:b]], delta[a:b][negative[a:b]]
            if len(good) and len(bad):
                # Use the lowest-error invalid proposal as a hard negative.
                wins.append(good[np.abs(good).sum(1).argmax()])
                losses.append(bad[np.abs(bad).sum(1).argmin()])
                groups.append(bad)
    offsets = np.cumsum([0] + [len(group) for group in groups])
    return (features(np.array(wins)), features(np.array(losses)),
            features(np.vstack(groups)), offsets)


def train(wins, losses, seed, mining=None):
    rng = np.random.default_rng(seed)
    weights = rng.normal(0, 0.16, (wins.shape[1], 48)).astype(np.float32)
    bias = np.zeros(48, dtype=np.float32)
    output = rng.normal(0, 0.1, 48).astype(np.float32)
    params = (weights, bias, output)
    first = [np.zeros_like(p) for p in params]
    second = [np.zeros_like(p) for p in params]
    step = 0
    for epoch in range(12):
        if epoch in (4, 8) and mining is not None:
            negatives, offsets = mining
            energy = np.tanh(negatives @ weights + bias) @ output
            lowest = np.minimum.reduceat(energy, offsets[:-1])
            matches = energy == np.repeat(lowest, np.diff(offsets))
            indices = np.minimum.reduceat(np.where(matches, np.arange(len(energy)), len(energy)),
                                          offsets[:-1])
            losses = negatives[indices]
        order = rng.permutation(len(wins))
        for start in range(0, len(order), 256):
            idx = order[start:start + 256]
            inputs = np.vstack((wins[idx], losses[idx]))
            hidden = np.tanh(inputs @ weights + bias)
            good, bad = np.split(hidden @ output, 2)
            slope = 1 / (1 + np.exp(np.clip(bad - good, -60, 60))) / len(idx)
            d_energy = np.r_[slope, -slope]
            d_hidden = d_energy[:, None] * output * (1 - hidden**2)
            grads = (inputs.T @ d_hidden, d_hidden.sum(0), hidden.T @ d_energy)
            step += 1
            for p, m, v, grad in zip(params, first, second, grads):
                m[:] = 0.9 * m + 0.1 * grad
                v[:] = 0.999 * v + 0.001 * grad**2
                p -= 0.005 * (m / (1 - 0.9**step)) / (np.sqrt(v / (1 - 0.999**step)) + 1e-8)
    return params


def main():
    forms = list(factors())[1:]
    squares = np.array([expand(row) for row in forms], dtype=np.int32)
    holdout = [i for i, q in enumerate(forms)
               if sum(map(abs, q)) == 3 and sum(abs(q[j]) for j in (0, 3, 5)) == 1]
    train_ids = sorted(set(range(len(forms))) - set(holdout))
    pair_table = {(squares[i] + squares[j]).tobytes(): (i, j)
                  for i, j in combinations_with_replacement(range(len(forms)), 2)}
    short = set(pair_table) | {row.tobytes() for row in squares}
    held = generate(holdout, squares)
    test = np.array([row for row in held if row.tobytes() not in short])
    test_keys = {row.tobytes() for row in test}
    delta = test[:, None, :] - squares
    masks = {r: admissible(test, squares, r) for r in (1, 2)}
    rows, moves = np.where(masks[1])
    x = features(delta[rows, moves])
    withheld = {row.tobytes() for row in x}
    train_pool = generate(train_ids, squares)
    excluded = short | test_keys
    pool = np.array([row for row in train_pool if row.tobytes() not in excluded])
    training = np.random.default_rng(2026).choice(pool, 16000, replace=False, axis=0)
    print("Train/test factors, training targets, test targets, withheld scoring features:",
          len(train_ids), len(holdout), len(training), len(test), len(withheld))
    wins, losses, negatives, offsets = training_pairs(training, squares, pair_table, withheld)
    print("Training comparisons:", len(wins))
    assert not any(row.tobytes() in withheld for row in np.vstack((wins, losses, negatives)))
    assert not any(row.tobytes() in test_keys for row in training)
    l1 = np.abs(delta).sum(axis=2)
    l2 = (delta**2).sum(axis=2)
    cache = {}
    single = {row.tobytes(): i for i, row in enumerate(squares)}
    grid = grid_matrix(1)
    values = squares @ grid
    valid_at_point = [np.unique(column) for column in values.T]

    def second_step(residual):
        remaining = residual - squares
        keep = np.ones(len(forms), dtype=bool)
        for column, permitted in zip((remaining @ grid).T, valid_at_point):
            keep &= np.isin(column, permitted)
            if not keep.any():
                return None
        idx = np.flatnonzero(keep)
        second = idx[np.abs(remaining[idx]).sum(axis=1).argmin()]
        last = single.get(remaining[second].tobytes())
        return None if last is None else (second, last)

    def evaluate(name, score, mask):
        choices = np.where(mask, score, np.inf).argmin(axis=1)
        assert mask[np.arange(len(test)), choices].all()
        solved = np.zeros(len(test), dtype=bool)
        completed = np.zeros_like(solved)
        for i, move in enumerate(choices):
            key = (i, int(move))
            if key not in cache:
                residual = delta[i, move]
                proposal = second_step(residual)
                oracle = pair_table.get(residual.tobytes())
                for pair in (proposal, oracle):
                    if pair is not None:
                        witness = [forms[j] for j in (move, *pair)]
                        assert verify(test[i].tolist(), witness)
                assert proposal is None or oracle is not None
                cache[key] = (oracle is not None, proposal is not None)
            solved[i], completed[i] = cache[key]
        print(name, "viable", int(solved.sum()), round(100 * solved.mean(), 3),
              "constructed", int(completed.sum()), round(100 * completed.mean(), 3))
        return solved

    viable = np.fromiter((row.tobytes() in pair_table for row in delta.reshape(-1, 15)),
                         dtype=bool).reshape(l1.shape)
    assert viable.any(axis=1).all()
    assert not (viable & ~masks[2]).any()
    exact = evaluate("Oracle first, greedy completion", ~viable, np.ones_like(l1, dtype=bool))
    print("Direct lookup with its returned pair, independently verified:", int(exact.sum()))
    evaluate("Unmasked L1", l1, np.ones_like(l1, dtype=bool))
    for radius, mask in masks.items():
        print("Radius, points, surviving moves per target:", radius, grid_matrix(radius).shape[1],
              round(mask.sum(1).mean(), 3))
        baseline = evaluate("Masked L1", l1, mask)
        evaluate("Masked L2", l2, mask)
        if radius == 1:
            reference = baseline
    assert not (masks[2] & ~masks[1]).any()
    for mode, seed in product(("Fixed", "Mined"), (11, 23, 47)):
        mining = (negatives, offsets) if mode == "Mined" else None
        weights, bias, output = train(wins, losses, seed, mining)
        scores = np.full(l1.shape, np.inf)
        scores[rows, moves] = np.tanh(x @ weights + bias) @ output
        learned = evaluate(mode + " energy, radius 1, seed " + str(seed), scores, masks[1])
        print("Rescued/lost vs masked L1:", int((learned & ~reference).sum()),
              int((reference & ~learned).sum()))
        evaluate(mode + " energy, radius 2, seed " + str(seed), scores, masks[2])


if __name__ == "__main__":
    main()
