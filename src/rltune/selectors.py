"""Score-retrieval rules. Every candidate is an already logged episode."""

import numpy as np

from .audit import TOLERANCE


def _spanning_rows(matrix):
    if not len(matrix):
        return matrix
    _, values, directions = np.linalg.svd(matrix, full_matrices=False)
    return directions[values > TOLERANCE]


def _target(result, visits):
    incumbent = result.minimax_policy
    rivals = []
    for pair in result.pairs:
        if pair.first == incumbent:
            rivals.append((-pair.lower, pair.second, pair))
        elif pair.second == incumbent:
            rivals.append((pair.upper, pair.first, pair))
    worst = max(item[0] for item in rivals)
    _, rival, pair = min((item for item in rivals if item[0] >= worst - TOLERANCE),
                        key=lambda item: item[1])
    return visits[incumbent] - visits[rival], pair.high_world - pair.low_world


def select(method, archive, revealed, visits, result, random_order=()):
    """Return a retrievable ID or None when finished.

    revealed maps IDs to scores already provided by the caller. Selectors cannot
    open an episode score. The Gaussian rule supports exact-score acquisition.
    """
    known = archive.revealed | revealed
    candidates = [name for name in archive.available if name not in known]
    if result.winner or not candidates or result.minimax_policy is None:
        return None
    if method == "random":
        if set(random_order) != set(archive.available) or len(random_order) != len(archive.available):
            raise ValueError("random selection requires a permutation of all available IDs")
        return next(name for name in random_order if name in candidates)
    rows = np.stack([archive.counts[name] for name in candidates])
    previous = np.array([archive.counts[name] for name in sorted(known)]).reshape(-1, rows.shape[1])
    if method == "coverage":
        spanning = _spanning_rows(previous)
        residual = rows - (rows @ spanning.T) @ spanning
        gains = np.linalg.norm(residual, axis=1)
    elif method == "witness":
        _, disagreement = _target(result, visits)
        gains = abs(rows @ disagreement)
    elif method == "gaussian":
        if any(score.error for score in known.values()):
            raise ValueError("Gaussian acquisition requires exact scores")
        target, _ = _target(result, visits)
        sigma = (archive.upper - archive.lower) / np.sqrt(12)
        spanning = _spanning_rows(previous * sigma)
        scaled = rows * sigma
        residual = scaled - (scaled @ spanning.T) @ spanning
        variances = (residual ** 2).sum(axis=1)
        gains = np.divide((residual @ (sigma * target)) ** 2, variances,
                          out=np.zeros(len(rows)), where=variances > 1e-16)
    else:
        raise ValueError(f"unknown retrieval rule: {method}")
    return candidates[int(np.flatnonzero(gains >= gains.max() - 1e-12)[0])]
