"""Independent reference calculations for tiny audits and benchmark scoring."""

from fractions import Fraction
from itertools import combinations


def _fraction(number):
    return Fraction(str(float(number)))


def policy_value(archive, policy, rewards):
    """Exact rational Bellman backup over the decimal input probabilities."""
    states, actions = archive.reward_shape
    transitions = [[[(n, _fraction(p)) for n, p in enumerate(row[:-1]) if p]
                    for row in state] for state in archive.transitions]
    reward = [[_fraction(x) for x in state] for state in rewards]
    if policy.ndim == 2:
        policy = [policy] * archive.horizon
    values = [Fraction(0)] * states
    for table in reversed(policy):
        values = [
            sum(_fraction(p) * (reward[s][a] + sum(weight * values[n]
                                                  for n, weight in transitions[s][a]))
                for a, p in enumerate(table[s]) if p)
            for s in range(states)
        ]
    return sum(_fraction(p) * v for p, v in zip(archive.initial, values, strict=True) if p)


def _solve_square(matrix, targets):
    """Rational Gauss–Jordan elimination. Return None on a singular system."""
    rows = [[_fraction(x) for x in row] + [_fraction(y)]
            for row, y in zip(matrix, targets, strict=True)]
    size = len(rows)
    for column in range(size):
        pivot = next((i for i in range(column, size) if rows[i][column]), None)
        if pivot is None:
            return None
        rows[column], rows[pivot] = rows[pivot], rows[column]
        factor = rows[column][column]
        rows[column] = [v / factor for v in rows[column]]
        for i in range(size):
            if i != column and rows[i][column]:
                factor = rows[i][column]
                rows[i] = [v - factor * p for v, p in zip(rows[i], rows[column], strict=True)]
    return tuple(row[-1] for row in rows)


def vertex_gap(lower, upper, matrix, targets, objective):
    """Enumerate vertices of a tiny bounded equality-constrained reward set."""
    size = len(lower)
    if size > 8:
        raise ValueError("vertex enumeration is limited to eight coordinates")
    identity = [[int(i == j) for j in range(size)] for i in range(size)]
    edges = [(row, y) for row, y in zip(matrix, targets, strict=True)]
    edges += [(row, y) for row, ends in zip(identity, zip(lower, upper), strict=True) for y in ends]
    values = []
    for active in combinations(edges, size):
        rows, ys = zip(*active, strict=True)
        vertex = _solve_square(rows, ys)
        if vertex is None:
            continue
        if not all(_fraction(lo) <= x <= _fraction(hi)
                   for lo, x, hi in zip(lower, vertex, upper, strict=True)):
            continue
        if any(sum(_fraction(c) * x for c, x in zip(row, vertex, strict=True)) != _fraction(y)
               for row, y in zip(matrix, targets, strict=True)):
            continue
        values.append(sum(_fraction(c) * x for c, x in zip(objective, vertex, strict=True)))
    return (min(values), max(values)) if values else None
