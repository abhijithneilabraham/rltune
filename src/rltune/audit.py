"""Bounds and feasible endpoint witnesses for fixed-policy reward gaps."""

from dataclasses import dataclass, field
from itertools import combinations
import warnings

import numpy as np
from scipy.optimize import OptimizeWarning, linprog

from .model import Archive, InputError, Score, occupancies

TOLERANCE = 1e-8
LP_OPTIONS = {"primal_feasibility_tolerance": 1e-9, "dual_feasibility_tolerance": 1e-9, "threads": 1}


@dataclass
class Gap:
    first: str
    second: str
    lower: float
    upper: float
    low_world: np.ndarray
    high_world: np.ndarray
    status: str


@dataclass
class AuditResult:
    status: str
    winner: str | None = None
    minimax_policy: str | None = None
    regret: dict[str, float] = field(default_factory=dict)
    pairs: list[Gap] = field(default_factory=list)
    message: str | None = None

    def as_dict(self, reward_shape):
        return {
            "status": self.status, "winner": self.winner, "minimax_policy": self.minimax_policy,
            "regret": self.regret, "message": self.message, "tolerance": TOLERANCE,
            "pairs": [{
                "first": gap.first, "second": gap.second, "lower": gap.lower, "upper": gap.upper,
                "status": gap.status,
                "low_world": gap.low_world.reshape(reward_shape).tolist(),
                "high_world": gap.high_world.reshape(reward_shape).tolist(),
            } for gap in self.pairs],
        }


class _Inconclusive(Exception):
    pass


class RewardSet:
    def __init__(self, archive, labels):
        self.lo, self.hi = archive.lower, archive.upper
        if np.any(self.lo > self.hi):
            raise InputError("reward intervals have empty intersection")
        self.eq, self.y, self.ineq, self.b = [], [], [], []
        unique = set()
        for name, score in labels.items():
            if name not in archive.counts or not isinstance(score, Score):
                raise InputError(f"invalid revealed score for {name}")
            unique.add((tuple(archive.counts[name]), score.value, score.error))
        for row, value, error in sorted(unique):
            x = np.asarray(row)
            if error:
                lowest, highest = value - error, value + error
                if lowest > x.sum() or highest < 0:
                    raise InputError("rounded score cannot fit the episode length")
                if highest < x.sum():
                    self.ineq.append(x)
                    self.b.append(highest)
                if lowest > 0:
                    self.ineq.append(-x)
                    self.b.append(-lowest)
            else:
                self.eq.append(x)
                self.y.append(value)
        for key in ("eq", "y", "ineq", "b"):
            setattr(self, key, np.asarray(getattr(self, key)))
        self.bounds = list(zip(self.lo, self.hi, strict=True))

    def contains(self, r):
        return (np.all(np.isfinite(r)) and np.all(r >= self.lo - TOLERANCE)
                and np.all(r <= self.hi + TOLERANCE)
                and (not self.y.size or np.all(abs(self.eq @ r - self.y) <= TOLERANCE))
                and (not self.b.size or np.all(self.ineq @ r <= self.b + TOLERANCE)))

    def minimize(self, c):
        if not (self.y.size or self.b.size):
            witness = np.where(c < 0, self.hi, self.lo)
            return float(c @ witness) - TOLERANCE, witness
        with warnings.catch_warnings():
            # SciPy forwards the HiGHS-specific worker option alongside its public options.
            warnings.filterwarnings("ignore", message="Unrecognized options detected:.*threads",
                                    category=OptimizeWarning)
            lp = linprog(c, A_eq=self.eq if self.y.size else None, b_eq=self.y if self.y.size else None,
                         A_ub=self.ineq if self.b.size else None, b_ub=self.b if self.b.size else None,
                         bounds=self.bounds, method="highs", options=LP_OPTIONS)
        if lp.status == 2:
            raise InputError("episode scores are incompatible with the reward intervals")
        if not lp.success or not self.contains(lp.x):
            raise _Inconclusive(f"LP did not return a verified feasible endpoint: {lp.message}")

        # Any equality multiplier and nonpositive inequality multiplier give a lower bound
        # by minimizing the remaining linear form over the reward box.
        residual = c.copy()
        intercept = 0.0
        scale = 1 + np.linalg.norm(c, 1)
        for matrix, target, weights in (
            (self.eq, self.y, lp.eqlin.marginals),
            (self.ineq, self.b, np.minimum(lp.ineqlin.marginals, 0)),
        ):
            if target.size:
                residual -= weights @ matrix
                intercept += weights @ target
                scale += abs(weights) @ (abs(target) + abs(matrix).sum(axis=1))
        choice = np.where(residual < 0, self.hi, self.lo)
        margin = TOLERANCE + 64 * np.finfo(float).eps * scale
        outer = float(intercept + residual @ choice - margin)
        if not np.isfinite(outer) or outer > c @ lp.x:
            raise _Inconclusive("roundoff prevented verification of the outer bound")
        return outer, lp.x


def audit(archive: Archive, policies: dict[str, np.ndarray],
          scores: dict[str, Score] | None = None) -> AuditResult:
    """Audit policies validated by read_policies, adding supplied revealed scores."""
    return audit_occupancies(archive, occupancies(archive, policies), scores)


def audit_occupancies(archive, visits, scores=None):
    try:
        labels = archive.revealed | (scores or {})
        if any(labels[name] != score for name, score in archive.revealed.items()):
            raise InputError("an external score conflicts with a score in the archive")
        feasible = RewardSet(archive, labels)
        # Check feasibility even when all policy occupancies coincide.
        _, base = feasible.minimize(np.zeros_like(feasible.lo))
        pairs = []
        regret = dict.fromkeys(visits, 0.0)
        for first, second in combinations(sorted(visits), 2):
            difference = visits[first] - visits[second]
            if not np.any(difference):
                pairs.append(Gap(first, second, 0.0, 0.0, base, base, "tie"))
                continue
            lower, low = feasible.minimize(difference)
            negative_upper, high = feasible.minimize(-difference)
            upper = -negative_upper
            low_gap, high_gap = difference @ low, difference @ high
            status = "unresolved"
            if lower > TOLERANCE:
                status = "first"
            elif upper < -TOLERANCE:
                status = "second"
            elif low_gap < -TOLERANCE and high_gap > TOLERANCE:
                status = "reversal"
            elif max(abs(lower), abs(upper)) <= 3 * TOLERANCE:
                status = "numerical_tie"
            pairs.append(Gap(first, second, lower, upper, low, high, status))
            regret[first] = max(regret[first], -lower)
            regret[second] = max(regret[second], upper)
        wins = dict.fromkeys(visits, 0)
        for gap in pairs:
            if gap.status == "first":
                wins[gap.first] += 1
            elif gap.status == "second":
                wins[gap.second] += 1
        winner = next((name for name in wins if wins[name] == len(wins) - 1), None)
        minimum = min(regret.values())
        incumbent = min(name for name, bound in regret.items() if bound <= minimum + TOLERANCE)
        return AuditResult("certified" if winner else "unresolved", winner, incumbent, regret, pairs)
    except InputError as error:
        return AuditResult("invalid_input", message=str(error))
    except _Inconclusive as error:
        return AuditResult("unresolved", message=str(error))
