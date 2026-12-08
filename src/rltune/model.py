"""Versioned public inputs. Unopened scores never enter an Archive."""

from dataclasses import dataclass
import json
from pathlib import Path

import numpy as np


class InputError(ValueError):
    """The input violates the archive contract."""


def _number(value):
    if type(value) not in (int, float) or not np.isfinite(value):
        raise InputError("expected a finite number")
    return float(value)


def _array(values, shape):
    try:
        table = np.asarray(values, dtype=object)
        if table.shape == shape:
            return np.array([_number(v) for v in table.flat]).reshape(shape)
    except (ValueError, TypeError, OverflowError) as error:
        raise InputError("invalid numeric array") from error
    raise InputError(f"expected array of shape {shape}")


def _probabilities(values, shape):
    table = _array(values, shape)
    if np.any((table < 0) | (table > 1)) or np.any(abs(table.sum(axis=-1) - 1) > 1e-12):
        raise InputError("probabilities must be in [0,1] and sum to one")
    return table


def _index(value, size):
    if type(value) is not int or not 0 <= value < size:
        raise InputError(f"expected integer index in [0,{size})")
    return value


def _id(value):
    if not isinstance(value, str) or not value.strip():
        raise InputError("IDs must be nonempty strings")
    return value


@dataclass(frozen=True)
class Score:
    value: float
    error: float = 0.0

    def __post_init__(self):
        _number(self.value)
        if _number(self.error) < 0:
            raise InputError("score error must be nonnegative")


@dataclass(frozen=True)
class Archive:
    transitions: np.ndarray
    initial: np.ndarray
    horizon: int
    lower: np.ndarray
    upper: np.ndarray
    counts: dict[str, np.ndarray]
    available: tuple[str, ...]
    revealed: dict[str, Score]

    @property
    def reward_shape(self):
        return self.transitions.shape[:2]


def read_archive(data: dict) -> Archive:
    """Validate and compile a version-1 JSON archive object."""
    try:
        if type(data["version"]) is not int or data["version"] != 1:
            raise InputError("archive version must be 1")
        states = len(data["initial"])
        actions = len(data["transitions"][0])
        horizon = data["horizon"]
        if not (1 <= states <= 32 and 1 <= actions <= 4):
            raise InputError("use 1–32 states and 1–4 actions")
        if type(horizon) is not int or not 1 <= horizon <= 32:
            raise InputError("horizon must be an integer in [1,32]")
        initial = _probabilities(data["initial"], (states,))
        transitions = _probabilities(data["transitions"], (states, actions, states + 1))
        lower, upper = np.zeros(states * actions), np.ones(states * actions)
        counts, available, revealed = {}, [], {}
        for episode in data["episodes"]:
            name = _id(episode["id"])
            count = np.zeros_like(lower)
            steps = episode["steps"]
            if name in counts or not 1 <= len(steps) <= horizon:
                raise InputError(f"duplicate episode ID or invalid length for {name}")
            previous = None
            for state, action, lo, hi in steps:
                s, a = _index(state, states), _index(action, actions)
                lo, hi = _number(lo), _number(hi)
                if not 0 <= lo <= hi <= 1:
                    raise InputError(f"invalid reward interval in {name}")
                probability = initial[s] if previous is None else transitions[*previous, s]
                if probability <= 0:
                    raise InputError(f"impossible step in {name}")
                position = s * actions + a
                lower[position] = max(lower[position], lo)
                upper[position] = min(upper[position], hi)
                count[position] += 1
                previous = (s, a)
            if len(steps) < horizon and transitions[*previous, states] <= 0:
                raise InputError(f"early ending without a possible terminal transition in {name}")
            counts[name] = count
            if type(episode["available"]) is not bool:
                raise InputError("available must be a boolean")
            if episode["available"]:
                available.append(name)
            if "score" in episode:
                score = episode["score"]
                revealed[name] = Score(score["value"], score.get("error", 0))
        return Archive(transitions, initial, horizon, lower, upper, counts,
                       tuple(sorted(available)), revealed)
    except InputError:
        raise
    except (IndexError, KeyError, ValueError, TypeError, AttributeError, OverflowError) as error:
        raise InputError(f"invalid archive structure: {error}") from error


def read_policies(data: dict, archive: Archive) -> dict[str, np.ndarray]:
    """Validate named, stationary or time-dependent Markov policy tables."""
    try:
        if type(data["version"]) is not int or data["version"] != 1:
            raise InputError("policy version must be 1")
        tables = data["policies"]
        if not isinstance(tables, dict) or not 2 <= len(tables):
            raise InputError("supply at least two named policies")
        return {
            _id(name): _probabilities(table, archive.reward_shape if np.ndim(table) == 2
                                      else (archive.horizon, *archive.reward_shape))
            for name, table in sorted(tables.items())
        }
    except InputError:
        raise
    except (IndexError, KeyError, TypeError, ValueError, OverflowError) as error:
        raise InputError(f"invalid policies structure: {error}") from error


def load_json(path):
    def unique_object(pairs):
        result = dict(pairs)
        if len(result) != len(pairs):
            raise InputError("JSON objects cannot contain duplicate keys")
        return result

    return json.loads(Path(path).read_text(), object_pairs_hook=unique_object)


def occupancies(archive: Archive, policies: dict[str, np.ndarray]):
    """Count the reward for every action taken, including the last action."""
    result = {}
    for name, policy in sorted(policies.items()):
        live = archive.initial
        counts = np.zeros(archive.reward_shape)
        for t in range(archive.horizon):
            visits = live[:, None] * (policy if policy.ndim == 2 else policy[t])
            counts += visits
            live = np.einsum("sa,san->n", visits, archive.transitions[:, :, :-1])
        result[name] = counts.ravel()
    return result
