"""Deterministic fixture generation and seeded benchmark worlds."""

import hashlib
from math import fsum
from dataclasses import dataclass

import numpy as np

from .model import Archive, Score, read_archive, read_policies


def stream(family, seed, name):
    digest = hashlib.sha256(f"{family}:{seed}:{name}".encode()).digest()
    return np.random.default_rng(int.from_bytes(digest[:16], "big"))


@dataclass
class Instance:
    archive: Archive
    policies: dict[str, np.ndarray]
    raw_scores: dict[str, Score]
    rewards: np.ndarray


def _initial(states, start=0):
    initial = np.zeros(states)
    initial[start] = 1
    return initial


def _fork(branch_probabilities):
    transition = np.zeros((3, 2, 4))
    transition[0, 0, 1] = transition[0, 1, 2] = 1
    transition[1:, :, 3] = 1
    policies = {f"route-{i}": [[p, 1-p], [1, 0], [1, 0]]
                for i, p in enumerate(branch_probabilities)}
    return transition, _initial(3), policies


def _grid(slip, probabilities):
    # A 2 x 3 grid. East from the last column exits. Switch toggles rows.
    transition = np.zeros((6, 2, 7))
    for state in range(6):
        row, column = divmod(state, 3)
        east = state + 1 if column < 2 else 6
        switch = (1 - row) * 3 + column
        transition[state, 0, east] = transition[state, 1, switch] = 1 - slip
        transition[state, 1, east] = transition[state, 0, switch] = slip
    policies = {
        f"route-{i}": [[p, 1-p]] * 3 + [[1-p, p]] * 3
        for i, p in enumerate(probabilities)
    }
    return transition, _initial(6), policies


def _inventory(capacity, demand_law, thresholds, costs):
    transition = np.zeros((capacity + 1, 2, capacity + 2))
    holding, order = costs
    reward = np.zeros((capacity + 1, 2))
    for stock in range(capacity + 1):
        for action in range(2):
            available = capacity if action else stock
            reward[stock, action] = 1 - (holding * stock + order * action) / (capacity + 1)
            for demand, probability in enumerate(demand_law):
                transition[stock, action, max(0, available - demand)] += probability
    policies = {
        f"reorder-{threshold + 1}": [[0.05, 0.95] if s <= threshold else [0.95, 0.05]
                                     for s in range(capacity + 1)]
        for threshold in thresholds
    }
    return transition, _initial(capacity + 1, 1), policies, reward


def make_instance(config, family, seed, bins, coverage):
    spec = config[family]
    dynamics = stream(family, seed, "dynamics")
    reward_rng = stream(family, seed, "rewards")
    if family == "fork":
        transition, initial, policies = _fork(spec["branch_probabilities"])
        rewards = reward_rng.uniform(0.15, 0.85, transition.shape[:2])
    elif family == "grid":
        transition, initial, policies = _grid(float(dynamics.choice(spec["slip"])),
                                               spec["east_probabilities_top"])
        rewards = reward_rng.uniform(0.15, 0.85, transition.shape[:2])
    elif family == "inventory":
        law = spec["demand_laws"][int(dynamics.integers(len(spec["demand_laws"])))]
        transition, initial, policies, rewards = _inventory(
            spec["capacity"], law, spec["thresholds"], reward_rng.uniform(0.1, 0.9, 2))
    else:
        raise ValueError(f"unknown family: {family}")
    states, actions = transition.shape[:2]
    behavior = np.full((states, actions), 1 / actions)
    if coverage == "narrow":
        behavior = 0.9 * np.asarray(next(iter(policies.values()))) + 0.1 * behavior
    horizon = spec["horizon"]
    traces = stream(family, seed, f"traces:{coverage}")
    scores, episodes = {}, []
    for i in range(config["episodes"]):
        name = f"episode-{i:03}"
        state = traces.choice(states, p=initial)
        steps, values = [], []
        for _ in range(horizon):
            action = traces.choice(actions, p=behavior[state])
            value = rewards[state, action]
            index = min(bins - 1, int(value * bins))
            steps.append([int(state), int(action), index / bins, (index + 1) / bins])
            values.append(float(value))
            state = traces.choice(states + 1, p=transition[state, action])
            if state == states:
                break
        episodes.append({"id": name, "steps": steps, "available": i < config["retrievable_prefix"]})
        scores[name] = Score(fsum(values))
    archive = read_archive({"version": 1, "initial": initial, "transitions": transition,
                            "horizon": horizon, "episodes": episodes})
    return Instance(archive, read_policies({"version": 1, "policies": policies}, archive),
                    scores, rewards)


def fork_fixture():
    transition, initial, policies = _fork([1, 0])
    return ({
        "version": 1, "horizon": 2, "initial": initial.tolist(),
        "transitions": transition.tolist(),
        "episodes": [
            {"id": "left", "available": True, "steps": [[0, 0, .25, .50], [1, 0, .25, .50]]},
            {"id": "right", "available": True, "steps": [[0, 1, .30, .55], [2, 0, .30, .55]]},
        ],
    }, {"version": 1, "policies": {"left": policies["route-0"], "right": policies["route-1"]}})


def diagnostic_fixtures():
    data, table = fork_fixture()
    archive = read_archive(data)
    policies = read_policies(table, archive)
    return archive, policies
