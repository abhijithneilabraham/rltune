"""Run the registered experiment with an explicit score-retrieval boundary."""

from collections import defaultdict
from hashlib import sha256
from importlib.metadata import version
from itertools import combinations
import json
from pathlib import Path
import platform
import resource
import subprocess
import sys
from time import perf_counter

import numpy as np
from threadpoolctl import threadpool_limits

from .audit import LP_OPTIONS, TOLERANCE, audit_occupancies
from .generators import make_instance, stream
from .model import load_json, occupancies
from .reference import policy_value
from .selectors import select

METHODS = ("random", "coverage", "gaussian", "witness")


def _sha(path):
    return sha256(Path(path).read_bytes()).hexdigest()


def registration(config_path):
    modules = sorted(Path(__file__).parent.glob("*.py"))
    return {"config_sha256": _sha(config_path),
            "source_sha256": {path.name: _sha(path) for path in modules}}


def _evaluate(archive, scores, truth, groups, result, method, budget):
    if result.minimax_policy is None:
        raise RuntimeError(f"{result.status}: {result.message}")
    picked = result.minimax_policy
    best = max(truth.values())
    true_regret = float(best - truth[picked]) / archive.horizon
    false_certificate = bool(result.winner and best - truth[result.winner] > TOLERANCE)
    false_certificate |= any(
        (gap.status == "first" and truth[gap.first] - truth[gap.second] <= 0)
        or (gap.status == "second" and truth[gap.second] - truth[gap.first] <= 0)
        for gap in result.pairs
    )
    # Check outer interval coverage as well as claimed signs.
    for gap in result.pairs:
        actual = float(truth[gap.first] - truth[gap.second])
        if actual < gap.lower - TOLERANCE or actual > gap.upper + TOLERANCE:
            raise RuntimeError("true value gap fell outside the reported bounds")
    raw_margin = sorted(truth.values(), reverse=True)
    query_rows = [archive.counts[name] for name in scores]
    return {
        **groups, "method": method, "budget": budget, "queries": list(scores),
        "picked": picked, "winner": result.winner, "false_certificate": false_certificate,
        "status": result.status, "bound": min(result.regret.values()) / archive.horizon,
        "true_regret": true_regret, "pool_rank": int(np.linalg.matrix_rank(
            np.stack([archive.counts[name] for name in archive.available]))) if archive.available else 0,
        "retrieved_rank": int(np.linalg.matrix_rank(query_rows)) if query_rows else 0,
        "true_margin": float(raw_margin[0] - raw_margin[1]) / archive.horizon,
        "gap_status_counts": {status: sum(gap.status == status for gap in result.pairs)
                              for status in ("first", "second", "tie", "numerical_tie",
                                             "reversal", "unresolved")},
    }


def _hindsight(archive, raw, run_audit, budget):
    # Equal count vectors have equal true labels in this deterministic model.
    # Enumerate every distinct support that can be padded to the exact budget.
    classes = defaultdict(list)
    for name in archive.available:
        classes[tuple(archive.counts[name])].append(name)
    groups = list(classes.values())
    best = None
    for size in range(1, min(budget, len(groups)) + 1):
        for chosen in combinations(groups, size):
            if sum(map(len, chosen)) < budget:
                continue
            ids = [group[0] for group in chosen]
            remaining = sorted(name for group in chosen for name in group[1:])
            ids.extend(remaining[:budget - size])
            scores = {name: raw[name] for name in ids}
            result = run_audit(scores)
            bound = min(result.regret.values())
            if best is None or bound < best[0]:
                best = bound, scores, result
    if best is None:
        raise RuntimeError("hindsight subset unavailable")
    return best[1:]


def instance_rows(config, family, seed, bins, coverage):
    instance = make_instance(config, family, seed, bins, coverage)
    archive, policies = instance.archive, instance.policies
    visits = occupancies(archive, policies)
    truth = {name: policy_value(archive, table, instance.rewards)
             for name, table in policies.items()}
    group = {"family": family, "seed": seed, "bins": bins, "coverage": coverage}
    order = list(stream(family, seed, f"retrieval:{coverage}").permutation(archive.available))
    cache = {}

    def run_audit(scores):
        # Cache equivalent exact-score constraints across retrieval rules.
        constraints = {
            tuple(archive.counts[name]): score.value for name, score in scores.items()
        }
        key = tuple(sorted(constraints.items()))
        if key not in cache:
            cache[key] = audit_occupancies(archive, visits, scores)
        result = cache[key]
        if result.minimax_policy is None:
            raise RuntimeError(f"{result.status}: {result.message}")
        return result

    def row(scores, result, method, budget):
        return _evaluate(archive, scores, truth, group, result, method, budget)

    initial = run_audit({})
    for method in METHODS:
        scores = {}
        result = initial
        for budget in range(max(config["budgets"]) + 1):
            record = row(scores, result, method, budget)
            record["curve_budget"] = budget in config["budgets"]
            yield record
            if budget < max(config["budgets"]):
                choice = select(method, archive, scores, visits, result, order)
                if choice is not None:
                    scores[choice] = instance.raw_scores[choice]
                    result = run_audit(scores)

    yield row({}, initial, "interval", 0)
    mid = (archive.lower + archive.upper) / 2
    mid_policy = max(visits, key=lambda name: float(visits[name] @ mid))
    for method, policy in (("midpoints", mid_policy), ("oracle", max(truth, key=truth.get))):
        record = row({}, initial, method, 0)
        record.update(picked=policy, winner=None, status="reference",
                      false_certificate=False, bound=(initial.regret[policy] / archive.horizon
                                                     if method == "midpoints" else None),
                      true_regret=float(max(truth.values()) - truth[policy]) / archive.horizon)
        yield record
    all_scores = {name: instance.raw_scores[name] for name in archive.available}
    yield row(all_scores, run_audit(all_scores), "all_scores", len(all_scores))
    if family == "fork" and len(all_scores) >= config["primary_budget"]:
        scores, result = _hindsight(archive, instance.raw_scores, run_audit,
                                    config["primary_budget"])
        yield row(scores, result, "hindsight", config["primary_budget"])


def run(config_path, split, output, freeze=None):
    config = load_json(config_path)
    frozen = registration(config_path)
    if split == "held-out" and (not freeze or load_json(freeze) != frozen):
        raise ValueError("held-out requires a freeze matching the configuration and source hashes")
    seeds = config["held_out_seeds" if split == "held-out" else "development_seeds"]
    base = Path(output)
    base.mkdir(parents=True, exist_ok=True)
    rows_path = base / "rows.jsonl"
    manifest_path = base / "manifest.json"
    # Avoid confusing an interrupted rerun with previously completed output.
    if rows_path.exists() or manifest_path.exists():
        raise ValueError("choose a fresh output directory")
    manifest = {
        **frozen, "split": split, "protocol": config,
        "command": list(sys.argv), "python": sys.version, "platform": platform.platform(),
        "versions": {name: version(name) for name in ("rltune", "numpy", "scipy", "threadpoolctl")},
        "solver": {"method": "highs", "options": LP_OPTIONS, "audit_tolerance": TOLERANCE},
        "source_base": subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True,
                                      check=False).stdout.strip() if Path(".git").exists() else None,
    }
    start = perf_counter()
    failures, false_certificates, instances, rows = 0, 0, 0, 0
    with threadpool_limits(limits=1), rows_path.open("x") as handle:
        for family in config["families"]:
            for seed in seeds:
                for bins in config["bins"]:
                    for coverage in config["coverage"]:
                        instances += 1
                        try:
                            for record in instance_rows(config, family, seed, bins, coverage):
                                false_certificates += record["false_certificate"]
                                handle.write(json.dumps(record, allow_nan=False) + "\n")
                                rows += 1
                        except (ValueError, RuntimeError, np.linalg.LinAlgError) as error:
                            failures += 1
                            handle.write(json.dumps({"family": family, "seed": seed, "bins": bins,
                                                     "coverage": coverage, "status": "failed",
                                                     "error": str(error)}) + "\n")
                        handle.flush()
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    manifest.update(instances=instances, rows=rows, failures=failures,
                    false_certificates=false_certificates, seconds=perf_counter()-start,
                    peak_rss_bytes=rss if sys.platform == "darwin" else rss * 1024,
                    rows_bytes=rows_path.stat().st_size, rows_sha256=_sha(rows_path))
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest
