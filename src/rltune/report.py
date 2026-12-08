"""Analyze saved paired runs and render figures offline."""

from collections import defaultdict
from itertools import product
import json
from pathlib import Path

import numpy as np

from .benchmark import METHODS, _sha
from .model import load_json

COLORS = {"random": "#6b7280", "coverage": "#24768e",
          "gaussian": "#c36a27", "witness": "#5338a5"}


def _key(row):
    return tuple(row[field] for field in ("family", "seed", "bins", "coverage", "method", "budget"))


def _mean(rows, field):
    vals = [row[field] for row in rows if row[field] is not None]
    return float(np.mean(vals)) if vals else None


def _stats(rows):
    return {
        "n": len(rows), "bound": _mean(rows, "bound"), "true_regret": _mean(rows, "true_regret"),
        "certified_rate": np.mean([row["winner"] is not None for row in rows]).item(),
        "false_certificates": sum(row["false_certificate"] for row in rows),
    }


def _validate(manifest, records):
    config = manifest["protocol"]
    seeds = config["held_out_seeds"] if manifest["split"] == "held-out" else config["development_seeds"]
    cells = list(product(config["families"], seeds, config["bins"], config["coverage"]))
    expected = {(*cell, method, budget) for cell in cells for method in METHODS
                for budget in range(max(config["budgets"]) + 1)}
    for cell in cells:
        expected.update((*cell, name, budget) for name, budget in (
            ("interval", 0), ("midpoints", 0), ("oracle", 0),
            ("all_scores", config["retrievable_prefix"])))
        if cell[0] == "fork" and config["retrievable_prefix"] >= config["primary_budget"]:
            expected.add((*cell, "hindsight", config["primary_budget"]))
    if (manifest["failures"] or len(records) != manifest["rows"] or len(records) != len(expected)
            or {_key(row) for row in records} != expected
            or len(cells) != manifest["instances"]
            or sum(row["false_certificate"] for row in records) != manifest["false_certificates"]):
        raise ValueError("study results are incomplete or inconsistent with the manifest")
    return config, cells


def summarize(manifest, records):
    config, cells = _validate(manifest, records)
    all_rows = {_key(row): row for row in records}
    primary_budget = config["primary_budget"]
    curves = defaultdict(list)
    references = defaultdict(list)
    condition = defaultdict(list)
    for row in records:
        family, method, budget = row["family"], row["method"], row["budget"]
        if method in METHODS and budget in config["budgets"]:
            curves[(family, method, budget)].append(row)
            if budget == primary_budget:
                condition[(family, row["bins"], row["coverage"], method)].append(row)
        elif method not in METHODS:
            references[(family, method, budget)].append(row)
    by_seed, by_margin, by_rank = defaultdict(list), defaultdict(list), defaultdict(list)
    lookups = []
    for cell in cells:
        gaussian = all_rows[*cell, "gaussian", primary_budget]
        witness = all_rows[*cell, "witness", primary_budget]
        delta = gaussian["bound"] - witness["bound"]
        by_seed[cell[:2]].append(delta)
        by_margin["margin < 0.025" if witness["true_margin"] < .025 else "margin ≥ 0.025"].append(delta)
        by_rank[str(witness["pool_rank"])].append(delta)
        crossed = [
            next((len(all_rows[*cell, method, b]["queries"])
                  for b in range(max(config["budgets"]) + 1)
                  if all_rows[*cell, method, b]["winner"]), None)
            for method in ("gaussian", "witness")
        ]
        if None not in crossed:
            lookups.append(crossed[0] - crossed[1])
    paired = [{"family": family, "seed": seed, "cells": len(vals), "difference": float(np.mean(vals))}
              for (family, seed), vals in sorted(by_seed.items())]
    rng = np.random.default_rng(config["analysis_seed"])
    bootstraps, family_means = [], {}
    for family in config["families"]:
        vals = np.array([row["difference"] for row in paired if row["family"] == family])
        family_means[family] = float(vals.mean())
        bootstraps.append(rng.choice(vals, (config["bootstrap_replicates"], len(vals))).mean(axis=1))
    low, high = np.quantile(np.mean(bootstraps, axis=0), [.025, .975])
    return {
        "split": manifest["split"], "instances": len(cells), "rows": len(records),
        "false_certificates": manifest["false_certificates"],
        "primary": {"budget": primary_budget, "difference": float(np.mean(list(family_means.values()))),
                    "ci95": [float(low), float(high)], "family_means": family_means},
        "paired": paired,
        "curves": [{"family": f, "method": m, "budget": b, **_stats(rows)}
                   for (f, m, b), rows in sorted(curves.items())],
        "reference_points": [{"family": f, "method": m, "budget": b, **_stats(rows)}
                             for (f, m, b), rows in sorted(references.items())],
        "conditions_at_primary_budget": [
            {"family": f, "bins": b, "coverage": c, "method": m, **_stats(rows)}
            for (f, b, c, m), rows in sorted(condition.items())],
        "descriptive_margin": {k: {"n": len(v), "difference": float(np.mean(v))} for k, v in by_margin.items()},
        "descriptive_rank": {k: {"n": len(v), "difference": float(np.mean(v))} for k, v in by_rank.items()},
        "lookups_saved_at_both_certified": {
            "n": len(lookups), "eligible_instances": len(cells),
            "mean_gaussian_minus_witness": float(np.mean(lookups)) if lookups else None,
        },
    }


def render(run_path, output):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    run = Path(run_path)
    manifest = load_json(run / "manifest.json")
    if _sha(run / "rows.jsonl") != manifest["rows_sha256"]:
        raise ValueError("rows checksum does not match the manifest")
    with (run / "rows.jsonl").open() as lines:
        records = [json.loads(line) for line in lines]
    summary = summarize(manifest, records)
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    (output / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")

    families = manifest["protocol"]["families"]
    fig, axes = plt.subplots(1, len(families), figsize=(11, 3.4), sharey=True, squeeze=False,
                             layout="constrained")
    for ax, family in zip(axes[0], families, strict=True):
        for method in METHODS:
            rows = [row for row in summary["curves"] if row["family"] == family and row["method"] == method]
            ax.plot([r["budget"] for r in rows], [r["bound"] for r in rows],
                    label=method.capitalize(), color=COLORS[method], marker="o", markersize=3)
        ax.set(title=family.capitalize(), xlabel="Lookup budget")
        ax.grid(axis="y", color="#dddddd")
    axes[0, 0].set_ylabel("Remaining regret bound / horizon")
    axes[0, -1].legend(frameon=False, fontsize=8)
    fig.savefig(output / "budget-curves.png", dpi=180, metadata={"Software": "RLTune"})
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 3.4), layout="constrained")
    for i, family in enumerate(families):
        vals = [row["difference"] for row in summary["paired"] if row["family"] == family]
        ax.scatter(vals, i + np.linspace(-.17, .17, len(vals)), color="#5338a5", s=18, alpha=.7)
        ax.scatter(summary["primary"]["family_means"][family], i, color="#151521", marker="D", s=35)
    ax.axvline(0, color="#777777", linewidth=1)
    ax.set(yticks=range(len(families)), yticklabels=[f.capitalize() for f in families],
           xlabel="Gaussian minus witness regret bound / horizon")
    fig.savefig(output / "paired-differences.png", dpi=180, metadata={"Software": "RLTune"})
    plt.close(fig)
    return summary["primary"] | {"instances": summary["instances"]}
