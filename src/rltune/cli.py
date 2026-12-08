"""Command-line entry points for auditing and reproduction."""

import argparse
import json
from pathlib import Path

from .audit import audit
from .generators import fork_fixture
from .model import InputError, Score, load_json, occupancies, read_archive, read_policies
from .selectors import select


def _print(data):
    print(json.dumps(data, indent=2, allow_nan=False))


def _audit(args):
    try:
        archive = read_archive(load_json(args.archive))
        policies = read_policies(load_json(args.policies), archive)
    except InputError as error:
        _print({"status": "invalid_input", "message": str(error)})
        return 2
    result = audit(archive, policies)
    output = result.as_dict(archive.reward_shape)
    output["suggested_episode"] = select("witness", archive, {}, occupancies(archive, policies), result)
    _print(output)
    return 2 if result.status == "invalid_input" else 0


def _reproduce(_args):
    data, policy_data = fork_fixture()
    archive = read_archive(data)
    policies = read_policies(policy_data, archive)
    scores = [{}, {"left": Score(0.96)}, {"left": Score(0.96), "right": Score(0.64)}]
    _print([{"revealed": list(s), **audit(archive, policies, s).as_dict(archive.reward_shape)}
            for s in scores])
    return 0


def _diagnose(_args):
    from .diagnostics import diagnostics

    _print(diagnostics())
    return 0


def _study(args):
    from .benchmark import run

    summary = run(args.config, args.split, args.output, args.freeze)
    _print(summary)
    return 1 if summary["failures"] or summary["false_certificates"] else 0


def _freeze(args):
    from .benchmark import registration

    with Path(args.output).open("x") as handle:
        json.dump(registration(args.config), handle, indent=2)
        handle.write("\n")
    return 0


def _report(args):
    from .report import render

    _print(render(args.run, args.output))
    return 0


def main(argv=None):
    parser = argparse.ArgumentParser(prog="rltune", description=__doc__)
    sub = parser.add_subparsers(required=True)
    check = sub.add_parser("audit", help="audit a public archive and suggest a score lookup")
    check.add_argument("archive")
    check.add_argument("--policies", required=True)
    check.set_defaults(handler=_audit)
    reproduce = sub.add_parser("reproduce", help="reproduce the two-path example")
    reproduce.add_argument("fixture", choices=["fork"])
    reproduce.set_defaults(handler=_reproduce)
    diagnose = sub.add_parser("diagnose", help="reproduce diagnostic counterexamples")
    diagnose.set_defaults(handler=_diagnose)
    freeze = sub.add_parser("freeze", help="record the protocol and source hashes")
    freeze.add_argument("--config", required=True)
    freeze.add_argument("--output", required=True)
    freeze.set_defaults(handler=_freeze)
    study = sub.add_parser("study", help="run a registered benchmark split")
    study.add_argument("--config", required=True)
    study.add_argument("--split", choices=["development", "held-out"], required=True)
    study.add_argument("--freeze")
    study.add_argument("--output", required=True)
    study.set_defaults(handler=_study)
    report = sub.add_parser("report", help="generate results and figures from saved rows")
    report.add_argument("run")
    report.add_argument("--output", required=True)
    report.set_defaults(handler=_report)
    args = parser.parse_args(argv)
    try:
        return args.handler(args)
    except (OSError, ValueError, ImportError) as error:
        parser.exit(2, f"rltune: {error}\n")


if __name__ == "__main__":
    raise SystemExit(main())
