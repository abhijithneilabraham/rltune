# Working on RLTune

Read [the research plan](plan.md) before changing the project. It defines the observation model, experiments, compute limits and evidence required at each stage. Keep changes to the scientific protocol in that file so contributors share one specification.

## Current handoff

The CPU audit package and registered benchmark are implemented. The [research report](research/report.md) records the held-out finding and limitations. [The freeze](research/freeze.json) binds the observation protocol to the exact source that generated the results. Keep the frozen data and source hashes available when creating a new protocol version. The previous project is recoverable in Git at `ca75ee2`.

The standard checks are `uv run --offline --no-sync python -m unittest discover -s tests -v`, `uv run --offline --no-sync rltune reproduce fork`, and `uv run --offline --no-sync rltune report research/held-out --output runs/figures`. Installation and full rerun commands are in [README.md](README.md).

For an implementation session, inspect the working tree and the most recent stage evidence. Take the earliest unfinished deliverable within the owner's requested scope. Leave a handoff with the stage, files changed, exact verification commands, observed results, unresolved failures and the next acceptance check. Update this handoff when the stage changes.

## Scientific contract

- Keep the reward table and unopened scores behind the evaluator. Selectors may read only public inputs and previously retrieved scores. Save episode IDs for every lookup so the experiment can be replayed.
- Test the auditor against an independently calculated value or an enumerated tiny instance. Matching two calls to the same solver does not establish correctness. Check interval feasibility, equality residuals, signed return gaps and certificate bounds.
- Treat a numerically marginal result as unresolved. A demonstrable ranking reversal needs two feasible worlds and opposite policy orderings. Preserve examples of ties, invalid input and persistent ambiguity in the output.
- Use paired seeds, identical candidate policies and equal retrieval budgets. Tune on development seeds. Freeze the protocol before accessing held-out outcomes. Record any later change, its reason and the runs it affects. Label post-hoc analyses as exploratory.
- Keep raw run rows and failures. Generate numerical claims, tables and plots from saved data. Label hand calculations, hypotheses, measurements and negative findings accurately. Attribute published methods and describe adaptations.
- Keep reproduction local on CPU. During the pilot, measure whole-process peak memory and elapsed time on the reference Mac. Document installation separately from the offline run. Publish an archive schema and a minimal example so other researchers can supply a policy set.

## Repository conventions

Use the lowercase root filenames in links. Put enduring experimental decisions in the plan and short operational directions here. Once implementation is authorized, prefer a small Python package with a CLI that calls the same audit function available to library users. Keep fixture generation independent of report generation.

Use `abhijithneilabraham <abhijithneilabrahampk@gmail.com>` as both author and committer for new commits. Use only that identity for a required DCO sign-off. Omit assistant attribution and preserve existing authorship. Before pushing, inspect the author, committer and full message of each new commit.
