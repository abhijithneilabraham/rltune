# RLTune

**Can you still tell which RL policy performed better after rounding the logged rewards?**

Say you're comparing two inventory controllers in a simulator. You have the old state/action logs, but their per-step rewards were rounded. A separate evaluation archive still has the original episode totals. RLTune tells you whether the logs already establish a winner and, if they leave room for either controller to win, suggests which episode total to look up next.

## How it works

Each rounded reward gives a range of possible original values. An original episode total adds a constraint: the rewards for the actions in that episode must sum to that total. A linear program finds the smallest and largest possible gap in expected return between the two policies. If the whole range is positive, the first policy wins for every reward table consistent with the logs. If either policy can win, RLTune shows two compatible reward tables that give opposite winners.

## Run the example

```sh
uv sync --frozen --extra report
uv run --offline --no-sync rltune reproduce fork
```

Two policies take different routes through a two-step simulator. Their left-minus-right return gap starts at **[−0.60, +0.40]**. Retrieving the left episode's total narrows it to **[−0.14, +0.36]**. Retrieving the right episode's total fixes it at **+0.32**. You can establish the winner without recovering every step reward.

Use `rltune audit archive.json --policies policies.json` for your own data. The method assumes known dynamics, deterministic step rewards and a fixed set of candidate policies. [Input format and examples](docs/archive-v1.md)

## Benchmark result

On 240 held-out synthetic instances, a Gaussian rule for choosing which score to retrieve left **24% less worst-case regret** after four lookups than our proposed rule. The full study ran in about two minutes on an 8 GB M1 Mac. [Report, figures and raw data](research/report.md)

```sh
uv run --offline --no-sync rltune report research/held-out --output runs/figures
uv run --offline --no-sync rltune study --config research/protocol.json --split held-out --freeze research/freeze.json --output runs/new-held-out
```
