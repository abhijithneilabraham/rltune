# Which episode scores settle an offline policy comparison?

RLTune certifies comparisons between fixed policies when archived step rewards are given as intervals and some exact episode scores remain available. A linear program bounds each pairwise return gap over a shared reward table. Retrieving a score adds a weighted sum constraint on that table. The resulting feasible set can determine the winning policy while leaving individual step rewards ambiguous.

**Held-out result.** At four lookups, the proposed witness rule left a larger mean worst-case regret bound than the Gaussian comparator. The registered Gaussian-minus-witness difference was **−0.001916** in return-per-horizon units, with a paired 95% bootstrap interval of **[−0.002827, −0.001115]**. The experiment covered 240 instances across three generators and yielded zero false certificates under the model assumptions. The interval describes variation across these generators. [Full analysis](held-out/figures/summary.json) · [Raw rows](held-out/rows.jsonl)

## Method

For a policy with expected visit counts d and a stationary reward vector r, its undiscounted value is d · r. The archive supplies a reward box and, for each retrieved episode, a constraint x · r = y using its count vector x and raw total y. Minimizing a policy-gap objective over the feasible set gives a lower bound. Maximizing it gives an upper bound. If one policy's lower gap bound is positive against every rival, that policy is the strict winner. If no strict winner is certified, the candidate with the smallest worst-case regret gives a decision with a reported bound.

For a minimization objective c, equality multipliers α and nonpositive inequality multipliers β give the lower bound α·y + β·b + min over the reward box of (c − Xᵀα − Aᵀβ)·r, where A·r ≤ b represents rounded episode scores. The implementation evaluates this expression with an outward numerical margin. Reversal witnesses come from feasible endpoint solutions and can be replayed independently. The unit suite cross-checks the worked case against rational vertex enumeration. The study independently scores every policy by a rational Bellman backup using the stored decimal inputs. [Audit code](../src/rltune/audit.py) · [Reference scorer](../src/rltune/reference.py)

All rules see the same traces, available records and policy set. Random retrieval uses a seeded permutation. Coverage maximizes the residual norm of a candidate count row. Gaussian acquisition maximizes the conditional variance reduction for a return gap. Witness acquisition chooses the largest score discrepancy between two extremal reward tables for that gap. Both directed rules use the minimax candidate and its worst rival. Gaussian acquisition adapts the linear-query objective of Information Directed Reward Learning. The scope of the contribution is a measured extension to the combined interval-and-score archive and a shareable audit tool. [Related work and code references](related-work.md)

## Held-out experiment

The benchmark crosses two reward interval widths with uniform or concentrated behavior, using 20 seeds per family and 64 archived episodes per instance. The primary comparison averages the four width and behavior conditions within each seed, then weights the three families equally. The confidence interval uses 10,000 paired seed-block bootstrap replicates within family. [Protocol](protocol.json) · [Pre-run hashes](freeze.json)

Mean remaining regret bound divided by horizon at four lookups. Parentheses give the percentage of instances in which the rule certified a strict winner.

| Family | Random | Coverage | Gaussian | Witness |
| --- | ---: | ---: | ---: | ---: |
| Fork | 0.02160 (71.25%) | 0.00824 (97.50%) | 0.00824 (97.50%) | 0.00824 (97.50%) |
| Slippery grid | 0.02014 (22.50%) | 0.02187 (22.50%) | 0.00999 (46.25%) | 0.01305 (37.50%) |
| Inventory | 0.00610 (80.00%) | 0.00278 (87.50%) | 0.00000 (100.00%) | 0.00269 (91.25%) |

![Remaining regret by lookup budget in the fork, grid and inventory families](held-out/figures/budget-curves.png)

The Gaussian rule used **0.54 fewer lookups on average** among the 207 instances where both rules certified within eight lookups. Even retrieving all scores left ambiguity in 2 of 80 fork instances and 12 of 80 grid instances. The four-score hindsight reference on the fork matched the all-score bound. The figure below uses a point per paired seed block and a diamond per family mean. The JSON includes true regret, reference points, condition-specific summaries and descriptive stratification by margin and row rank. [Full analysis](held-out/figures/summary.json)

![Paired Gaussian-minus-witness differences by seed, with family means](held-out/figures/paired-differences.png)

## When additional episode scores fail

In the worked fork, the left-minus-right gap moves from [−0.60, +0.40] to [−0.14, +0.36] after one score and settles at +0.32 after two. The first two intervals each admit an opposite pair of policy orderings. In the rank-deficient fork, the pool contains only repeated left-path counts. The witness rule retrieves a duplicate and the regret bound stays the same. More generally, a return contrast in the span of the retrieved count rows is identified. Null-space directions can preserve every retrieved sum while changing a contrast. [Worked witnesses](fork.json) · [Diagnostic runs](diagnostics.json)

A witness rule uses a single pair of extremal worlds. A separating projection can leave other feasible reward tables with similar policy gaps. When all remaining rows yield zero disagreement, the rule can fall back to a redundant lookup. The cause of the Gaussian advantage remains a separate empirical question. The duplicate diagnostic demonstrates one failure directly. The stochastic-reward diagnostic gives a different failure: both realized episode scores satisfy a deterministic reward table that certifies left, while the true means favor right (0.63 versus 0.97). Those scores were individual realizations and the deterministic constraint was misspecified. [Diagnostic runs](diagnostics.json)

The study assumes known transitions, stationary deterministic rewards, a finite policy set and complete reward intervals. It uses three synthetic families, exact archival scores in the primary experiment, and equal per-record lookup cost. The rounded-score model is exercised only in diagnostics. Real recovery costs, model uncertainty and stochastic-reward certification remain outside the evidence of this study.

## Reproduction

The final development study and figure generation took about 38 seconds combined on an Apple M1 with 8 GiB memory. Peak process RSS across those commands was about 136 MiB. The held-out study took about 112 seconds end-to-end and its raw JSONL uses 4.9 MB. The solver ran with one worker. The manifests contain dependency versions, seed configuration, command, solver options, hashes and resource use. The source-base revision identifies the starting Git commit. The freeze identifies the actual executed source files. [Development run](development/manifest.json) · [Held-out run](held-out/manifest.json) · [Reproduction commands](../README.md)

A separate checkout installed the locked dependencies from the local cache and reproduced the fork JSON, both figure PNGs, the analysis JSON and all 9,680 held-out rows byte for byte. Six regression tests passed in that checkout. A clean wheel installation also reproduced the fork. A custom archive with a third, mixed policy and two embedded scores certified the left policy and returned all three pairwise comparisons.
