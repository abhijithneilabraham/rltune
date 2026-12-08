# RLTune | Which episode scores settle an offline policy comparison?

**Research protocol · 8 December 2026.** Build a CPU-only auditing tool for a researcher who has two or more candidate policies, a small known simulator, and an archive with coarsened rewards. The researcher wants to know whether the archive establishes which policy earns the larger *original* expected return. If the answer is ambiguous, the tool should show two compatible explanations and identify an episode whose raw score would help distinguish them.

The concrete use case is retrospective. A replay export contains reward intervals and state/action traces. A separate evaluator has retained some original episode scores, and joining or validating each score costs effort. The available episode IDs are known before selection. If raw scores have been discarded, the auditor must work with the existing intervals. If all scores are cheaply available, use all of them. Query counts measure retrieval effort under this scenario. They do not establish storage savings. RL tooling already distinguishes game scores from clipped rewards. The prevalence and cost of retrieving such scores in real archives remain open empirical questions. [rlpyt environment documentation](https://rlpyt.readthedocs.io/en/latest/pages/env.html)

## A small example that fixes the meaning of “certified”

A two-step fork offers a left path and a right path. Each path pays once on entry and once on exit. Both left rewards are logged in [0.25, 0.50], both right rewards in [0.30, 0.55]. The two policies always take opposite paths. One compatible world pays 0.48 twice on the left and 0.32 twice on the right. Another pays 0.26 twice on the left and 0.54 twice on the right. The same archive admits opposite winners, even if it contains thousands of repeats.

Now retrieve a left-path score of 0.96. The right path can still earn between 0.60 and 1.10. Retrieve a right-path score of 0.64 and the left policy wins by 0.32. Individual step rewards still have multiple feasible values. These are hand calculations. They supply the first regression fixture and illustrate why recovering every reward can be unnecessary.

## What earlier research already answers

| Primary work | Established result and consequence for this project |
| --- | --- |
| Regan & Boutilier, UAI 2009 | Minimax regret and reward elicitation already support decisions over feasible reward sets. Reuse pairwise worst-case regret and credit the source. [Paper](https://arxiv.org/abs/1205.2619) |
| Efroni, Merlis & Mannor, AAAI 2021 | A trajectory sum can inform step-reward inference. Use the episode visit-count representation as a baseline ingredient. [Paper](https://arxiv.org/abs/2008.06036) |
| Lindner et al., information-directed reward learning | Queries can target return differences between plausible policies. Include a policy-directed linear-Gaussian design comparator. [Paper](https://arxiv.org/abs/2102.12466) |
| Ren & Xie, June 2026 preprint | Outcome-level supervision and coverage already have an offline policy-optimization theory. Here the target is an auditable ordering of a named, finite set of policies in one archive. [Preprint](https://arxiv.org/abs/2606.18531) |

**Candidate contribution.** Evaluate the marginal value of individual raw-score records when both rounded step rewards and a fixed pool of episode traces survive. Deliver a checkable decision bound, explicit reversals when possible, and a paired benchmark of score-retrieval rules. The proposed novelty lies in this specific archive audit and measurement. The review above establishes precedents for each mathematical ingredient. Before claiming priority, follow backward and forward citations for reward elicitation, partial identification, active reward learning and mixed step/trajectory feedback. Record the closest matching observation model, query type, decision and public artifact. If the combination already exists, reproduce its strongest method and frame the release as a replication or a measured extension.

## Research templates to adopt

| Source | Practice inherited | Where it shows up |
| --- | --- | --- |
| Google DeepMind, Behaviour Suite | Small diagnostic tasks isolate a capability. | Each environment ships one identifiable case, one persistent ambiguity and an explanation of the difference. [bsuite](https://github.com/google-deepmind/bsuite) |
| Berkeley AI Research, D4RL | Dataset collection conditions form part of the benchmark. | Generate broad and narrow behavior coverage for the same dynamics and policy set. Report each condition separately. [D4RL design](https://bair.berkeley.edu/blog/2020/06/25/D4RL/) |
| University of Alberta, RLAI, RL-Glue | A stable interface lets experiments interchange components. | Keep the generator, selector, auditor and scorer independently callable. A new selector receives the same public inputs as the baselines. [RLAI resources](https://spaces.facsci.ualberta.ca/rlai/resources/) |

These are design precedents. Write a small native implementation and cite any code or fixture later adapted from upstream.

## Observation model and decision rule

- Use a finite episodic Markov decision process with known transitions, initial-state distribution and horizon H. Rewards are stationary deterministic numbers r(s,a) in [0,1]. Sum undiscounted rewards through termination. A terminal transition receives its final reward once. Padding contributes zero. Stochastic transitions are permitted.
- For each visited state/action, intersect its published closed interval observations. Unseen pairs keep [0,1]. The archive contract allows either endpoint. An adapter for a deterministic rounding convention must record its endpoint rules. Conservative closed bounds support a one-sided certificate, but a claimed reversal requires witnesses that actually round back to the exported codes.
- Each retrievable episode e contributes a count vector x_e over state/action pairs. Its raw score y_e gives the constraint x_e · r = y_e. A score with declared rounding error δ gives |x_e · r − y_e| ≤ δ instead. All labels must use the same reward units and termination convention. Contradictory constraints produce an invalid-input result.
- Compute d_i, the expected visit-count vector for policy i, by forward propagation through the known dynamics. Then J_i = d_i · r. For feasible reward set F, solve L_ij = min over F of (d_i − d_j) · r and U_ij = max over F of the same expression. A strict winner i needs L_ij above numerical tolerance for every j ≠ i. Report ties and unresolved pairs explicitly. An interval that merely touches zero does not demonstrate a reversal.
- Return a conservative regret bound B_i = max over j of U_ji, including j = i. Select the candidate with smallest B_i when a decision is requested despite uncertainty. A pair with L_ij < 0 < U_ij needs two feasible reward tables that give opposite signs. Save both and replay their bounds, labels and policy values independently. Use dual bounds or conservative solver error margins for strict certificates. An inconclusive solve yields an unresolved status.
- The public audit input contains dynamics, policies, traces, intervals, available IDs and already retrieved labels. Hidden rewards and unopened scores belong to a scoring harness. The generator fixes policies independently of raw rewards. An estimated transition model, a stochastic reward process or a learned representation would require a new uncertainty analysis.

**A diagnostic with a known answer.** Stack the retrieved count rows into X and their exact scores into y. If a policy difference d_i − d_j equals Xᵀa for some vector a, its return gap equals aᵀy for every feasible reward table. The fork after both lookups has a = (1, −1). Conversely, from a reward table strictly inside all interval bounds, a small perturbation along any vector in the null space of X preserves those scores. If it changes the policy gap, the gap is not point-identified. Its sign can still be known. Include fixtures for both a variable gap with fixed sign and a gap that can cross zero.

## Experiment to register before looking at held-out runs

**Hypothesis.** With four score lookups, targeting disagreement between feasible reward tables lowers the worst-case remaining decision regret more than a policy-directed Gaussian query rule. The primary endpoint is the paired difference in min_i B_i / H at budget four (comparator minus proposed, positive favors proposed). This metric stays defined on ties and unresolved archives.

| Retrieval rule | Specification |
| --- | --- |
| Random | Draw a seeded permutation of available IDs without replacement. |
| Coverage | Pick the count vector with largest residual norm after projection off the span of retrieved rows. Break ties by episode ID. |
| Policy-directed Gaussian design | Start with independent coordinates with variances equal to interval width squared divided by 12. Condition covariance on each revealed count projection. For the incumbent and its largest-regret rival, pick the row maximizing reduction in variance of their return difference. Handle zero variance as zero gain. Use the common interval auditor to score the selected rows. This is a linear-Gaussian adaptation of the IDRL principle. |
| Proposed witness rule | For the same incumbent and rival, obtain reward tables minimizing and maximizing their value difference. Pick the unused row maximizing the absolute difference between its scores under those two tables. Deduplicate equivalent count vectors when breaking ties and use the lowest eligible ID. A large disagreement can still leave other plausible rivals. |
| Reference points | Report the interval-only auditor, a policy picked from interval midpoints, all retrievable scores and the scorer's full-reward optimum. On the tiny fork, enumerate all size-four subsets when available to measure the best achievable bound for that realized archive. The hindsight subset uses privileged labels. |

Determine incumbents by minimax regret. Choose the worst *other* rival, with stable policy-ID ties. If a winner is already certified, carry its zero regret forward. If a selector exhausts the pool, carry its last result forward. Give all rules identical available IDs and budgets.

**Instances.** Use three generators with small, enumerable dynamics. The fork isolates repeated rows and a missing branch. A slippery grid with short and long routes tests stochastic occupancy. A finite inventory controller with random demand tests recurrent visits to the same state/action. Charge deterministic holding and ordering costs based on the current pair and rescale to [0,1]. Demand drives the transition. Fix four policies per family using route preferences or reorder thresholds and their stochastic mixtures. In the fork include the two pure paths. Archive 64 behavior episodes per instance. Cross two widths (0.10, 0.25) with two collection policies (uniform action exploration and 90% fixed-policy / 10% uniform action mixture). Define bin edges, dynamics, latent reward generation, retrievable IDs and policy tables in versioned configs before the freeze. Include a deliberately rank-deficient pool as a diagnostic outside the primary grid.

**Analysis.** Use development seeds 0–4 and held-out seeds 100–119 per family. Derive named streams for dynamics, rewards, traces and retrieval from the family and seed. Share latent worlds across width and coverage variants and share archives across methods. At budgets 0, 1, 2, 4 and 8, report certified-winner rate, bound, true normalized regret, and false certificates against an independent exact scorer. Plot every family's budget curve and the paired primary differences. Average the four width/coverage cells within seed, then average seeds and weight the three fixed families equally. Bootstrap whole paired seed blocks within family for a 95% interval (10,000 replicates, fixed analysis seed). Treat the interval as uncertainty across instances of these generators. A positive lower endpoint supports the directional hypothesis. A crossing interval is inconclusive. Any false certificate under the declared assumptions blocks release of that solver version.

**Interpretation and stress tests.** Report score lookups saved only where both rules reach the same decision threshold. Stratify by policy margin and row rank as descriptive analyses. Test duplicate rows, missing coverage, rounded episode scores, inconsistent labels and a stochastic-reward violation. In the last case demonstrate how a formally feasible equality can still give the wrong answer under misspecification. Show one case where the proposed selector wastes a lookup. If the Gaussian or coverage rule wins, release its curves and explain the cost of targeting only one pair of witnesses.

## Implementation sequence and exit evidence

| Stage | Deliverable | Evidence required to advance |
| --- | --- | --- |
| 0 · Foundation | This plan and the two agent entry files. | Only these three Markdown files in the checkout outside Git metadata. |
| 1 · Reference audit | Implement the worked fork, forward occupancy, interval LP and an independent tiny reference enumerator. | Reproduce the two reversals and the 0.32 gap. Cross-check box-only bounds analytically. Verify monotone bounds after adding a score, certificate soundness, terminal accounting and infeasibility. |
| 2 · Pilot | Implement selectors, generators, scorer boundary and a reproducible development run. | All methods see identical public data. Test that permuting hidden scores cannot affect the next query before reveal. Profile peak memory, disk and time on this Mac. Freeze the protocol and configuration hash before held-out scoring. |
| 3 · Study | Run the fixed grid, archive raw rows and render figures from those rows. | Reproduce the primary endpoint from a fresh process, account for every seed and failure, inspect witness examples, and publish the paired intervals and all baselines. |
| 4 · Usable release | Ship a Python package, CLI, documented input schema, sample archive, license chosen for distribution, citation metadata and short research report. | A second checkout reproduces the fork and a study figure offline after dependency installation. An external user can substitute their own archive and policy table using the schema example. |

**Compute budget.** The reference machine is an Apple M1 with 8 GiB unified memory. Use Python, NumPy and SciPy's CPU linear-programming solver. Develop with one worker and one numerical-library thread. Keep each task at ≤32 states, ≤4 actions and H ≤32. Target <60 seconds for the smoke run, <2 GiB peak resident memory, <1 GiB output and <4 hours for the complete study. These are planning ceilings. Time a representative development slice including figure generation before extrapolating. If it misses budget, reduce the grid on development data, version the revised protocol and freeze it before examining held-out results. Installation may fetch wheels. Experiments generate their data locally and require no network services, model downloads, API keys or GPU.

**User interface.** The `rltune audit archive.json --policies policies.json` produces machine-readable pairwise bounds, witnesses and status. `rltune reproduce fork` runs the worked example. The report command consumes saved rows so a reader can regenerate a figure without rerunning the study. Version the archive schema, define state/action indexing, shapes, time units, episode boundaries and missing-score semantics, and ship an example of adding one policy and one retrieval rule.

**Research output.** Aim for one table comparing retrieval rules at equal cost, one figure showing remaining ambiguity against budget, one inspectable reversal, and one written account of where aggregate feedback fails. Save the exact commands, configs, seeds, source revision, dependency versions, solver tolerances, statuses and resource use with the results. The reusable contribution is an audit a reader can rerun even if the proposed query rule loses.

## Registration record

[Protocol v1](research/protocol.json) sets the complete instance grid. [The freeze](research/freeze.json) records its SHA-256 and the SHA-256 of every experiment module. The development run uses those same sources and configuration. The held-out runner verifies both before opening its output directory.

The source fixes finite task templates and named SHA-256 seed streams. In the benchmark fork, behavior may choose either terminal action, so several different episode count vectors can share the same first action. In diagnostic fixtures, terminal actions are constrained to the routes in the worked example. All 64 benchmark episodes are retrievable. Exact episode totals are accumulated with compensated summation. Recorded intermediate budgets allow the report to count actual lookups when both methods certify before the end of the curve. The planned maximum budget and sample size were kept after the development profile.
