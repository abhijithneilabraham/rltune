# Archive and policy format v1

Supply two UTF-8 JSON documents with unique object keys. All numbers must be finite. Probabilities must sum to one within 1e−12. There are 1–32 live states, 1–4 actions and 1–32 steps. See the [sample archive](../examples/fork-archive.json) and [sample policy set](../examples/fork-policies.json).

| Archive field | Meaning |
| --- | --- |
| `version` | Integer 1 |
| `horizon` | Maximum number of actions |
| `initial` | Probability vector of length S over live states |
| `transitions[s][a]` | Probability vector of length S+1. Index S ends the episode. |
| `episodes` | List of unique episodes. An empty archive is valid. |
| `episodes[].id` | Nonempty text ID |
| `episodes[].steps` | Ordered arrays `[state, action, reward_low, reward_high]`. States and actions are zero-based. Endpoints are inclusive and lie in [0,1]. |
| `episodes[].available` | Boolean indicating that an original episode score can be retrieved |
| `episodes[].score` | Optional object with numeric `value` and nonnegative `error`. Omit `error` for an exact score. Omit the entire object for an unopened or missing score. |

A trace shorter than the horizon must be able to terminate on its final action. Scores sum original rewards for all listed actions, including the final action. Never append padding actions. A time-limit cutoff at the horizon is implicit. Observations for the same pair constrain the same stationary reward. An unvisited pair starts with [0,1]. Convert rewards and scores together if the simulator uses other units. If an adapter infers intervals from rounded codes, validate witness round-trips before interpreting a reversal. This schema defines closed intervals as the observations.

The policy file is an object with `version` equal to 1 and a `policies` object keyed by unique names. A stationary policy has shape [S,A]. A time-dependent policy has shape [H,S,A]. Each last-axis row is a probability vector.

To add an even mixture of the sample's left and right paths, add `"mixed": [[0.5, 0.5], [1, 0], [1, 0]]` to its `policies` object. To reveal a score, add `"score": {"value": 0.96}` to the appropriate episode and rerun the audit. Set `available` to false when a historical score cannot be looked up. A score already present always constrains the audit.

## Output

- `certified` means a candidate has a strict lower bound above tolerance against every other candidate. `unresolved` can still return pair comparisons and a minimax candidate. `invalid_input` covers malformed or contradictory observations. Exit code 2 indicates an input or argument error.
- Pair gaps are first-policy minus second-policy. `first` and `second` indicate a certified sign. `reversal` has two endpoint witnesses with opposite signs. `tie` is identical expected visit counts. `numerical_tie` confines the gap to the numerical neighborhood of zero.
- `low_world` and `high_world` are reward tables in [S,A] order. Recompute interval intersections, episode sums and policy-value gaps to inspect them.
- `regret` gives a candidate-wise upper bound in return units. `suggested_episode` is an unopened ID or null.
- The LP checks witness feasibility within 1e−8 and rounds bounds outward using dual residuals, the reward box and a numerical margin. Contradictions near solver precision can be indistinguishable from rounding. Indeterminate solves yield no certificate.

## Add a retrieval rule

A rule receives the public `Archive`, revealed scores, policy occupancies and audit result. It returns an available unopened ID or `None`. This example retrieves the longest remaining episode.

```python
def longest_episode(archive, revealed, visits, result):
    if result.winner or result.minimax_policy is None:
        return None
    known = archive.revealed.keys() | revealed.keys()
    return min(
        (name for name in archive.available if name not in known),
        key=lambda name: (-archive.counts[name].sum(), name),
        default=None,
    )
```

Call the auditor again after retrieving the returned ID. Register a new protocol version before adding a rule to a held-out comparison.
