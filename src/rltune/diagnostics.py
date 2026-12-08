"""Small model checks and explicit counterexamples to overinterpretation."""

from copy import deepcopy

from .audit import audit_occupancies, TOLERANCE
from .generators import fork_fixture
from .model import Score, occupancies, read_archive, read_policies
from .selectors import select


def diagnostics():
    data, policy_data = fork_fixture()
    archive = read_archive(data)
    policies = read_policies(policy_data, archive)
    visits = occupancies(archive, policies)

    def check(scores):
        return audit_occupancies(archive, visits, scores).as_dict(archive.reward_shape)

    # Hold the right path out of the pool and repeat the left projection.
    duplicate = deepcopy(data["episodes"][0])
    duplicate["id"] = "left-repeat"
    data["episodes"] = [data["episodes"][0], duplicate]
    restricted = read_archive(data)
    prior_scores = {"left": Score(.96)}
    before = audit_occupancies(restricted, visits, prior_scores)
    query = select("witness", restricted, prior_scores, visits, before)
    after = audit_occupancies(restricted, visits, prior_scores | {query: Score(.96)})
    assert before.pairs[0].status == after.pairs[0].status == "reversal"
    assert abs(before.pairs[0].upper - after.pairs[0].upper) <= TOLERANCE
    assert abs(before.pairs[0].lower - after.pairs[0].lower) <= TOLERANCE

    # Each left reward is .26 with probability 3/4 and .48 otherwise.
    # Each right reward is .54 with probability 3/4 and .32 otherwise.
    # These distributions have support inside the archived bounds.
    # The queried outcome below has positive probability under those laws.
    stochastic_means = {"left": 2 * (.75 * .26 + .25 * .48),
                        "right": 2 * (.75 * .54 + .25 * .32)}
    stochastic_audit = check({"left": Score(.96), "right": Score(.64)})
    assert stochastic_audit["winner"] == "left" and stochastic_means["left"] < stochastic_means["right"]
    return {
        "duplicate_rank_deficiency": {
            "first_score": .96, "selected_duplicate": query,
            "before": before.as_dict(restricted.reward_shape),
            "after": after.as_dict(restricted.reward_shape),
        },
        "rounded_scores": check({"left": Score(.96, .01), "right": Score(.64, .01)}),
        "inconsistent_score": check({"left": Score(1.5)}),
        "stochastic_misspecification": {"true_values": stochastic_means, "assumed_model": stochastic_audit},
    }
