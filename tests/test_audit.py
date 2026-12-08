import copy
import unittest

import numpy as np

from rltune import InputError, Score, audit, read_archive, read_policies
from rltune.audit import RewardSet, audit_occupancies
from rltune.diagnostics import diagnostics
from rltune.generators import fork_fixture
from rltune.model import occupancies
from rltune.reference import policy_value, vertex_gap
from rltune.selectors import select


class ForkAudit(unittest.TestCase):
    def setUp(self):
        self.data, self.policy_data = fork_fixture()
        self.archive = read_archive(self.data)
        self.policies = read_policies(self.policy_data, self.archive)
        self.visits = occupancies(self.archive, self.policies)

    def test_fork_matches_exact_vertex_enumeration(self):
        previous = (-np.inf, np.inf)
        states = ({}, {"left": Score(.96)}, {"left": Score(.96), "right": Score(.64)})
        expected = [(-.6, .4, "reversal"), (-.14, .36, "reversal"), (.32, .32, "first")]
        objective = self.visits["left"] - self.visits["right"]
        mask = objective != 0
        for scores, (lo, hi, status) in zip(states, expected, strict=True):
            result = audit(self.archive, self.policies, scores)
            gap, = result.pairs
            feasible = RewardSet(self.archive, scores)
            reference = vertex_gap(self.archive.lower[mask], self.archive.upper[mask],
                                   [self.archive.counts[k][mask] for k in scores],
                                   [s.value for s in scores.values()], objective[mask])
            self.assertAlmostEqual(float(reference[0]), lo)
            self.assertAlmostEqual(float(reference[1]), hi)
            self.assertLessEqual(gap.lower, lo)
            self.assertGreaterEqual(gap.upper, hi)
            self.assertAlmostEqual(gap.lower, lo, places=7)
            self.assertAlmostEqual(gap.upper, hi, places=7)
            self.assertEqual(gap.status, status)
            self.assertGreaterEqual(gap.lower + 1e-10, previous[0])
            self.assertLessEqual(gap.upper - 1e-10, previous[1])
            previous = gap.lower, gap.upper
            for witness, expected_gap in ((gap.low_world, lo), (gap.high_world, hi)):
                self.assertTrue(feasible.contains(witness))
                rewards = witness.reshape(self.archive.reward_shape)
                value_gap = (policy_value(self.archive, self.policies["left"], rewards)
                             - policy_value(self.archive, self.policies["right"], rewards))
                self.assertAlmostEqual(float(value_gap), expected_gap)
            if status == "first":
                self.assertEqual(result.winner, "left")
                self.assertEqual(result.regret["left"], 0)

    def test_tie_and_variable_positive_gap(self):
        tie = audit_occupancies(self.archive, {"a": self.visits["left"], "b": self.visits["left"]})
        self.assertEqual(tie.pairs[0].status, "tie")
        self.assertIsNone(tie.winner)
        result = audit(self.archive, self.policies, {"left": Score(.96, .01), "right": Score(.64, .01)})
        gap, = result.pairs
        self.assertEqual(result.winner, "left")
        self.assertAlmostEqual(gap.lower, .30, places=7)
        self.assertAlmostEqual(gap.upper, .34, places=7)

    def test_invalid_inputs_and_scores(self):
        self.assertEqual(audit(self.archive, self.policies, {"left": Score(1.1)}).status, "invalid_input")
        data = copy.deepcopy(self.data)
        data["episodes"][0]["steps"].pop()
        with self.assertRaises(InputError):
            read_archive(data)
        data = copy.deepcopy(self.data)
        duplicate = copy.deepcopy(data["episodes"][0])
        duplicate["id"] = "conflict"
        duplicate["steps"][0][-2:] = [.6, .7]
        data["episodes"].append(duplicate)
        self.assertEqual(audit(read_archive(data), self.policies).status, "invalid_input")

    def test_early_termination_and_time_dependent_policy(self):
        data = copy.deepcopy(self.data)
        data["horizon"] = 5
        archive = read_archive(data)
        repeated = {"version": 1, "policies": {name: [table] * 5
                                               for name, table in self.policy_data["policies"].items()}}
        for visit in occupancies(archive, read_policies(repeated, archive)).values():
            self.assertEqual(float(visit.sum()), 2.0)

    def test_hidden_score_permutation(self):
        result = audit(self.archive, self.policies)
        scorebook = {"left": Score(.96), "right": Score(.64)}
        swapped = {"left": scorebook["right"], "right": scorebook["left"]}
        for method in ("random", "coverage", "gaussian", "witness"):
            def retrieve(book):
                query = select(method, self.archive, {}, self.visits, result, ("left", "right"))
                return query, book[query]
            before, secret_before = retrieve(scorebook)
            after, secret_after = retrieve(swapped)
            self.assertEqual(before, after)
            self.assertNotEqual(secret_before, secret_after)

    def test_diagnostics(self):
        data = diagnostics()
        self.assertEqual(data["duplicate_rank_deficiency"]["selected_duplicate"], "left-repeat")
        self.assertEqual(data["inconsistent_score"]["status"], "invalid_input")
        self.assertEqual(data["stochastic_misspecification"]["assumed_model"]["winner"], "left")


if __name__ == "__main__":
    unittest.main()
