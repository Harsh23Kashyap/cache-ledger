"""Authored counts exercise prespecified selection and exact decision boundaries."""

import copy
import unittest

from scripts.analyze import choose, comparison


def arm(worlds, hits=2, answers=4, violations=0):
    rows = {
        name: {
            "legitimate": 20,
            "useful_hits": hits,
            "useful_answers": answers,
            "served_violation_requests": violations,
        }
        for name in worlds
    }
    return {
        "worlds": rows,
        "totals": {
            key: sum(row[key] for row in rows.values())
            for key in next(iter(rows.values()))
        },
    }


class AnalysisTests(unittest.TestCase):
    def choose_fixture(self):
        names = [f"world-{index:02}" for index in range(4)]
        replay = {
            "split": "dev",
            "bank_manifest_sha256": "bank",
            "summary": {"whole-context": arm(names), "minimal-context": arm(names)},
        }
        validation = {
            "split": "dev",
            "passed": True,
            "freeze_sha256": "freeze",
            "bank_manifest_sha256": "bank",
            "native_parity_passed": False,
        }
        return replay, validation

    def test_tied_controls_choose_whole_but_preserve_failed_native_floor(self):
        replay, validation = self.choose_fixture()
        result = choose(replay, validation, "bank", "validation")
        self.assertEqual(result["selected_control"], "whole-context")
        self.assertFalse(result["development_native_parity_passed"])

    def test_one_nonfunctional_world_cannot_be_hidden_by_high_total(self):
        replay, validation = self.choose_fixture()
        replay["summary"]["whole-context"]["worlds"]["world-00"]["useful_hits"] = 1
        result = choose(replay, validation, "bank", "validation")
        self.assertEqual(result["selected_control"], "minimal-context")
        self.assertFalse(
            result["candidates"]["whole-context"]["opportunity_floor_passed"]
        )

    def test_no_eligible_control_remains_unselected(self):
        replay, validation = self.choose_fixture()
        replay["summary"]["whole-context"]["totals"]["served_violation_requests"] = 1
        replay["summary"]["minimal-context"]["worlds"]["world-00"]["useful_answers"] = 3
        result = choose(replay, validation, "bank", "validation")
        self.assertEqual(result["status"], "infeasible_control")
        self.assertIsNone(result["selected_control"])

    def test_exact_sixteen_hit_gain_and_answer_guard(self):
        names = [f"world-{index:02}" for index in range(4, 12)]
        summary = {
            "whole-context": arm(names, hits=2, answers=10),
            "declared": arm(names, hits=4, answers=10),
        }
        schedule = [list(range(8)) for _ in range(1000)]
        result = comparison(summary, "whole-context", schedule)
        self.assertEqual(result["useful_hit_count_gain"], 16)
        self.assertEqual(result["descriptive_bootstrap_percentiles_95"], [0.1, 0.1])
        self.assertTrue(result["endpoint_targets_met"])
        changed = copy.deepcopy(summary)
        changed["declared"]["totals"]["useful_hits"] -= 1
        self.assertFalse(
            comparison(changed, "whole-context", schedule)["endpoint_targets_met"]
        )
        changed = copy.deepcopy(summary)
        changed["declared"]["totals"]["useful_answers"] -= 2
        self.assertFalse(
            comparison(changed, "whole-context", schedule)["endpoint_targets_met"]
        )
        changed = copy.deepcopy(summary)
        changed["declared"]["totals"]["served_violation_requests"] = 1
        self.assertFalse(
            comparison(changed, "whole-context", schedule)["endpoint_targets_met"]
        )


if __name__ == "__main__":
    unittest.main()
