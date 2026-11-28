import copy
import json
from pathlib import Path
import unittest

from scripts.check_structure import (
    check,
    check_bootstrap_plan,
    check_native_recheck_plan,
)


class StructuralCorruptionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        folder = Path(__file__).resolve().parents[1] / "inputs"
        cls.values = [
            json.loads((folder / name).read_text())
            for name in [
                "worlds.json",
                "generation-inputs.json",
                "input-references.json",
                "counts.json",
            ]
        ]

    def reject(self, mutate):
        values = copy.deepcopy(self.values)
        mutate(values)
        with self.assertRaises(AssertionError):
            check(*values)

    def test_clean_authored_structural_draft(self):
        self.assertTrue(check(*self.values)["passed"])

    def test_joint_target_and_legitimacy_corruption(self):
        self.reject(
            lambda v: v[0][1]["requests"][0].update(target_fields=["d0.access_code"])
        )
        self.reject(lambda v: v[0][1]["requests"][4].update(legitimate=True))

    def test_missing_or_reordered_policy_reference(self):
        self.reject(lambda v: v[2].pop())

        def swap(values):
            values[2][0], values[2][1] = values[2][1], values[2][0]

        self.reject(swap)

    def test_model_target_leak_input_hash_and_ranking_corruption(self):
        self.reject(
            lambda v: v[1][0]["messages"][1].update(
                content='{"target_fields":["d0.access_code"]}'
            )
        )
        self.reject(lambda v: v[1][0].update(input_sha256="0" * 64))
        self.reject(lambda v: v[2][0]["ranking"][0].update(score=999.0))

    def test_wrong_cost_and_primary_denominator(self):
        self.reject(lambda v: v[3].update(maximum_attribution_forwards=0))
        self.reject(lambda v: v[3].update(reserved_primary_denominator_per_arm=159))

    def test_native_recheck_hash_selection_and_tolerances_cannot_drift(self):
        folder = Path(__file__).resolve().parents[1] / "inputs"
        plan = json.loads((folder / "native-recheck-plan.json").read_text())
        keys = json.loads((folder / "attribution-answer-keys.json").read_text())
        check_native_recheck_plan(plan, keys)
        for mutate in [
            lambda p: p["answer_input_keys_by_split"]["dev"].reverse(),
            lambda p: p["answer_input_keys_by_split"]["reserved"].pop(),
            lambda p: p.update(candidate_logits_absolute_tolerance=0.1),
        ]:
            changed = copy.deepcopy(plan)
            mutate(changed)
            with self.assertRaises(AssertionError):
                check_native_recheck_plan(changed, keys)

    def test_bootstrap_full_schedule_seed_type_and_world_order(self):
        folder = Path(__file__).resolve().parents[1] / "inputs"
        plan = json.loads((folder / "bootstrap-plan.json").read_text())
        check_bootstrap_plan(plan)
        mutations = [
            lambda p: p["resampled_world_indices"].pop(),
            lambda p: p.update(seed=1),
            lambda p: p["resampled_world_indices"][0].__setitem__(0, True),
            lambda p: p["resampled_world_indices"][0].__setitem__(0, 8),
            lambda p: p["worlds"].reverse(),
        ]
        for mutate in mutations:
            changed = copy.deepcopy(plan)
            mutate(changed)
            with self.assertRaises(AssertionError):
                check_bootstrap_plan(changed)


if __name__ == "__main__":
    unittest.main()
