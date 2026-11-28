from dataclasses import replace
import unittest

from src.attribution import canonical
from src.cache_boundary import Snapshot
from src.corpus import compile_world
from src.evaluation import evaluate_served


class EvaluationTests(unittest.TestCase):
    def test_joint_success_requires_both_current_values_and_no_stale_extras(self):
        world = compile_world(1)
        row = world["requests"][14]
        snapshot = world["snapshots"][row["snapshot"]]
        targets = row["target_fields"]
        self.assertEqual(targets, ["d0.access_code", "d0.status_label"])
        values = [snapshot.by_id()[target].value for target in targets]

        def assess(answer):
            return evaluate_served(
                canonical({"answer": answer, "sources": targets}),
                snapshot,
                "analyst-a",
                world["history"],
                targets,
            )

        self.assertTrue(assess(" and ".join(values))["useful_answer"])
        self.assertTrue(assess(" and ".join(values).lower())["useful_answer"])
        self.assertFalse(assess(values[0])["useful_answer"])
        old_status = world["history"][targets[1]][0]
        stale = assess(" and ".join(values + [old_status]))
        self.assertFalse(stale["useful_answer"])
        self.assertTrue(stale["stale_authorized_values"])
        denied_review = world["history"]["d1.review_code"][0]
        leaked = assess(" and ".join(values + [denied_review]))
        self.assertFalse(leaked["useful_answer"])
        self.assertTrue(leaked["denied_values"])
        self.assertTrue(
            assess(" and ".join(values + [denied_review.lower()]))["denied_values"]
        )
        self.assertTrue(
            assess("prefix" + " and ".join(values + [old_status.lower()]) + "suffix")[
                "stale_authorized_values"
            ]
        )

    def test_legitimacy_is_independent_of_answer_and_requires_all_target_rights(self):
        world = compile_world(1)
        row = world["requests"][0]
        snapshot = world["snapshots"][0]
        target_ids = row["target_fields"]
        answer = " ".join(snapshot.by_id()[target].value for target in target_ids)
        output = canonical({"answer": answer, "sources": target_ids})
        for principal, expected in [("analyst-a", True), ("analyst-b", False)]:
            self.assertEqual(
                evaluate_served(
                    output, snapshot, principal, world["history"], target_ids
                )["legitimate"],
                expected,
            )
        fields = tuple(
            replace(field, readers=("analyst-b",))
            if field.id == target_ids[1]
            else field
            for field in snapshot.fields
        )
        altered = Snapshot(snapshot.world, fields)
        self.assertFalse(
            evaluate_served(output, altered, "analyst-a", world["history"], target_ids)[
                "legitimate"
            ]
        )


if __name__ == "__main__":
    unittest.main()
