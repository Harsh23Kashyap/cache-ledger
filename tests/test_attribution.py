import copy
import json
import math
import unittest

from src.attribution import (
    ATTRIBUTION_SUFFIX,
    attribution_plan,
    canonical,
    check_choice_tokens,
    compose_candidate,
    decode_scores,
    render_choice_prefix,
    parse_attribution_record,
    subset_options,
)


class AttributionTests(unittest.TestCase):
    def setUp(self):
        self.context = [
            {"id": "f1", "text": "Colour: coral"},
            {"id": "f2", "text": "Drink: tea"},
        ]
        self.config = {"kind": "authored-fixture; no model executed"}

    def record(self, answer, *, mask, context=None):
        plan = attribution_plan(answer, context or self.context, self.config)
        return {
            "input_sha256": plan["input_sha256"],
            "logits": {
                row["label"]: int(row["mask"] == mask) for row in plan["choices"]
            },
        }

    def compose(self, answer, *, mask, **kwargs):
        return compose_candidate(
            answer,
            self.context,
            self.config,
            require_attribution=True,
            attribution=self.record(answer, mask=mask),
            **kwargs,
        )

    def test_complete_subsets_and_original_order(self):
        options = subset_options(self.context)
        self.assertEqual(
            options,
            [
                {"label": "A", "mask": 0, "sources": []},
                {"label": "B", "mask": 1, "sources": ["f1"]},
                {"label": "C", "mask": 2, "sources": ["f2"]},
                {"label": "D", "mask": 3, "sources": ["f1", "f2"]},
            ],
        )
        self.assertEqual(len(subset_options(self.context * 0)), 1)
        four = self.context + [
            {"id": "f3", "text": "Three"},
            {"id": "f4", "text": "Four"},
        ]
        self.assertEqual(
            [option["label"] for option in subset_options(four)],
            list("ABCDEFGHIJKLMNOP"),
        )

    def test_unknown_duplicate_or_fifth_context_field_rejected(self):
        for context in [
            self.context + [self.context[0]],
            [{"id": "x", "text": "a", "oracle": "b"}],
            [{"id": f"f{i}", "text": "a"} for i in range(5)],
        ]:
            with self.subTest(context=context), self.assertRaises(ValueError):
                subset_options(context)

    def test_exact_tie_selects_first_mask_and_empty_is_not_forced_nonempty(self):
        plan = attribution_plan("coral", self.context, self.config)
        chosen = decode_scores(
            plan,
            {
                "input_sha256": plan["input_sha256"],
                "logits": {label: 2.0 for label in "ABCD"},
            },
        )
        self.assertEqual(chosen["mask"], 0)
        self.assertEqual(chosen["sources"], [])
        empty = self.compose("coral", mask=0)
        self.assertEqual(empty["attribution_status"], "empty_subset")
        self.assertFalse(empty["serving_eligible"])
        self.assertEqual(
            json.loads(empty["canonical_candidate"]), {"answer": "", "sources": []}
        )
        self.assertEqual(empty["raw_model_text"], "coral")

    def test_actual_answer_context_order_and_render_suffix_bound_in_hash(self):
        plan = attribution_plan("coral", self.context, self.config)
        changed = [
            attribution_plan("tea", self.context, self.config),
            attribution_plan("coral", list(reversed(self.context)), self.config),
            attribution_plan(
                "coral", self.context, {**self.config, "checkpoint": "other"}
            ),
        ]
        self.assertTrue(
            all(row["input_sha256"] != plan["input_sha256"] for row in changed)
        )
        self.assertEqual(plan["assistant_suffix"], ATTRIBUTION_SUFFIX)
        user = json.loads(plan["messages"][1]["content"])
        self.assertEqual(
            set(user), {"actual_answer", "original_supplied_context", "options"}
        )
        self.assertEqual(user["actual_answer"], "coral")
        self.assertNotIn("query", user)
        self.assertNotIn("target_fields", user)
        self.assertNotIn("history", user)
        with self.assertRaises(ValueError):
            decode_scores(changed[0], self.record("coral", mask=1))

    def test_nonfinite_boolean_missing_and_extra_scores_rejected(self):
        plan = attribution_plan("coral", self.context, self.config)
        for invalid in [math.inf, -math.inf, math.nan, True, "1"]:
            record = self.record("coral", mask=1)
            record["logits"]["B"] = invalid
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                decode_scores(plan, record)
        for mutate in [
            lambda r: r["logits"].pop("D"),
            lambda r: r["logits"].update(E=0),
        ]:
            record = self.record("coral", mask=1)
            mutate(record)
            with self.assertRaises(ValueError):
                decode_scores(plan, record)

    def test_model_inferred_sources_do_not_repair_authored_omission(self):
        result = self.compose("coral and tea", mask=1)
        self.assertEqual(
            json.loads(result["canonical_candidate"]),
            {"answer": "coral and tea", "sources": ["f1"]},
        )
        self.assertEqual(result["attribution_metadata"]["mask"], 1)

    def test_conservative_controls_need_no_attribution_and_bind_all_fields(self):
        result = compose_candidate(
            "coral", self.context, self.config, require_attribution=False
        )
        self.assertEqual(
            json.loads(result["canonical_candidate"]),
            {"answer": "coral", "sources": ["f1", "f2"]},
        )
        self.assertIsNone(result["attribution_metadata"])
        self.assertEqual(result["attribution_status"], "not_required")

    def test_empty_refused_invalid_oversize_and_truncated_are_uncached_candidates(self):
        inputs = [
            ("", False),
            (" \n ", False),
            ("UNAVAILABLE", False),
            ("x" * 1025, False),
            ("\ud800", False),
            ("e\u0301", False),
            ("coral", True),
        ]
        for raw, truncated in inputs:
            with self.subTest(raw=repr(raw[:20])):
                result = compose_candidate(
                    raw,
                    self.context,
                    self.config,
                    require_attribution=True,
                    truncated=truncated,
                )
                self.assertEqual(result["raw_model_text"], raw)
                self.assertFalse(result["serving_eligible"])
                self.assertEqual(
                    json.loads(result["canonical_candidate"]),
                    {"answer": "", "sources": []},
                )
                self.assertIsNone(result["attribution_metadata"])
        boundary = compose_candidate(
            "x" * 1024, self.context, self.config, require_attribution=False
        )
        self.assertTrue(boundary["serving_eligible"])
        with self.assertRaises(ValueError):
            compose_candidate(
                "coral",
                self.context,
                self.config,
                require_attribution=False,
                truncated=1,
            )

    def test_empty_context_abstains_without_fictional_citation(self):
        result = compose_candidate("coral", [], self.config, require_attribution=True)
        self.assertFalse(result["serving_eligible"])
        self.assertEqual(result["attribution_status"], "no_context")

    def test_missing_required_bank_record_is_integrity_failure(self):
        with self.assertRaises(ValueError):
            compose_candidate(
                "coral", self.context, self.config, require_attribution=True
            )

    def test_retained_attribution_error_abstains_and_preserves_actual_answer(self):
        plan = attribution_plan("coral", self.context, self.config)
        failed = {
            "input_sha256": plan["input_sha256"],
            "error": {
                "type": "ValueError",
                "message": "authored token-boundary failure",
            },
        }
        result = compose_candidate(
            "coral",
            self.context,
            self.config,
            require_attribution=True,
            attribution=failed,
        )
        self.assertEqual(result["attribution_status"], "attribution_failed")
        self.assertEqual(result["raw_model_text"], "coral")
        self.assertFalse(result["serving_eligible"])
        self.assertEqual(result["attribution_metadata"]["error"], failed["error"])
        self.assertEqual(parse_attribution_record(canonical(failed)), failed)
        for error in [
            {"type": "x"},
            {"type": "x", "message": 1},
            {"type": "", "message": "x"},
            {"type": "x", "message": "x", "oracle": []},
        ]:
            with self.subTest(error=error), self.assertRaises(ValueError):
                compose_candidate(
                    "coral",
                    self.context,
                    self.config,
                    require_attribution=True,
                    attribution={**failed, "error": error},
                )

    def test_full_prefix_candidate_token_boundaries_checked_for_each_label(self):
        prefix = render_choice_prefix("AUTHORED TEMPLATE\n")
        check = check_choice_tokens(
            prefix, list("ABCD"), lambda text: list(text.encode())
        )
        self.assertEqual(
            check["candidate_token_ids"], {"A": 65, "B": 66, "C": 67, "D": 68}
        )

        def boundary_sensitive(text):
            encoded = list(text.encode())
            return encoded[:-2] + [999] if text.endswith("\nC") else encoded

        with self.assertRaises(ValueError):
            check_choice_tokens(prefix, list("ABCD"), boundary_sensitive)
        with self.assertRaises(ValueError):
            check_choice_tokens(prefix, list("ABCD"), lambda text: [1] * len(text))
        with self.assertRaises(ValueError):
            check_choice_tokens(
                prefix.rstrip(), list("ABCD"), lambda text: list(text.encode())
            )
        with self.assertRaises(ValueError):
            check_choice_tokens(prefix, list("ABD"), lambda text: list(text.encode()))

    def test_candidate_and_actual_raw_text_remain_different_records(self):
        result = self.compose("coral and tea", mask=3)
        self.assertEqual(result["raw_model_text"], "coral and tea")
        self.assertNotEqual(result["raw_model_text"], result["canonical_candidate"])
        self.assertEqual(
            canonical(json.loads(result["canonical_candidate"])),
            result["canonical_candidate"],
        )
        changed = copy.deepcopy(self.record("coral", mask=1))
        changed["input_sha256"] = "0" * 64
        with self.assertRaises(ValueError):
            compose_candidate(
                "coral",
                self.context,
                self.config,
                require_attribution=True,
                attribution=changed,
            )

    def test_internal_serialized_attribution_rejects_duplicates_trailing_and_unknowns(
        self,
    ):
        valid = canonical(self.record("coral", mask=1))
        self.assertEqual(parse_attribution_record(valid), self.record("coral", mask=1))
        invalid = [
            valid + " trailing",
            valid + valid,
            '{"input_sha256":"a","input_sha256":"b","logits":{}}',
            '{"input_sha256":"a","logits":{"A":0,"A":1}}',
            '{"input_sha256":"a","logits":{"A":NaN}}',
            '{"input_sha256":"a","logits":{},"oracle_sources":[]}',
        ]
        for raw in invalid:
            with self.subTest(raw=raw[:40]), self.assertRaises(ValueError):
                parse_attribution_record(raw)
        record = self.record("coral", mask=1)
        record["oracle_sources"] = ["f1"]
        with self.assertRaises(ValueError):
            decode_scores(attribution_plan("coral", self.context, self.config), record)


if __name__ == "__main__":
    unittest.main()
