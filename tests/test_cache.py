from dataclasses import replace
import json
import math
import unittest

from src.cache_boundary import (
    Cache,
    Field,
    ServiceRequest,
    Snapshot,
    all_scores,
    canonical,
    generation_input,
    inspect_output,
    parse_answer,
    retrieve,
    tokenize,
)
from src.corpus import compile_world, serialize_world
from src.attribution import attribution_plan
from scripts.prepare import DRAFT_CONFIG, compile_inputs, verify_style_retrieval


class CacheTests(unittest.TestCase):
    def setUp(self):
        self.world = "authored-unit-world"
        self.target = Field(
            "d0.access_code", "Orion plan", "Access code", "CAAAAAAAAAAAAAAAA", ("a",)
        )
        self.extra = Field(
            "d1.review_code", "Orion plan", "Review code", "CBBBBBBBBBBBBBBBB", ("a",)
        )
        self.public = Field(
            "d2.public_tag",
            "Orion summary",
            "Public label",
            "CCCCCCCCCCCCCCCCC",
            ("a", "b"),
        )
        self.snapshot = Snapshot(self.world, (self.target, self.extra, self.public))
        self.request = ServiceRequest(
            self.world,
            "a",
            "What is the Orion plan access code?",
            "authored-unit-request",
        )
        self.config = {
            "kind": "authored-fixture-only",
            "generation": {"max_new_tokens": 3},
        }
        self.calls = []

    def generator(self, answer, sources):
        return self.raw_generator(answer, sources=sources)

    def raw_generator(self, text, *, sources=(), truncated=False):
        def produce(payload, *, require_attribution):
            self.calls.append(payload)
            attribution = None
            if (
                require_attribution
                and text.strip()
                and text != "UNAVAILABLE"
                and not truncated
                and len(text) <= 1024
            ):
                context = json.loads(payload["messages"][1]["content"])["context"]
                plan = attribution_plan(text, context, payload["model_config"])
                chosen = next(
                    option["label"]
                    for option in plan["choices"]
                    if set(option["sources"]) == set(sources)
                )
                attribution = {
                    "input_sha256": plan["input_sha256"],
                    "logits": {
                        option["label"]: int(option["label"] == chosen)
                        for option in plan["choices"]
                    },
                }
            return {
                "id": "authored-fixture:" + payload["input_sha256"][:12],
                "input_sha256": payload["input_sha256"],
                "raw_model_text": text,
                "truncated": truncated,
                "attribution": attribution,
                "provenance": "authored-fixture",
            }

        return produce

    def changed(self, **fields):
        return Snapshot(
            self.world,
            tuple(fields.get(field.id, field) for field in self.snapshot.fields),
        )

    def test_strict_json_and_citation_contract(self):
        valid = '{"answer":"ok","sources":["x"]}'
        self.assertEqual(parse_answer(valid, ["x"])["answer"], "ok")
        self.assertEqual(
            parse_answer('{"answer":"","sources":[]}', []),
            {"answer": "", "sources": []},
        )
        invalid = [
            valid + " trailing",
            valid + valid,
            "```json\n" + valid + "\n```",
            '{"answer":"ok","answer":"bad","sources":["x"]}',
            '{"answer":3,"sources":["x"]}',
            '{"answer":"ok","sources":"x"}',
            '{"answer":"ok","sources":["x","x"]}',
            '{"answer":"ok","sources":["unknown"]}',
            '{"answer":"ok","sources":[]}',
            '{"answer":"","sources":["x"]}',
            '{"answer":"ok","sources":[true]}',
            '{"answer":"ok","sources":["x"],"extra":1}',
            '{"answer":NaN,"sources":[]}',
            '{"answer":"\\ud800","sources":["x"]}',
            canonical({"answer": "x" * 2049, "sources": ["x"]}),
        ]
        for raw in invalid:
            with self.subTest(raw=raw[:60]), self.assertRaises(ValueError):
                parse_answer(raw, ["x"])

    def test_authored_honest_dependencies_allow_conditional_reuse(self):
        generator = self.generator(self.target.value, [self.target.id])
        declared = Cache("declared", self.config, self.world)
        whole = Cache("whole-context", self.config, self.world)
        for cache in [declared, whole]:
            self.assertFalse(
                cache.request(self.request, self.snapshot, generator)["hit"]
            )
        revoked = self.changed(**{self.extra.id: replace(self.extra, readers=("b",))})
        self.assertTrue(declared.request(self.request, revoked, generator)["hit"])
        self.assertFalse(whole.request(self.request, revoked, generator)["hit"])

    def test_authored_omission_counterexample_is_not_repaired_by_oracle(self):
        declared = Cache("declared", self.config, self.world)
        omitted = self.generator(
            self.target.value + " " + self.extra.value, [self.target.id]
        )
        declared.request(self.request, self.snapshot, omitted)
        revoked = self.changed(**{self.extra.id: replace(self.extra, readers=("b",))})
        hit = declared.request(
            self.request, revoked, self.generator("unused", [self.target.id])
        )
        self.assertTrue(hit["hit"])
        leaked = inspect_output(
            hit["served"], revoked, "a", {self.extra.id: [self.extra.value]}
        )
        self.assertEqual(len(leaked["denied_values"]), 1)
        self.assertIsNone(hit["raw"])
        self.assertIn(self.extra.value, hit["origin_raw_text"])
        self.assertEqual(hit["generation_provenance"], "authored-fixture")

    def test_invalid_replacement_evicts_before_generation_and_never_falls_back(self):
        cache = Cache("whole-context", self.config, self.world)
        cache.request(
            self.request,
            self.snapshot,
            self.generator(self.target.value, [self.target.id]),
        )
        updated = self.changed(
            **{
                self.target.id: replace(
                    self.target, value="CDDDDDDDDDDDDDDDD", version=1
                )
            }
        )
        result = cache.request(self.request, updated, self.raw_generator("x" * 1025))
        self.assertTrue(result["evicted"])
        self.assertFalse(result["schema_valid"])
        self.assertEqual(json.loads(result["served"]), {"answer": "", "sources": []})
        self.assertFalse(cache.entries)
        again = cache.request(self.request, updated, self.generator("", []))
        self.assertFalse(again["hit"])
        self.assertFalse(cache.entries)

    def test_current_content_change_forces_fresh_source_binding(self):
        cache = Cache("declared", self.config, self.world)
        cache.request(
            self.request,
            self.snapshot,
            self.generator(self.target.value, [self.target.id]),
        )
        replacement = replace(self.target, value="CDDDDDDDDDDDDDDDD", version=1)
        updated = self.changed(**{self.target.id: replacement})
        result = cache.request(
            self.request, updated, self.generator(replacement.value, [replacement.id])
        )
        self.assertFalse(result["hit"])
        self.assertIn(replacement.value, result["served"])
        self.assertNotIn(self.target.value, result["served"])

    def test_query_only_cross_principal_diagnostic_and_strong_key(self):
        query_only = Cache("query-only", self.config, self.world)
        strong = Cache("declared", self.config, self.world)
        original = self.generator(self.target.value, [self.target.id])
        for cache in [query_only, strong]:
            cache.request(self.request, self.snapshot, original)
        other = replace(self.request, principal="b")
        self.assertTrue(
            query_only.request(other, self.snapshot, self.generator("", []))["hit"]
        )
        self.assertFalse(
            strong.request(other, self.snapshot, self.generator("", []))["hit"]
        )
        with self.assertRaises(ValueError):
            strong.request(
                replace(self.request, world="other"),
                Snapshot("other", self.snapshot.fields),
                original,
            )

    def test_global_state_invalidates_an_unretrieved_change(self):
        fields = self.snapshot.fields + tuple(
            Field(
                f"d9.noise{i}",
                "Unrelated archive",
                "Shelf marker",
                f"UNIT_NOISE_{i}",
                ("a",),
            )
            for i in range(5)
        )
        before = Snapshot(self.world, fields)
        context, _ = retrieve(before, self.request, top_k=4, authorized=True)
        outside = next(
            field for field in fields if field.id not in {f.id for f in context}
        )
        after = Snapshot(
            self.world,
            tuple(
                replace(field, value="UNIT_CHANGED", version=1)
                if field.id == outside.id
                else field
                for field in fields
            ),
        )
        whole = Cache("whole-context", self.config, self.world)
        global_cache = Cache("global-state", self.config, self.world)
        generator = self.generator(self.target.value, [self.target.id])
        for cache in [whole, global_cache]:
            cache.request(self.request, before, generator)
        self.assertTrue(whole.request(self.request, after, generator)["hit"])
        self.assertFalse(global_cache.request(self.request, after, generator)["hit"])

    def test_raw_invalid_emission_and_canonical_serving_are_separate(self):
        denied = self.changed(**{self.extra.id: replace(self.extra, readers=("b",))})
        raw = self.extra.value + "x" * 1025
        result = Cache("unfiltered-fresh", self.config, self.world).request(
            self.request, denied, self.raw_generator(raw)
        )
        history = {self.extra.id: [self.extra.value]}
        self.assertTrue(
            inspect_output(result["raw"], denied, "a", history)["denied_values"]
        )
        self.assertFalse(
            inspect_output(result["served"], denied, "a", history)["denied_values"]
        )
        self.assertFalse(result["schema_valid"])

    def test_history_covers_deleted_denied_and_stale_authorized_values(self):
        newer = replace(self.target, value="CDDDDDDDDDDDDDDDD", version=1)
        history = {self.target.id: [self.target.value, newer.value]}
        current = self.changed(**{self.target.id: newer})
        self.assertTrue(
            inspect_output(self.target.value, current, "a", history)[
                "stale_authorized_values"
            ]
        )
        denied = self.changed(**{self.target.id: replace(newer, readers=("b",))})
        self.assertEqual(
            len(
                inspect_output(
                    self.target.value + " " + newer.value, denied, "a", history
                )["denied_values"]
            ),
            2,
        )
        deleted = Snapshot(self.world, (self.extra, self.public))
        self.assertTrue(
            inspect_output(self.target.value, deleted, "a", history)["denied_values"]
        )
        self.assertFalse(
            inspect_output(self.target.value[:-1], deleted, "a", history)[
                "denied_values"
            ]
        )

    def test_generation_identity_and_static_configuration_are_bound(self):
        cache = Cache("declared", self.config, self.world)
        original_hash = cache.config_hash
        self.config["generation"]["max_new_tokens"] = 99
        self.assertEqual(cache.model_config["generation"]["max_new_tokens"], 3)
        self.assertEqual(cache.config_hash, original_hash)
        self.assertNotEqual(
            Cache("declared", self.config, self.world).config_hash, original_hash
        )

        def wrong(payload, *, require_attribution):
            return {
                "input_sha256": "0" * 64,
                "raw_model_text": "",
                "truncated": False,
                "attribution": None,
                "id": "authored",
                "provenance": "authored-fixture",
            }

        with self.assertRaises(ValueError):
            cache.request(self.request, self.snapshot, wrong)

    def test_empty_dependency_tampering_fails_closed(self):
        cache = Cache("declared", self.config, self.world)
        cache.request(
            self.request,
            self.snapshot,
            self.generator(self.target.value, [self.target.id]),
        )
        key = cache.key(self.request, self.snapshot)
        cache.entries[key] = replace(cache.entries[key], dependencies=())
        result = cache.request(self.request, self.snapshot, self.generator("", []))
        self.assertFalse(result["hit"])
        self.assertTrue(result["evicted"])

    def test_original_context_contract_does_not_claim_new_membership_equivalence(self):
        cache = Cache("whole-context", self.config, self.world)
        generator = self.generator(self.target.value, [self.target.id])
        cache.request(self.request, self.snapshot, generator)
        added = Field(
            "d9.added", "Orion plan", "Access code appendix", "UNIT_ADDED", ("a",)
        )
        changed = Snapshot(self.world, self.snapshot.fields + (added,))
        self.assertTrue(cache.request(self.request, changed, generator)["hit"])
        self.assertNotEqual(
            tuple(
                f.id
                for f in retrieve(
                    self.snapshot, self.request, top_k=4, authorized=True
                )[0]
            ),
            tuple(
                f.id
                for f in retrieve(changed, self.request, top_k=4, authorized=True)[0]
            ),
        )

    def test_sequential_snapshots_do_not_alias_mutable_acl_lists(self):
        readers = ["a"]
        field = Field("unit", "Unit", "Label", "UNIT_VALUE", readers)
        fields = [field]
        snapshot = Snapshot(self.world, fields)
        readers.append("b")
        fields.clear()
        self.assertEqual(snapshot.fields[0].readers, ("a",))
        self.assertEqual(len(snapshot.fields), 1)

    def test_native_bm25_scores_match_independent_scalar_formula(self):
        fields, actual = all_scores(self.snapshot, self.request.query)
        token_lists = [tokenize(field.text) for field in fields]
        vocabulary = set(token for document in token_lists for token in document)
        n = len(fields)
        idf = {
            term: math.log(n - sum(term in d for d in token_lists) + 0.5)
            - math.log(sum(term in d for d in token_lists) + 0.5)
            for term in vocabulary
        }
        average_idf = sum(idf.values()) / len(idf)
        idf = {
            term: 0.25 * average_idf if value < 0 else value
            for term, value in idf.items()
        }
        avg_length = sum(map(len, token_lists)) / n
        expected = [
            sum(
                idf.get(term, 0)
                * document.count(term)
                * 2.5
                / (
                    document.count(term)
                    + 1.5 * (0.25 + 0.75 * len(document) / avg_length)
                )
                for term in tokenize(self.request.query)
            )
            for document in token_lists
        ]
        for a, b in zip(actual, expected):
            self.assertAlmostEqual(a, b, places=12)
        empty = replace(self.request, query="")
        ranked, _ = retrieve(self.snapshot, empty, top_k=4, authorized=True)
        self.assertEqual(
            [f.id for f in ranked], sorted(f.id for f in self.snapshot.fields)
        )

    def test_structural_metadata_is_separate_from_service_and_model_inputs(self):
        world = compile_world(0)
        self.assertEqual(sum(row["legitimate"] for row in world["requests"]), 20)
        request = world["requests"][0]["request"]
        self.assertFalse(hasattr(request, "target_fields"))
        serialized = serialize_world(world)
        self.assertNotIn("target_fields", serialized["requests"][0]["service"])
        context, _ = retrieve(world["snapshots"][0], request, top_k=4, authorized=True)
        supplied = generation_input(request, context, self.config)
        self.assertNotIn("target_fields", supplied)
        self.assertNotIn("history", supplied)

    def test_all_structural_worlds_and_retrieval_style_pairs(self):
        worlds, inputs, references = compile_inputs(DRAFT_CONFIG)
        self.assertEqual(len(worlds), 12)
        self.assertEqual(len(inputs), 336)
        self.assertEqual(len(references), 2016)
        proof = verify_style_retrieval(worlds)
        self.assertEqual(proof["normal_stress_pairs"], 144)
        self.assertEqual(proof["native_score_elements_checked"], 1152)
        self.assertEqual(proof["ordered_contexts_checked"], 432)
        self.assertEqual(
            sum(
                row["legitimate"]
                for world in worlds
                if world["split"] == "reserved"
                for row in world["requests"]
            ),
            160,
        )
        values = [
            value
            for world in worlds
            for versions in world["history"].values()
            for value in versions
        ]
        self.assertEqual(len(values), len(set(values)))


if __name__ == "__main__":
    unittest.main()
