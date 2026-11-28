"""Exercise native-runner control flow with authored Python objects, not a model."""

from contextlib import nullcontext
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from scripts.generate_bank import NativeBackend
from src.attribution import attribution_plan


class Tensor:
    def __init__(self, values):
        self.values = values
        self.shape = (
            (len(values), len(values[0]))
            if values and isinstance(values[0], list)
            else (len(values),)
        )

    def __getitem__(self, index):
        return Tensor(self.values[index])

    def detach(self):
        return self

    def cpu(self):
        return self

    def tolist(self):
        return self.values


class Batch(dict):
    def to(self, device):
        return self


class Tokenizer:
    merge_label = False

    def apply_chat_template(self, messages, **kwargs):
        return "AUTHORED TEMPLATE\n"

    def encode(self, text, **kwargs):
        values = list(text.encode())
        return (
            values[:-2] + [777] if self.merge_label and text.endswith("\nB") else values
        )

    def __call__(self, text, **kwargs):
        return Batch(input_ids=Tensor([self.encode(text)]))

    def decode(self, tokens, *, skip_special_tokens, **kwargs):
        return "".join(
            {1000: "coral", 999: "" if skip_special_tokens else "<EOS>"}.get(token, "x")
            for token in tokens
        )


class Vector:
    def float(self):
        return self

    def cpu(self):
        return self

    def __getitem__(self, token):
        return 3.0 if token == 66 else 0.0


class Logits:
    def __getitem__(self, index):
        return Vector()


class Model:
    def __init__(self):
        self.tail = [1000, 999]
        self.fail_after_first = False
        self.forward_kwargs = []

    def register_forward_pre_hook(self, callback, **kwargs):
        self.before = callback
        return SimpleNamespace(remove=lambda: setattr(self, "before", None))

    def register_forward_hook(self, callback, **kwargs):
        self.after = callback
        return SimpleNamespace(remove=lambda: setattr(self, "after", None))

    def __call__(self, **kwargs):
        self.forward_kwargs.append(kwargs)
        self.before(self, (), kwargs)
        output = SimpleNamespace(logits=Logits())
        self.after(self, (), kwargs, output)
        return output

    def generate(self, **kwargs):
        prefix = kwargs["input_ids"][0].tolist()
        generated = prefix.copy()
        for index, token in enumerate(self.tail):
            self(
                input_ids=Tensor([prefix if index == 0 else [generated[-1]]]),
                past_key_values=None if index == 0 else object(),
            )
            generated.append(token)
            for callback in kwargs["stopping_criteria"]:
                callback(Tensor([generated]), None)
            if self.fail_after_first:
                raise ValueError("authored decoder failure after one emitted token")
        return SimpleNamespace(sequences=Tensor([generated]))


class NativeControlFlowTests(unittest.TestCase):
    def setUp(self):
        self.backend = NativeBackend({}, {})
        self.backend.tokenizer = Tokenizer()
        self.backend.model = Model()
        self.backend.torch = SimpleNamespace(
            inference_mode=nullcontext, mps=SimpleNamespace(synchronize=lambda: None)
        )
        self.backend.finite_check = lambda output: None
        self.backend.eos_ids = [999]
        self.backend.generation_config = {"scope": "authored mock"}
        self.backend.identity = {"provenance": "authored-mock-no-model"}
        self.row = {
            "messages": [
                {"role": "user", "content": "Unrelated authored colour fixture"}
            ],
            "model_config": {},
            "input_sha256": "1" * 64,
        }

    def answer(self):
        saved = []
        fake = SimpleNamespace(
            StoppingCriteria=type("AuthoredStoppingCriteria", (), {}),
            StoppingCriteriaList=list,
        )
        with patch.dict(sys.modules, {"transformers": fake}):
            record = self.backend.answer(
                self.row, lambda value: saved.append(dict(value))
            )
        return record, saved

    def test_eos_tokens_raw_specials_and_cached_forward_counts(self):
        record, saved = self.answer()
        self.assertEqual(record["generated_token_ids"], [1000, 999])
        self.assertEqual(record["raw_model_text"], "coral")
        self.assertEqual(record["raw_model_text_with_special_tokens"], "coral<EOS>")
        self.assertEqual(record["stop_reason"], "eos")
        self.assertFalse(record["truncated"])
        self.assertEqual(record["answer_generation_calls"], 1)
        self.assertEqual(record["transformer_forward_calls"], 2)
        self.assertEqual(
            record["transformer_forward_input_tokens"], record["prompt_tokens"] + 1
        )
        self.assertEqual([row["status"] for row in saved], ["started", "complete"])

    def test_generation_limit_and_decoder_error_retain_emitted_tokens(self):
        self.backend.model.tail = [1000] * 256
        record, _ = self.answer()
        self.assertTrue(record["truncated"])
        self.assertEqual(record["stop_reason"], "max_new_tokens")
        self.backend.model.tail = [1000, 999]
        self.backend.model.fail_after_first = True
        failed, saved = self.answer()
        self.assertEqual(failed["status"], "failed")
        self.assertEqual(failed["generated_token_ids"], [1000])
        self.assertEqual(failed["raw_model_text"], "coral")
        self.assertTrue(failed["truncated"])
        self.assertEqual(saved[-1]["error"]["type"], "ValueError")

    def test_attribution_is_one_direct_forward_and_actual_prefix_checked(self):
        plan = attribution_plan("coral", [{"id": "f1", "text": "Colour: coral"}], {})
        saved = []
        record = self.backend.attribution(
            plan, "1" * 64, lambda value: saved.append(dict(value))
        )
        self.assertEqual(record["status"], "complete")
        self.assertEqual(record["selected"]["sources"], ["f1"])
        self.assertEqual(record["attribution_forwards"], 1)
        self.assertEqual(record["transformer_forward_calls"], 1)
        self.assertEqual(record["answer_generation_calls"], 0)
        self.assertFalse(self.backend.model.forward_kwargs[-1]["use_cache"])
        self.assertTrue(record["rendered_prefix"].endswith("Choice:\n"))
        self.backend.tokenizer.merge_label = True
        failed = self.backend.attribution(plan, "1" * 64, lambda value: None)
        self.assertEqual(failed["attribution_attempts"], 1)
        self.assertEqual(failed["attribution_forwards"], 0)
        self.assertEqual(failed["transformer_forward_calls"], 0)
        self.assertEqual(failed["status"], "failed")
        self.assertIn("error", failed["compact_record"])

    def test_nonfinite_forward_is_retained_and_never_becomes_subset_scores(self):
        self.backend.finite_check = lambda output: {
            "count": 1,
            "first32_values": ["nan"],
        }
        plan = attribution_plan("coral", [{"id": "f1", "text": "Colour: coral"}], {})
        record = self.backend.attribution(plan, "1" * 64, lambda value: None)
        self.assertEqual(record["status"], "failed")
        self.assertEqual(record["transformer_forward_calls"], 1)
        self.assertTrue(record["nonfinite_next_token_logits"])
        self.assertNotIn("logits", record["compact_record"])


if __name__ == "__main__":
    unittest.main()
