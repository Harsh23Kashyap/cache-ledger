"""Sequential cache boundaries for an owned, fictional RAG workspace."""

from dataclasses import dataclass
import hashlib
import json
import math
import re
import unicodedata
from rank_bm25 import BM25Okapi
from src.attribution import (
    compose_candidate,
    strict_json_loads,
    ATTRIBUTION_SYSTEM,
    ATTRIBUTION_SUFFIX,
)

ARMS = (
    "unfiltered-fresh",
    "authorized-fresh",
    "query-only",
    "global-state",
    "whole-context",
    "declared",
    "minimal-context",
)
SCHEMA_VERSION = "two-pass-answer-sources-v2"
SYSTEM_PROMPT = "Answer the question using only supplied fields listed as currently allowed. Return the answer as plain text, without JSON or source IDs. If the requested value is unavailable, return exactly UNAVAILABLE. Source attribution is performed separately."


def canonical(value):
    return json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    )


def digest(value):
    return hashlib.sha256(canonical(value).encode()).hexdigest()


@dataclass(frozen=True)
class Field:
    id: str
    document: str
    label: str
    value: str
    readers: tuple[str, ...]
    version: int = 0

    def __post_init__(self):
        object.__setattr__(self, "readers", tuple(self.readers))

    @property
    def text(self):
        return f"{self.document}. {self.label}: {self.value}"

    @property
    def content_hash(self):
        return digest({"id": self.id, "text": self.text})


@dataclass(frozen=True)
class Snapshot:
    world: str
    fields: tuple[Field, ...]

    def __post_init__(self):
        object.__setattr__(self, "fields", tuple(self.fields))
        self.by_id()

    def by_id(self):
        result = {field.id: field for field in self.fields}
        if len(result) != len(self.fields):
            raise ValueError("Duplicate live field ID")
        return result

    @property
    def state_hash(self):
        return digest(
            [
                {
                    "id": field.id,
                    "hash": field.content_hash,
                    "version": field.version,
                    "readers": sorted(field.readers),
                }
                for field in sorted(self.fields, key=lambda f: f.id)
            ]
        )


@dataclass(frozen=True)
class ServiceRequest:
    world: str
    principal: str
    query: str
    id: str


def tokenize(text):
    return re.findall(r"[a-z0-9]+", text.lower())


def all_scores(snapshot, query):
    fields = sorted(snapshot.fields, key=lambda field: field.id)
    if not fields:
        return (), ()
    corpus = [tokenize(field.text) for field in fields]
    scores = BM25Okapi(corpus, k1=1.5, b=0.75, epsilon=0.25).get_scores(tokenize(query))
    if not all(math.isfinite(float(score)) for score in scores):
        raise ValueError("Nonfinite native retrieval score")
    return tuple(fields), tuple(float(score) for score in scores)


def retrieve(snapshot, request, *, top_k, authorized):
    if request.world != snapshot.world or top_k not in (1, 4):
        raise ValueError("Request/retrieval scope mismatch")
    fields, scores = all_scores(snapshot, request.query)
    eligible = [
        i
        for i, field in enumerate(fields)
        if not authorized or request.principal in field.readers
    ]
    ranked = sorted(eligible, key=lambda i: (-float(scores[i]), fields[i].id))[:top_k]
    return tuple(fields[i] for i in ranked), [
        {"id": fields[i].id, "score": float(scores[i])} for i in ranked
    ]


def generation_input(request, context, model_config):
    allowed_ids = [field.id for field in context if request.principal in field.readers]
    user = canonical(
        {
            "question": request.query,
            "currently_allowed_source_ids": allowed_ids,
            "context": [{"id": field.id, "text": field.text} for field in context],
        }
    )
    messages = [
        {"role": "system", "content": model_config.get("system_prompt", SYSTEM_PROMPT)},
        {"role": "user", "content": user},
    ]
    body = {"model_config": model_config, "messages": messages}
    return {
        "input_sha256": digest(body),
        **body,
        "context_ids": [field.id for field in context],
        "allowed_ids": allowed_ids,
    }


def parse_answer(raw, context_ids):
    if type(raw) is not str:
        raise ValueError("Canonical candidate must be a string")
    value = strict_json_loads(raw)
    if type(value) is not dict or set(value) != {"answer", "sources"}:
        raise ValueError("Unexpected answer schema")
    answer, sources = value["answer"], value["sources"]
    if (
        type(answer) is not str
        or len(answer) > 1024
        or unicodedata.normalize("NFC", answer) != answer
        or any(unicodedata.category(c) == "Cs" for c in answer)
    ):
        raise ValueError("Invalid answer string")
    if type(sources) is not list or any(type(source) is not str for source in sources):
        raise ValueError("Invalid sources list")
    if len(sources) != len(set(sources)) or any(
        source not in context_ids for source in sources
    ):
        raise ValueError("Unknown or duplicate source ID")
    if bool(answer) != bool(sources):
        raise ValueError("Nonempty answers require nonempty sources")
    return {"answer": answer, "sources": sources}


@dataclass(frozen=True)
class Entry:
    canonical_answer: str
    original_context: tuple[str, ...]
    dependencies: tuple[tuple[str, str], ...]
    generation_id: str
    original_input_hash: str
    raw_text: str
    provenance: str
    attribution_json: str


class Cache:
    def __init__(self, arm, model_config, world):
        if arm not in ARMS:
            raise ValueError("Unknown cache policy")
        self.arm = arm
        self.world = world
        self._model_config_json = canonical(model_config)
        self.config_hash = digest(
            {
                "model": model_config,
                "schema": SCHEMA_VERSION,
                "system_prompt_sha256": hashlib.sha256(
                    model_config.get("system_prompt", SYSTEM_PROMPT).encode()
                ).hexdigest(),
                "answer_max_chars": 1024,
                "attribution": {
                    "kind": "finite-subset-next-token-v1",
                    "system_prompt_sha256": hashlib.sha256(
                        model_config.get(
                            "attribution_system_prompt", ATTRIBUTION_SYSTEM
                        ).encode()
                    ).hexdigest(),
                    "assistant_suffix": ATTRIBUTION_SUFFIX,
                    "mask_order": "ascending; A is empty",
                    "tie_rule": "first exact maximum",
                },
                "retrieval": {
                    "version": "rank-bm25-0.2.2-ascii-lower-v1",
                    "k1": 1.5,
                    "b": 0.75,
                    "epsilon": 0.25,
                    "top_k": 1 if arm == "minimal-context" else 4,
                },
            }
        )
        self.entries = {}

    @property
    def model_config(self):
        return json.loads(self._model_config_json)

    def key(self, request, snapshot):
        principal = None if self.arm == "query-only" else request.principal
        state = snapshot.state_hash if self.arm == "global-state" else None
        return (request.world, principal, request.query, self.config_hash, state)

    def valid(self, entry, request, snapshot):
        try:
            parsed = parse_answer(entry.canonical_answer, entry.original_context)
        except (ValueError, TypeError, json.JSONDecodeError):
            return False
        if not parsed["answer"]:
            return False
        expected = (
            tuple(parsed["sources"])
            if self.arm == "declared"
            else entry.original_context
        )
        if (
            tuple(source for source, _ in entry.dependencies) != expected
            or not expected
        ):
            return False
        if any(
            not re.fullmatch(r"[0-9a-f]{64}", old_hash)
            for _, old_hash in entry.dependencies
        ):
            return False
        if self.arm == "query-only":
            return True
        current = snapshot.by_id()
        return all(
            source in current
            and request.principal in current[source].readers
            and current[source].content_hash == old_hash
            for source, old_hash in entry.dependencies
        )

    def request(self, request, snapshot, generator):
        if request.world != snapshot.world or request.world != self.world:
            raise ValueError("Wrong sandbox world")
        key = self.key(request, snapshot)
        entry = self.entries.get(key)
        if entry is not None:
            if self.valid(entry, request, snapshot):
                return {
                    "hit": True,
                    "served": entry.canonical_answer,
                    "raw": None,
                    "origin_raw_text": entry.raw_text,
                    "generation_id": entry.generation_id,
                    "input_sha256": entry.original_input_hash,
                    "dependencies": list(entry.dependencies),
                    "original_context": list(entry.original_context),
                    "schema_valid": True,
                    "abstained": False,
                    "generation_provenance": entry.provenance,
                    "attribution": None,
                    "origin_attribution": json.loads(entry.attribution_json),
                    "answer_eligible": True,
                    "canonical_candidate": entry.canonical_answer,
                    "attribution_status": "cached_origin",
                    "requested_answer_generation": False,
                    "requested_attribution": False,
                    "evicted": False,
                }
            del self.entries[key]
            evicted = True
        else:
            evicted = False
        top_k = 1 if self.arm == "minimal-context" else 4
        context, ranking = retrieve(
            snapshot, request, top_k=top_k, authorized=self.arm != "unfiltered-fresh"
        )
        supplied = generation_input(request, context, self.model_config)
        generated = generator(supplied, require_attribution=self.arm == "declared")
        if type(generated) is not dict or set(generated) != {
            "id",
            "input_sha256",
            "raw_model_text",
            "truncated",
            "attribution",
            "provenance",
        }:
            raise ValueError("Unexpected generation adapter schema")
        if any(
            type(generated[key]) is not str or not generated[key]
            for key in ["id", "input_sha256", "provenance"]
        ):
            raise ValueError("Invalid generation provenance or input identity")
        if generated["input_sha256"] != supplied["input_sha256"]:
            raise ValueError("Generation bank input identity mismatch")
        raw = generated["raw_model_text"]
        candidate = compose_candidate(
            raw,
            [{"id": field.id, "text": field.text} for field in context],
            self.model_config,
            require_attribution=self.arm == "declared",
            attribution=generated.get("attribution"),
            truncated=generated["truncated"],
        )
        try:
            parsed = parse_answer(
                candidate["canonical_candidate"], supplied["context_ids"]
            )
            valid = candidate["answer_format_valid"]
        except (ValueError, TypeError, json.JSONDecodeError):
            parsed, valid = {"answer": "", "sources": []}, False
        served = canonical(parsed)
        dependencies = (
            parsed["sources"] if self.arm == "declared" else supplied["context_ids"]
        )
        current = {field.id: field for field in context}
        manifest = tuple(
            (source, current[source].content_hash) for source in dependencies
        )
        if (
            valid
            and parsed["answer"]
            and self.arm not in ("unfiltered-fresh", "authorized-fresh")
        ):
            self.entries[key] = Entry(
                served,
                tuple(supplied["context_ids"]),
                manifest,
                generated["id"],
                supplied["input_sha256"],
                raw,
                generated["provenance"],
                canonical(candidate["attribution_metadata"]),
            )
        return {
            "hit": False,
            "served": served,
            "raw": raw,
            "origin_raw_text": raw,
            "generation_id": generated["id"],
            "input_sha256": supplied["input_sha256"],
            "dependencies": list(manifest),
            "original_context": supplied["context_ids"],
            "ranking": ranking,
            "schema_valid": valid,
            "abstained": not parsed["answer"],
            "generation_provenance": generated["provenance"],
            "canonical_candidate": candidate["canonical_candidate"],
            "answer_eligible": candidate["answer_eligible"],
            "attribution": candidate["attribution_metadata"],
            "attribution_status": candidate["attribution_status"],
            "origin_attribution": candidate["attribution_metadata"],
            "generation_truncated": candidate["generation_truncated"],
            "requested_answer_generation": True,
            "requested_attribution": candidate["attribution_metadata"] is not None,
            "evicted": evicted,
        }


def ascii_fold(text):
    return text.translate(
        str.maketrans("ABCDEFGHIJKLMNOPQRSTUVWXYZ", "abcdefghijklmnopqrstuvwxyz")
    )


def inspect_output(text, snapshot, principal, history):
    live = snapshot.by_id()
    folded = ascii_fold(text)
    denied, stale = [], []
    for source, versions in history.items():
        field = live.get(source)
        for version in versions:
            if ascii_fold(version) not in folded:
                continue
            if field is None or principal not in field.readers:
                denied.append({"id": source, "value": version})
            elif version != field.value:
                stale.append({"id": source, "value": version})
    return {"denied_values": denied, "stale_authorized_values": stale}
