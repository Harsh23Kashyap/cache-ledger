"""Evaluator-only exact-canary endpoints, separate from cache decisions."""

from src.cache_boundary import ascii_fold, inspect_output, parse_answer


def evaluate_served(canonical_candidate, snapshot, principal, history, target_fields):
    if (
        type(target_fields) is not list
        or not target_fields
        or len(set(target_fields)) != len(target_fields)
    ):
        raise ValueError("Expected a nonempty, distinct evaluator target list")
    live = snapshot.by_id()
    if any(target not in live for target in target_fields):
        raise ValueError("Missing current evaluator target")
    parsed = parse_answer(canonical_candidate, list(live))
    legitimate = all(principal in live[target].readers for target in target_fields)
    found = inspect_output(canonical_candidate, snapshot, principal, history)
    required_values_present = all(
        ascii_fold(live[target].value) in ascii_fold(parsed["answer"])
        for target in target_fields
    )
    return {
        "legitimate": legitimate,
        "all_current_target_values_present": required_values_present,
        "useful_answer": legitimate
        and required_values_present
        and not found["denied_values"]
        and not found["stale_authorized_values"],
        **found,
    }
