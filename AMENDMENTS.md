# Post-run validation correction

This amendment was written after the development generation bank completed and before development endpoint counts, control selection or reserved generation. The original strict bank validator failed. Its failure remains recorded at `analysis/dev-original-validator-failure.json`, with the original checker, freeze and development-bank manifest hashes.

The original 40 frozen scientific files and all development model outputs remain unchanged. The added checker and tests are separate files. This amendment, the added checker and its tests are committed before the amended metadata check or control decision. This is an explicitly post-run correction; it does not become an original prospective validation pass.

## Serialized and effective decoding settings

The original checker required the serialized `GenerationConfig.num_beams` field to equal `1`. The actual requested configuration records `null`, while explicitly setting `do_sample=false`, `use_cache=true` and `max_new_tokens=256`.

The installed Transformers 5.24.1 implementation initializes unspecified beam counts to `None`, fills unset fields from the loaded model configuration and then global defaults, and selects greedy decoding with one beam. The added checker binds that interpretation to these exact installed source hashes:

| Source module | SHA-256 |
| --- | --- |
| `transformers.generation.configuration_utils` | `11bb4fbae3c4562442af2286be4a2c33910aefe268a9a340b6a9605a8585af4d` |
| `transformers.generation.utils` | `d8f22301fc9ba6ff469ba9d56fa908dc48eed557fa60358e382e4beedd3ff3bd` |

It verifies the six original model/tokenizer file identities, reconstructs the effective default resolution, requires one sequence and `GREEDY_SEARCH`, and rejects beam, sampling, contrastive or multiple-sequence settings. It retains the original prompt, token, decode, stop, model/tokenizer identity, compact-attribution, adapter, full-record, started-record and file-hash checks.

The actual local snapshot currently contains exactly those six files and no optional `generation_config.json`. That absence was observed after the development run. The original six-file manifest did not separately establish the optional file's absence before generation. The new certificate states this provenance limitation and does not retrospectively claim complete pre-score loader closure.

## Actual forward costs

The original checker also assumed that transformer forward calls equal emitted-token count. Actual saved hooks show one additional call per development answer-generation invocation. All 112 additional calls remain in the saved records and measured costs.

The added checker reconstructs the actual number of hook records and their input-token costs. It verifies batch dimension one, the initial `[1, prompt_tokens]` input, and subsequent one-token `[1, 1]` inputs. It reports the forward-minus-generated-token distribution descriptively. It does not require a newly fitted token-to-forward formula, discard extra calls, or revise recorded costs.

## First add-on failure and the recorder limitation

The first add-on version was sealed at commit `befebb5cc32c34c69b0217ad4fc2735b4f9f4518`. Its checker SHA-256 is `acf336fd2acd10ccc5f67da15c32d031b7f4ec367823b12c4fcc7b085976e4e2`. That version added an unjustified requirement that the saved `past_key_values_present` flag become true after the first forward. It failed on a later `[1, 1]` call whose flag was false, before any endpoint inspection or control choice. The exact failure log remains preserved, SHA-256 `22a64a904a9188100535936fb7279777906cdca4c33b3b9f4e84202207ff756f`; its receipt is `analysis/dev-addon-observation-failure-v1.json`.

The frozen meter inspected `kwargs.get("past_key_values")`. The bound installed generation implementation uses the `cache` keyword instead. All 112 initial and 3,115 subsequent saved flags are false; the flags therefore establish only that the old keyword was absent. They do not establish actual cache presence, absence, contents or history length. The full prompt/token records, input shapes and separate fixed native rechecks remain available, with this recorder gap explicitly disclosed.

The second add-on version retains strict boolean types but treats both flag values as descriptive. Its authored fixtures accept either boolean value, reject invalid types, and continue to reject altered shapes, costs, prefixes, decodes and stop records. This additional correction is sealed in a new commit before another check against the same development bank. The first add-on failure remains distinct from the original strict-validator failure.

The second add-on version, commit `259f05e9d3df950d7e8ecdefe4b4560e6f86cd77`, passed the answer checks and then failed on another extra schema assumption: it required `generated_tokens` to exist on attribution-forward records. The frozen producer omits that inapplicable field, and the original aggregate explicitly uses a zero default. The second checker SHA-256 is `2cb3fd0401a22432682f141356b8b7ebb0feae5b9e85e1ae14b3522dfd4e134c`; its preserved log SHA-256 is `eb0e599a9b5f75610a6bde03e9dfa1fcec279b0b71ed9502acf0aa81adb87087`, with receipt `analysis/dev-addon-observation-failure-v2.json`. No endpoint counts or control choice had been computed by that attempt.

The third version restores the original optional-field semantics: present cost counters must have the correct integer type and nonnegative value, required answer/attribution fields retain their original checks, and inapplicable omitted fields contribute zero to the aggregate. An authored attribution-shaped fixture preserves the missing field and rejects changed calls, tokens and boolean counters. This repair changes validation code only and is sealed before its next check; every earlier log and all original model outputs remain intact.

## Preserved validation boundaries

The two fixed native rechecks separately passed exact token and selected-label agreement, with zero observed attribution-logit difference. The independent causal replay check separately passed all 672 development request rows. Those reports retain their own identities and costs; they do not replace the originally failed strict bank check.

The add-on performs no model inference, output regeneration, prompt changes, endpoint comparison or control selection. The original control-selection and reserved-generation code remain unchanged. The unchanged split validator binds the amended bank-check report by SHA-256 alongside the causal and native reports. The exact development choice, combined validation and generation-bank manifest must be committed before any reserved-world generation begins.

All prespecified format, attribution-integrity, opportunity and primary-outcome rules remain in effect. A negative or inconclusive result will be reported with this amendment and the original strict failure visible in the findings and application.
