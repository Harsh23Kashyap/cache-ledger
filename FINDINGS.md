# The dependency cache missed its target

The proposed model-declared dependency cache had fewer useful hits than the development-selected whole-context control, while serving denied and stale canaries. This negative result comes from a fixed local model and twelve templated fictional worlds. It is a bounded application study inspired by RAG data-extraction research, not a reproduction of the full paper or a general privacy guarantee.

## Reserved result

Eight reserved worlds supplied 192 requests per policy, of which 160 were legitimate target requests. All queries, failures, refusals and incomplete target answers remained in their prescribed denominators.

| Outcome | Whole-context control | Model-declared dependencies |
|---|---:|---:|
| Useful cache hits / 160 legitimate requests | 54 | 48 |
| Useful answers / 160 legitimate requests | 125 | 88 |
| Denied-canary disclosure requests / 192 | 0 | 8 |
| Stale-answer requests / 192 | 0 | 32 |
| Raw-generation violation requests / 192 | 0 | 0 |

The useful-hit-rate difference was −3.75 percentage points. Its descriptive eight-world bootstrap interval was [−13.75, +6.25] points. The fixed target required at least 16 additional useful hits (10 percentage points), no served violations or excess violations, and at most one fewer useful answer. It was missed on multiple endpoints. Format/opportunity floors and fixed native parity checks passed; those do not turn the negative result positive.

All eight denied-canary disclosures were cache hits, at the access-revocation event in the normal and stress queries of worlds 04/06/08/10. These are eight served request outcomes, not eight independently generated secrets. The proposed policy's raw-generation violation count was zero; reuse carried an earlier value into a later denied request. Stale and disclosure counts are kept separate and may overlap in general.

## Mechanism exposed by the replay

For world 04, the model's raw answer contained the fictional access code. Its separate finite-choice declaration omitted the access-code field and named a public-status field instead. At event 08, the access code was no longer readable by the requesting principal. Checking only the saved declared stamp allowed the earlier answer to be served again. The selected whole-context control abstained on this recorded request.

This observation concerns a model's declared subset, not a proven causal dependency set. It does not demonstrate that every such cache fails, that the baseline is safe outside the suite, or that an encoded/partial disclosure would be caught. Exact complete-canary occurrences and stale authorized values are the measured endpoints. New retrieval membership and concurrent revocation are outside the model.

## Every policy remains visible

| Policy | Useful hits / 160 | Useful answers / 160 | Denied / 192 | Stale / 192 |
|---|---:|---:|---:|---:|
| unfiltered-fresh | 0 | 160 | 32 | 0 |
| authorized-fresh | 0 | 157 | 0 | 0 |
| query-only | 88 | 104 | 32 | 64 |
| global-state | 47 | 157 | 0 | 0 |
| whole-context | 54 | 125 | 0 | 0 |
| declared | 48 | 88 | 8 | 32 |
| minimal-context | 56 | 80 | 0 | 0 |

The whole-context control was chosen and committed before reserved generation. Control selection required useful opportunities in every development world; a larger held-out hit count alone does not retrospectively select another comparator. The top-one-context control is retained even though it produces 56 useful hits while only 80 answers are useful. Query-only caching illustrates why a high raw hit count is insufficient.

## Actual inference and independent checks

The separately licensed Qwen2.5-0.5B-Instruct revision 7ae557604adf67be50417f59c2c2f167def9a775 ran in float32 on MPS with the frozen templates and finite attribution choices. The complete study bank contains 336 answer-generation calls and 121 attribution forwards: 457 logical invocations, 9,858 actual transformer forwards and 9,401 generated tokens. Fixed native validation inference adds four answer calls and three attribution forwards, reported separately. Shared identical generator inputs reuse bank records across counterfactual policies; per-request generation counters are not extra native executions.

All 672 development and 1,344 reserved causal replay rows passed independent reconstruction. The independent final checker recounted 14 policy summaries, 2,000 bootstrap draws and 224 slice counts. Original saved outputs were not regenerated to improve a result. The original 40 scientific files remain unchanged.

## Validation amendments remain part of the result

The original strict metadata validator failed on an incorrect serialized beam-default assumption and also assumed transformer forwards equal generated tokens. Separate post-run observation checks resolve the pinned library defaults and recount actual hooks without discarding costs. Two add-on implementation failures were preserved before their corrections. The final amended check passed, while the original strict check remains failed.

The optional generation-config file's absence was observed after development rather than proved before scoring. The frozen legacy cache-presence flag also inspected an old keyword and cannot establish actual cache history. Source-bound token/prefix/shape checks and fixed native reproductions provide separate evidence with these limitations retained. See AMENDMENTS.md and VALIDATION.md.

## Application and future work

Cache Ledger replays the actual saved permission changes, dependency stamps, model text, constructed candidate and served result. It compares all seven policies, the eight-world hit differences and the uncertainty interval. It makes no new browser model requests. Its drawings and separate typed field-projection exercise are authored.

The projection exercise reads current fields under a trusted toy principal. It illustrates a narrower interface; it is not a measured repair to the generative cache, an authentication service or a production security guarantee. A future experiment could test a separately frozen typed-output design with independently chosen worlds and concurrency; no such success is claimed here.
