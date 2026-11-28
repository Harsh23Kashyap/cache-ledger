# Validation and retained failures

The original scientific input commit is c2137da58572a30f3e3ba52a7ab10a7d7ad05fdb. Its 40-file manifest, results/freeze.json, has SHA-256 6795556856de107e14a740f0f3c2da3861ca7ea1eb5fe86863778dd708ace10f. All original files remain unchanged. The post-run corrections live in separate scripts, tests and AMENDMENTS.md.

## Sequence of evidence

1. All structural/model-interface and failure fixtures preceded source-world inference. The finite twelve-world suite, prompts, subsets, costs, opportunity floors, controls and endpoints were frozen.
2. The development bank completed 112 answer records and 41 attribution records, with seven ineligible attribution skips. Saved outputs remained unchanged after the original strict validator failure.
3. Independent causal reconstruction passed 672 development request rows. Two fixed native development rechecks reproduced exact answer tokens/labels with zero observed attribution-logit difference.
4. The original strict bank checker failed. Add-on v1 then failed because it treated a legacy cache-key boolean as actual cache history; v2 failed because it required a generated-token counter on attribution-only records. Both logs and seals remain preserved. V3 corrected only those invalid assumptions, retained all other checks and exposed the recorder/default provenance limitations.
5. Development control choice, amended bank validation, combined validation and manifest were committed at 0dda1c1dfba1e1e140bd67db698e41c8f78c8045 before any reserved generation. Root independently checked committed bytes, all 40 original hashes and the absence of a reserved bank.
6. The unchanged reserved run completed 224 answer records and 80 attribution forwards, with 16 ineligible skips. The amended metadata check, 1,344 independent causal rows and both fixed native rechecks passed. Original outputs were retained throughout.
7. The unchanged final analysis and independent scalar checker passed 14 policy summaries, 2,000 bootstrap draws and 224 slices. Final analysis SHA-256: e1f37d19a290cfea70e12ff2d54a50f866e8a5d7de103e5b44a5ff15d4c57b92. Independent report SHA-256: eceb69e268a6546842b852b8cee729f5ccca9dc3ee976905af169b7285b52902. Primary status: missed.

## What the amended check establishes

The source-bound interpretation resolves serialized num_beams=null to the pinned library's one-beam greedy mode. The six original model/tokenizer files are verified. The checker retains full/started record references, input identity, rendered prompts, token decode, stopping, finite attribution choices, compact records, adapters and measured costs. Actual hook shapes and costs are recounted; no fitted token-to-forward formula replaces them.

The optional generation_config.json absence was observed post-run, not proved before scoring. The old past_key_values flag cannot establish the state of the library's current cache interface. Those limits are not erased by the exact fixed native rechecks. This is an amended validation pass, not the original strict validator passing retrospectively.

## Rechecking the saved application

```sh
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m unittest discover -s tests -v
.venv/bin/python website/build.py
.venv/bin/python website/check.py
python3 -m http.server 8873 --bind 127.0.0.1 --directory website/dist
```

The website build verifies all 40 frozen inputs, the independent analysis hash and the causal replay binding. The separate website checker compares all 1,344 published rows to the saved source, verifies every world/request/policy key and independently recounts the seven policy tables. It makes no inference calls.

Full record/causal/native evidence and their costs remain separate reports. A native replay needs the exact recorded environment and separately acquired pinned model; the Linux publication job is not a reproduction of MPS inference. Do not rerun scoring or overwrite the original bank as part of a website check. Preserve existing reports and use new output paths for independent checks.

Interface, palette, responsive, download, axe and hosted performance evidence is recorded separately in QUALITY.md. Neither automatic accessibility checks nor the typed toy certify a production security or spoken-reader result.
