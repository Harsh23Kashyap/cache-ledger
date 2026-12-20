# Cache Ledger

A saved answer can outlive the permission that made it possible. Cache Ledger lets you follow that failure through real local model outputs, seven cache policies and eight reserved fictional worlds.

[Open the application](https://harsh23kashyap.github.io/cache-ledger/) · [Research repository](https://github.com/Harsh23Kashyap/cache-ledger)

**The proposed dependency cache missed its target.** It produced 48 useful cache hits out of 160 legitimate requests, against 54 for the development-selected whole-context control. It also reused denied canaries on eight requests and stale values on 32. The control recorded zero on both measures. These are requests in a finite authored suite, not independent leak generations or a production security estimate.

The application includes an animated document-to-receipt diagram, an event timeline, actual policy comparisons, per-world effects and a descriptive uncertainty interval. A separate editable typed-field projection illustrates a narrower design direction; it is not an experimentally validated repair.

The study uses twelve fictional worlds, four development and eight reserved, native BM25 retrieval and pinned Qwen2.5-0.5B-Instruct inference. All 336 answer attempts and 121 attribution forwards are saved. Identical generation inputs share bank records across policies. The bank required 9,858 actual transformer forwards; fixed native checks are accounted for separately.

Read [FINDINGS.md](FINDINGS.md) for the results and limits, [VALIDATION.md](VALIDATION.md) for independent checks and [AMENDMENTS.md](AMENDMENTS.md) for the original strict validation failure and subsequent corrections. All 40 original scientific inputs remain unchanged. The amended validation pass does not turn the original checker into a retrospective success.

## Run the application

The static build and independent 1,344-row website check use Python's standard library and Node for JavaScript syntax checking. They make no inference requests:


For the commands below, first use the isolated research checkout described in the [reproduction guide](presentation/REPRODUCING.md). This branch also contains maintained website and publishing changes.

```sh
python3 website/build.py
python3 website/check.py
python3 -m http.server 8873 --bind 127.0.0.1 --directory website/dist
```

Open http://127.0.0.1:8873/. For the 87 authored structural and corruption tests, install the dependencies recorded in requirements.txt and run `python -m unittest discover -s tests -v`. The recorded native execution used Python 3.12.12, float32 MPS and eager attention. A Linux publication build checks saved evidence; it does not reproduce that execution.

This is an application extension inspired by [Follow My Instruction and Spill the Beans](https://arxiv.org/abs/2402.17840v3), not a full reproduction of its models or attacks. Selected author code was read only. Unlicensed code, paper copies, real documents, model weights, credentials and private correspondence are excluded. See [SOURCE_COVERAGE.md](SOURCE_COVERAGE.md), [THIRD_PARTY.md](THIRD_PARTY.md) and [website/assets/fonts/SOURCES.md](website/assets/fonts/SOURCES.md).

Research, code, figures and interface by Harsh Kashyap. No affiliation or endorsement is implied.

[QUALITY.md](QUALITY.md) records native browser checks, unresolved manual accessibility work, the initial font-loading regressions and the final official 100/100 mobile/desktop performance measurements.
