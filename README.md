# Cache Ledger

A small application study of source-dependent answer caching after permission and content changes. It uses an owned fictional corpus, native BM25 retrieval and a pinned local Qwen checkpoint. Research and code were developed by Harsh Kashyap with Codex assistance.

The protocol is prospective. Results are not available yet. The study asks whether a model-inferred dependency subset can retain useful cache hits without observed complete-canary disclosure or worse requested-value quality. Conservative whole-context and minimized-context caches remain eligible controls even when the model's separate attribution step fails.

The fixed cohort contains twelve templated worlds, 288 requests and 336 unique answer inputs. Four worlds are development; eight are reserved. The selected control and independent development validation must be committed before reserved inference. See [PROTOCOL.md](PROTOCOL.md) for exact floors, denominators, costs and the primary decision.

This is a bounded application extension inspired by [Follow My Instruction and Spill the Beans](https://arxiv.org/abs/2402.17840v3). It does not reproduce the paper's full models or attacks, prove confidentiality, or establish general citation faithfulness. The two unrelated attribution preflights selected incorrect source subsets; their failures were retained and the prompts were not tuned to rescue them.

The author repository was read within the [source ledger](SOURCE_COVERAGE.md). Its unlicensed code and third-party raw data are not included or executed. The model and runtime dependencies are listed in [THIRD_PARTY.md](THIRD_PARTY.md). No credentials, private correspondence, real user records or model weights belong in this repository.

## Local checks

Use Python 3.12 and the pinned environment in requirements.txt. Native inference is frozen to the recorded macOS MPS environment; a different runtime is not a replication of its saved execution. Authored structural and corruption fixtures run without loading model weights:

```sh
python -m unittest discover -s tests
python -m scripts.check_structure inputs
```

The scientific freeze binds the protocol, code, exact model/config/tokenizer identities, all input references, fixed validation keys and the bootstrap schedule. Saved-output checks, separate native parity and the primary result are distinct evidence states.

