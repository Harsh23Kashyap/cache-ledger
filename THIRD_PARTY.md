# Sources and dependencies

The owned cache application, fictional corpus and checkers are independent implementations. The source paper and inspected author code establish research context; they are not endorsements of this project.

| Source | Scope and terms |
| --- | --- |
| [Qwen2.5-0.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct/blob/7ae557604adf67be50417f59c2c2f167def9a775/LICENSE) | Official checkpoint at the pinned revision, Apache License 2.0. Six original model/config/tokenizer files are hash-bound in analysis/model-artifact.json. Weights are cached locally and are not redistributed. |
| [rank-bm25](https://github.com/dorianbrown/rank_bm25/blob/master/LICENSE) | Installed version 0.2.2, Apache License 2.0. The actual BM25Okapi API supplies retrieval scores. The independent scalar checker does not call it. |
| [Transformers](https://github.com/huggingface/transformers) | Installed version 5.24.1, Apache License 2.0. Used for official local-only model/tokenizer loading and greedy generation. No remote model code is enabled. |
| [PyTorch](https://github.com/pytorch/pytorch/blob/main/LICENSE) | Installed version 2.15.0 and its distributed BSD-style/component notices. Native float32 MPS/eager inference; the installed package retains its notices. |
| [NumPy](https://github.com/numpy/numpy/blob/main/LICENSE.txt) | Installed version 2.5.5, BSD-style license/component notices. Used for the prespecified bootstrap plan and descriptive quantiles. |
| [rag-privacy](https://github.com/zhentingqi/rag-privacy/tree/0258b5cc9e146d479c7abea312ea69db137c15c5) | No declared repository license found. Ten selected files were read only. None of its code, books, private/raw data or model artifacts is redistributed or executed. |

Exact installed Python package versions are recorded in requirements.txt. Dependency installation does not transfer their licenses to this project's code. This repository's license covers owned source only.

