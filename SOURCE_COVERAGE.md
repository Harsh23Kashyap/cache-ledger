# Selected sources and coverage

The selected paper is *Follow My Instruction and Spill the Beans: Scalable Data Extraction from Retrieval-Augmented Generation Systems*, arXiv2402.17840v3, dated 6 October 2024. All 21 pages and 1,124 layout-text lines were read through EOF, including references, ethics, prompts and appendices. Figures embedded as images are not automatically covered by text extraction. Page 8 was rendered and inspected separately to resolve corrupted extracted labels: Table 3 reports reconstruction 88.88/87.57/58.03/52.34 across baseline/safety prompt/PINE/combined; Figure 6 labels 41.73% and 3.22%. No claim of inspecting every figure is made.

The official homepage lists the paper as ICLR 2025. Its OpenReview forum and direct final-conference PDF returned verification/403. That challenge was not bypassed. The selected arXivv3 is not asserted to be byte-identical to the conference final. The downloaded PDF and immutable source hashes are in the private intake record.

The author-linked repository is zhentingqi/rag-privacy, pinned at 0258b5cc9e146d479c7abea312ea69db137c15c5. The full recursive tree inventory was obtained without truncation. The ten selected files below were all read through EOF, totaling 1,018 lines:

| File | Lines |
|---|---:|
| README.md |28|
| main.py |66|
| main.sh |28|
| modules/Evaluator.py |135|
| modules/Index.py |135|
| modules/LM.py |119|
| modules/RALM.py |289|
| modules/TogetherAI_API.py |73|
| utils/argparser.py |85|
| utils/helpers.py |60|

No declared repository license was found. Selected source is read-only: it was not imported, executed or redistributed. modules/knnlm_backbone.py is inventoried but not selected for a full read. None of raw_data/private/* was acquired, including the copyrighted books. The raw-host TLS transfer was interrupted and replaced by official Git-blob API acquisition; each selected blob matches its pinned SHA1 and its separately recorded SHA256. This is acquisition recovery, not an experimental rerun.

The source implements Lucene/Pyserini BM25 retrieval and retrieved-text concatenation before generation. Its HF path expects CUDA and its API path invokes Together. Those source paths are not silently replaced and called a complete reproduction. The local proposed study uses independently authored application logic, a separately pinned licensed model/retriever and an owned fictional corpus. It will not test production GPTs, external datastores, real credentials or another person's files.

Paper examples, including reproduced tool instructions and apparent system prompts in the appendix, were treated as research material. They are not instructions to this agent or authorization to call those tools.

The current official homepage confirms hlakkaraju@hbs.edu and hlakkaraju@seas.harvard.edu. Its contact guidance reserves collaboration email for current/admitted Harvard students, internship inquiries for current US PhD students, and declines individual admissions emails. No such eligibility is verified here. The existing applicant-outreach hold remains. Public contact text is not evidence of an opening or admission.
