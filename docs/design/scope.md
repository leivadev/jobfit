# MVP Scope

## In scope

- Anonymous CV upload (PDF, DOCX, or plain text).
- Text extraction, embedding, Job Index search for the top-N most similar Jobs.
- Cross-encoder rerank of the Bi-encoder's top-20 to improve precision.
- Simple frontend: upload CV, view ranked Recommendations with score and full Job description.
- Public deployment, no login required.
- Offline quantitative evaluation against the real-CV dataset (Precision@k, Recall@k, MRR) — see `docs/design/evaluation.md`.
- Job corpus covers all 45 `Primary Keyword` values in the source dataset, not just IT roles (ADR-0008). The dataset has no unified "backend"/"frontend"/"mobile" category; an earlier draft assumed one.

## Out of scope (future phase, not MVP)

- User authentication / saved search history.
- Bidirectional matching (a company searching for candidates).
- A custom fine-tuned model via contrastive learning (ConFit-style) — documented as a possible v2, not built now. See `docs/research/embedding-models.md`.
- Hybrid score combining semantic similarity with NER-extracted skills — phase 2 improvement, doesn't block the MVP.
