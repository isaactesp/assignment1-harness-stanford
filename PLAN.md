# Work plan

The assignment (see `cs329z_assignment1_harness.pdf`) split into five parts.

| Part | Problems | Points | Status |
|------|----------|--------|--------|
| 1. Part 1 pipelines | P1 priority, P2 daily_digest, P3 bm25, P4 email_qa | 23 | done (live tests pending key) |
| 2. Agent core | P5 tool_registry, P6 tool_protocol, P7 agent_loop | 15 | todo |
| 3. Toolset | P8 cardinal, P9 search_docs, P10 terminal | 13 | todo |
| 4. Long sessions and safety | P11 compaction, P12 memory, P13 interactive, P14 guardrails | 26 | todo |
| 5. Evaluation and write-ups | P15 sim_eval, P16 field_notes, P17 design_memo | 40 | todo |

## Part 1 steps

1. BM25 inverted index (`cs329z_hw1/pipelines/bm25.py`), no LLM.
2. Email priority, one LLM call (`cs329z_hw1/pipelines/priority.py`).
3. Daily digest on top of priority (`cs329z_hw1/pipelines/digest.py`).
4. Multi-hop email QA over BM25 (`cs329z_hw1/pipelines/email_qa.py`).

Each step: deterministic tests green, then live tests (needs `.env` with the API key).
