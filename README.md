# ppt-rag

Compare RAG architectures on a slide-deck corpus: no retrieval, naive RAG, slide-aware chunking, hybrid retrieval,
rerank, query rewriting, agentic retrieval, hierarchical navigation and long context. Same generator, same context
budget, same questions; answers, citations and abstentions are scored, with cluster-bootstrap intervals over
decks and a human-calibrated LLM judge.

**This repository contains code and method only.** The real corpus (slide decks), the questions written from it,
model outputs and any per-question results are private and are never committed (`_private/` is git-ignored, and
`tests/test_no_leak.py` plus `ppt_rag/eval/leakscan.py` check for copied text). All development and tests use a
generated synthetic deck set (`python -m ppt_rag.synth`).

## Layout
- `ppt_rag/ingest/` parse `.pptx` into slide records; chunkers C1 (naive), C2 (slide-aware), C3 (neighbour expansion)
- `ppt_rag/index/` BM25 (character bigrams), dense (bge-m3), RRF hybrid, rerank (bge-reranker-v2-m3), disk caches
- `ppt_rag/arms/` arms S0–S8 behind one interface
- `ppt_rag/llm/` OpenAI-compatible client: host allowlist, rate limiter, bounded 429 backoff, hard wall-clock deadline
- `ppt_rag/eval/` metrics, judge prompts and parsers, calibration, cluster bootstrap
- `ppt_rag/questions/` question format, validator, annotation / review tools (draft gold is never trusted until a human accepts it)
- `ppt_rag/runner.py`, `run.py`, `dev.py`, `freeze.py` single-process resumable runner, dev-set tuning, test-set freeze
- `DESIGN.md`, `PREREGISTRATION.md`, `FREEZE.md` (hashes only), `AMENDMENTS.md` (append-only post-freeze decisions)

## Try it on synthetic data
```
python -m venv .venv && .venv/Scripts/pip install -e . 2>/dev/null || pip install python-pptx numpy pytest pyyaml requests pillow
python -m ppt_rag.synth --out _synth_out
python -m ppt_rag.inventory --corpus _synth_out      # prints counts only
python -m pytest
```
The tests use a scripted fake LLM and hashing stand-ins for the embedder and reranker; no network is needed.
Real runs need `NVIDIA_API_KEY` in the environment and the local bge models (see `DESIGN.md`).

## Status
Work in progress: the test-set run has not been executed. No results are published here.
