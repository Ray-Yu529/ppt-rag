"""Experiment-wide constants shared by dev and test runs (see AMENDMENTS.md, 2026-12-04).

Kept out of the frozen code list on purpose; every run records them in run_manifest.json.
"""
GEN_MODEL = "z-ai/glm-5.3-flash"
JUDGE_MODEL = "nvidia/nemotron-3-ultra-550b-a55b"
RPM = 12                                   # per model; the endpoint throttled minimax hard, glm/nemotron are fine
BASE_OVERRIDES = {"max_out": 1024}         # generator max tokens (preregistered 512 truncated reasoning output)
JUDGE_EXTRA = {"chat_template_kwargs": {"enable_thinking": False}}
