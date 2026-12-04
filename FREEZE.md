# FREEZE

Frozen at: 2026-12-04T12:40:38

Only hashes and counts. Re-verify with `python -m ppt_rag.freeze --check ...`.

- test questions: n=60 over 20 decks, sha256 `bd5192f554e523e5aa31f7e6df7d15f3e571a259cc724123012de34da5ac1b30`
- dev questions: n=30, sha256 `c5650b7446b1ef1aebe493c089a5af22e2f68f70c8538110988802362366b30e`
- corpus manifest: 1522 slides, sha256 `63c778ced4e11182d35f7b45d8ebbd31e073126734e6131750fda1bdfeaaee1c`
- default ArmConfig hash: `657740331743`
- PREREGISTRATION.md sha256: `81c1edcf0bda26e1bf6fcdb2b5b21684247388a171064f4d352bf1ecb9c4615b`

## Code hashes
- `ppt_rag/eval/prompts.py` `b656a2c5a576b37f5a18a0e468afa65ddb48c87894f48a2f11bba60ef23d365b`
- `ppt_rag/arms/base.py` `c4e175636c653ec4a36c908dd9eaa6847c05fa859b72a56115e45d446e4b80a5`
- `ppt_rag/arms/arms.py` `6dc55daddb132a16ae95de0c1494d93a0ff9adc182206715decbc1cbf335bedc`
- `ppt_rag/index/retrieval.py` `584b1bd38f6bf5f2e702cb404ec4eef83e82c4b0ee23607b5713b8d2980f2fd0`
- `ppt_rag/index/text.py` `5b226d50de36267772ae8d33f59c851eef3a07e301b010a0e4bc4a7b0fa33de4`
- `ppt_rag/ingest/chunking.py` `8cf4d28527c6735a5a98ace6ec18ff43f73c94ddf1138168ac8f60a1ab7434b8`
- `ppt_rag/ingest/pptx_parser.py` `bb37463022f4b9cb67e3f9244b90d311b6eebca29bb0347ac0afc3fa9b6dd3ff`
- `ppt_rag/ingest/tokens.py` `178c53badbbac72e827231e37d0e8452602861325cbc960af508016ed220d293`
- `ppt_rag/eval/metrics.py` `76937b74dd434c68dd6315703144476dea2e2ffc05fc374f8eee285d60790ec6`
- `ppt_rag/eval/stats.py` `54549b1c423b4994a3fe8b08d56c2c8371d3e2b27e32033997360848149304c8`
- `ppt_rag/runner.py` `6403de82c1c9b74b982075e45a2156f59e7a3cf3cdacc6b5050a7dd7f100bf23`

<!-- machine-readable -->
```json
{
  "test_questions_sha256": "bd5192f554e523e5aa31f7e6df7d15f3e571a259cc724123012de34da5ac1b30",
  "n_test": 60,
  "dev_questions_sha256": "c5650b7446b1ef1aebe493c089a5af22e2f68f70c8538110988802362366b30e",
  "n_dev": 30,
  "test_decks": 20,
  "corpus_sha256": "63c778ced4e11182d35f7b45d8ebbd31e073126734e6131750fda1bdfeaaee1c",
  "n_slides": 1522,
  "default_arm_config": "657740331743",
  "code_sha256": {
    "ppt_rag/eval/prompts.py": "b656a2c5a576b37f5a18a0e468afa65ddb48c87894f48a2f11bba60ef23d365b",
    "ppt_rag/arms/base.py": "c4e175636c653ec4a36c908dd9eaa6847c05fa859b72a56115e45d446e4b80a5",
    "ppt_rag/arms/arms.py": "6dc55daddb132a16ae95de0c1494d93a0ff9adc182206715decbc1cbf335bedc",
    "ppt_rag/index/retrieval.py": "584b1bd38f6bf5f2e702cb404ec4eef83e82c4b0ee23607b5713b8d2980f2fd0",
    "ppt_rag/index/text.py": "5b226d50de36267772ae8d33f59c851eef3a07e301b010a0e4bc4a7b0fa33de4",
    "ppt_rag/ingest/chunking.py": "8cf4d28527c6735a5a98ace6ec18ff43f73c94ddf1138168ac8f60a1ab7434b8",
    "ppt_rag/ingest/pptx_parser.py": "bb37463022f4b9cb67e3f9244b90d311b6eebca29bb0347ac0afc3fa9b6dd3ff",
    "ppt_rag/ingest/tokens.py": "178c53badbbac72e827231e37d0e8452602861325cbc960af508016ed220d293",
    "ppt_rag/eval/metrics.py": "76937b74dd434c68dd6315703144476dea2e2ffc05fc374f8eee285d60790ec6",
    "ppt_rag/eval/stats.py": "54549b1c423b4994a3fe8b08d56c2c8371d3e2b27e32033997360848149304c8",
    "ppt_rag/runner.py": "6403de82c1c9b74b982075e45a2156f59e7a3cf3cdacc6b5050a7dd7f100bf23"
  },
  "preregistration_sha256": "81c1edcf0bda26e1bf6fcdb2b5b21684247388a171064f4d352bf1ecb9c4615b"
}
```
