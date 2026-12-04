"""Download the local embedding / reranker models (pinned to the revision recorded in DESIGN.md).

Model files come from huggingface.co; this is NOT the LLM client and no corpus text is sent anywhere.
"""
from huggingface_hub import snapshot_download

from .retrieval import MODEL_IGNORE, PINNED_REVISIONS

if __name__ == "__main__":
    for m, sha in PINNED_REVISIONS.items():
        path = snapshot_download(m, revision=sha, ignore_patterns=MODEL_IGNORE)
        print(f"{m} revision={sha} -> {path}", flush=True)
