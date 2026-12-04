"""GET /v1/models. Prints the host, the model count and model ids only; never the key.

  python -m ppt_rag.llm.list_models --env-file "D:/AI論文/side project/.env" --env-name nvidia_api

The key is read from NVIDIA_API_KEY; with --env-file it is copied from that file's variable
(--env-name) into this process's environment only. It is never printed, logged or written.
"""
from __future__ import annotations

import argparse
import os
from pathlib import Path

import requests

from .hosts import check_host, redact


def load_key_from_env_file(path: str, name: str) -> bool:
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        k, sep, v = line.partition("=")
        if sep and k.strip() == name and v.strip():
            os.environ["NVIDIA_API_KEY"] = v.strip().strip('"').strip("'")
            return True
    return False


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", default="https://integrate.api.nvidia.com/v1")
    ap.add_argument("--mode", default="nvidia-api")
    ap.add_argument("--env-file")
    ap.add_argument("--env-name", default="nvidia_api")
    a = ap.parse_args(argv)
    if a.env_file and not load_key_from_env_file(a.env_file, a.env_name):
        print("key variable not found in env file")
        return 2
    key = os.environ.get("NVIDIA_API_KEY")
    if not key:
        print("NVIDIA_API_KEY is not set")
        return 2
    url = a.base_url.rstrip("/") + "/models"
    host = check_host(url, a.mode)
    try:
        r = requests.get(url, headers={"Authorization": f"Bearer {key}"}, timeout=(10, 60))
    except requests.RequestException as e:
        print("request failed:", redact(type(e).__name__))
        return 1
    print(f"host={host} http={r.status_code}")
    if r.status_code != 200:
        return 1
    ids = sorted(m.get("id", "") for m in r.json().get("data", []))
    print(f"models={len(ids)}")
    for i in ids:
        print(i)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
