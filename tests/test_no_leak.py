"""Privacy guards (spec section 3): run in CI and before every commit."""
import re
import subprocess
from pathlib import Path

import pytest

from ppt_rag.eval.leakscan import find_leaks
from ppt_rag.llm.hosts import HostNotAllowed, check_host, redact

ROOT = Path(__file__).resolve().parents[1]


def test_private_dir_ignored_and_untracked():
    assert "_private/" in (ROOT / ".gitignore").read_text()
    r = subprocess.run(["git", "ls-files", "_private"], cwd=ROOT, capture_output=True, text=True)
    assert r.returncode == 0 and r.stdout.strip() == ""


@pytest.mark.parametrize("url", ["https://integrate.api.nvidia.com/v1/chat/completions",
                                 "http://localhost:8000/v1", "http://127.0.0.1:11434"])
def test_nvidia_mode_allows(url):
    check_host(url, "nvidia-api")


@pytest.mark.parametrize("url", ["https://api.openai.com/v1", "https://evil.example.com",
                                 "https://integrate.api.nvidia.com.evil.com/v1",
                                 "https://api.anthropic.com"])
def test_nvidia_mode_blocks_others(url):
    with pytest.raises(HostNotAllowed):
        check_host(url, "nvidia-api")


def test_local_only_blocks_nvidia():
    check_host("http://localhost:8000", "local-only")
    check_host("http://127.0.0.1:8000", "local-only")
    with pytest.raises(HostNotAllowed):
        check_host("https://integrate.api.nvidia.com/v1", "local-only")


def test_unknown_mode_rejected():
    with pytest.raises(HostNotAllowed):
        check_host("http://localhost", "whatever")


def test_redact_removes_key(monkeypatch):
    monkeypatch.setenv("NVIDIA_API_KEY", "nvapi-SECRET-VALUE-123")
    assert "SECRET" not in redact("error: Bearer nvapi-SECRET-VALUE-123 rejected")


def test_source_has_no_foreign_hosts():
    allowed = ("integrate.api.nvidia.com", "localhost", "127.0.0.1", "schemas.openxmlformats.org",
               "schemas.microsoft.com", "www.w3.org", "acmebox.local")
    for p in (ROOT / "ppt_rag").rglob("*.py"):
        for host in re.findall(r"https?://([A-Za-z0-9.\-]+)", p.read_text(encoding="utf-8")):
            assert host in allowed, (p, host)


def test_leakscan(tmp_path):
    secret = "AcmeBox Mini 的快照最多保留十四份而且每日自動執行"
    pub = tmp_path / "results_public"
    pub.mkdir()
    (pub / "ok.md").write_text("| arm | acc |\n| S1 | 0.55 (33/60) |", encoding="utf-8")
    assert find_leaks([secret], pub) == []
    (pub / "bad.md").write_text("例：" + secret[2:30], encoding="utf-8")
    assert [Path(h).name for h in find_leaks([secret], pub)] == ["bad.md"]
