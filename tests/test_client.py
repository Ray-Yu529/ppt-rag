import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from ppt_rag.llm.base import DeadlineExceeded, LLMError, LLMTimeout, run_with_deadline
from ppt_rag.llm.client import OpenAICompatClient
from ppt_rag.llm.fake import FakeLLM
from ppt_rag.llm.hosts import HostNotAllowed

STATE = {"mode": "ok", "hits": 0}


class H(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def do_POST(self):
        STATE["hits"] += 1
        self.rfile.read(int(self.headers.get("Content-Length", 0)))
        m = STATE["mode"]
        if m == "hang":
            time.sleep(3)
        code = {"429": 429, "404": 404, "401": 401, "429_then_ok": 429 if STATE["hits"] <= 2 else 200}.get(m, 200)
        body = json.dumps({"model": "m-1", "choices": [{"message": {"content": "hi"}}],
                           "usage": {"prompt_tokens": 5, "completion_tokens": 2}}) if code == 200 else \
            json.dumps({"error": f"bad key {self.headers.get('Authorization', '')}"})
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.end_headers()
        self.wfile.write(body.encode())


@pytest.fixture()
def server():
    srv = ThreadingHTTPServer(("127.0.0.1", 0), H)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    STATE.update(mode="ok", hits=0)
    yield f"http://127.0.0.1:{srv.server_address[1]}/v1"
    srv.shutdown()


def mk(url, **kw):
    kw.setdefault("backoff_429", 0.01)
    return OpenAICompatClient(url, "m-1", "local-only", rpm=100000, backoff=0.01, **kw)


def test_ok(server):
    r = mk(server).chat([{"role": "user", "content": "x"}])
    assert (r.text, r.model, r.in_tokens, r.out_tokens) == ("hi", "m-1", 5, 2)


def test_429_backs_off_then_succeeds(server):
    STATE["mode"] = "429_then_ok"
    assert mk(server).chat([{"role": "user", "content": "x"}]).text == "hi"
    assert STATE["hits"] == 3


def test_429_gives_up_after_bounded_retries(server):
    STATE["mode"] = "429"
    with pytest.raises(LLMError):
        mk(server, max_retries_429=3, backoff_429=0.01).chat([{"role": "user", "content": "x"}])
    assert STATE["hits"] == 4  # 1 try + 3 bounded 429 retries, never more


def test_404_stops_without_retry_or_model_swap(server):
    STATE["mode"] = "404"
    with pytest.raises(LLMError, match="404"):
        mk(server).chat([{"role": "user", "content": "x"}])
    assert STATE["hits"] == 1


def test_read_timeout_is_llm_timeout(server):
    STATE["mode"] = "hang"
    with pytest.raises(LLMTimeout):
        mk(server, read_timeout=0.3, max_retries=0).chat([{"role": "user", "content": "x"}])


def test_error_message_never_contains_key(server, monkeypatch):
    monkeypatch.setenv("NVIDIA_API_KEY", "nvapi-TOPSECRET-123456")
    STATE["mode"] = "401"
    with pytest.raises(LLMError) as e:
        mk(server).chat([{"role": "user", "content": "x"}])
    assert "TOPSECRET" not in str(e.value)


def test_foreign_host_rejected_before_any_connection():
    with pytest.raises(HostNotAllowed):
        OpenAICompatClient("https://api.openai.com/v1", "m", "nvidia-api")
    with pytest.raises(HostNotAllowed):
        OpenAICompatClient("https://integrate.api.nvidia.com/v1", "m", "local-only")


def test_watchdog_deadline_enforced_even_when_call_hangs():
    llm = FakeLLM(failures={0: "hang"})
    t0 = time.monotonic()
    with pytest.raises(DeadlineExceeded):
        run_with_deadline(lambda: llm.chat([{"role": "user", "content": "x"}]), 0.3)
    assert time.monotonic() - t0 < 2
