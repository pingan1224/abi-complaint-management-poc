"""Draft backend "dgx-queue": Qwen 32B on the school DGX, reached only through the JupyterHub contents API.

The request is written to <queue>/in/<id>.json on the user's Jupyter server and the reply read from
<queue>/out/<id>.json, which scripts/dgx/qwen_worker.py produces on spark-4694. HTTPS to the school
server with the user's JupyterHub token (DRAFT_API_KEY); no third-party service sees the complaint.

It offers the small slice of the OpenAI client interface that handoff._call_chat uses.
"""
from __future__ import annotations

import json
import time
import uuid
from types import SimpleNamespace

import os
from pathlib import Path

import requests

# The DGX server sends only its leaf certificate; this bundle adds the public InCommon/emSign
# intermediates (from repository.emsign.com) to certifi's roots so TLS is still fully verified.
CA_BUNDLE = os.environ.get("DGX_CA_BUNDLE") or str(Path(__file__).resolve().parent.parent / "certs" / "dgx_ca_bundle.pem")


class QueueError(RuntimeError):
    pass


class DgxQueueClient:
    def __init__(self, server_url: str, token: str, queue_dir: str, timeout: float = 300, poll: float = 1.0):
        self.api = server_url.rstrip("/") + "/api/contents/" + queue_dir.strip("/")
        self.h = {"Authorization": f"token {token}", "Content-Type": "application/json"}
        self.timeout, self.poll = timeout, poll
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    def _req(self, method, path, **kw):
        try:
            r = requests.request(method, f"{self.api}/{path}", headers=self.h, timeout=30, verify=CA_BUNDLE, **kw)
        except requests.RequestException as e:
            raise QueueError(f"Cannot reach the DGX Jupyter server: {e.__class__.__name__}") from e
        if r.status_code in (401, 403):
            raise QueueError("The DGX rejected the Jupyter token (DRAFT_API_KEY). Create a new one on the JupyterHub Token page.")
        return r

    def ready(self) -> tuple[bool, str]:
        r = self._req("GET", "ready", params={"content": 1, "format": "text"})
        if r.status_code == 404:
            return False, "Qwen worker not running (start scripts/dgx/qwen_worker.sbatch on the DGX)"
        if r.status_code != 200:
            return False, f"HTTP {r.status_code} (is the JupyterHub server started?)"
        info = json.loads(r.json()["content"])
        try:  # compare the heartbeat with the server's own clock
            from email.utils import parsedate_to_datetime
            age = parsedate_to_datetime(r.headers["Date"]).timestamp() - float(info.get("beat", 0))
        except (KeyError, TypeError, ValueError):
            age = 0
        if age > 600:  # a long generation (up to a few minutes) pauses the heartbeat
            return False, "Qwen worker not running (last heartbeat %d min ago; start scripts/dgx/qwen_worker.sbatch)" % (age // 60)
        return True, info.get("model", "qwen")

    def _create(self, model=None, messages=None, max_tokens=600, **_):
        ok, why = self.ready()
        if not ok:
            raise QueueError(why)
        rid = time.strftime("%Y%m%d-%H%M%S-") + uuid.uuid4().hex[:8]
        body = {"type": "file", "format": "text", "content": json.dumps({"messages": messages, "max_tokens": max_tokens})}
        r = self._req("PUT", f"in/{rid}.json", data=json.dumps(body))
        if r.status_code not in (200, 201):
            raise QueueError(f"Could not submit the draft request: HTTP {r.status_code}")
        deadline = time.time() + self.timeout
        while time.time() < deadline:
            time.sleep(self.poll)
            r = self._req("GET", f"out/{rid}.json", params={"content": 1, "format": "text"})
            if r.status_code == 200:
                resp = json.loads(r.json()["content"])
                self._req("DELETE", f"out/{rid}.json")
                if "error" in resp:
                    raise QueueError("Qwen worker error: " + resp["error"])
                ch = resp["choices"][0]
                return SimpleNamespace(
                    id=resp["id"], model=resp["model"],
                    choices=[SimpleNamespace(finish_reason=ch["finish_reason"],
                                             message=SimpleNamespace(content=ch["message"]["content"]))],
                    usage=SimpleNamespace(model_dump=lambda u=resp.get("usage"): u))
        self._req("DELETE", f"in/{rid}.json")
        raise QueueError(f"No reply from the Qwen worker within {int(self.timeout)} s.")
