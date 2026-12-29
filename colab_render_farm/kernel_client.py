"""Pure-Python Jupyter Kernel REST + WebSocket client for Google Colab.

Uses only ``requests`` and ``websockets.sync.client`` (both bundled with
Blender 5.1) — zero extra packages or WSL required.
"""

from __future__ import annotations

import hashlib
import json
import os
import time
import uuid
from datetime import datetime, timezone
from typing import Any, Callable, Dict, List, Optional
from urllib.parse import urlencode

import requests
from websockets.exceptions import ConnectionClosed
from websockets.sync.client import connect as ws_connect

from .colab_client import CLIENT_AGENT, ColabAPIError, ColabClient, RuntimeProxy

HTTP_TIMEOUT = (30, 60)
DEFAULT_CHUNK_BYTES = 4 * 1024 * 1024  # 4 MiB raw (~5.3 MiB base64 JSON)


def _iso_now() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


class KernelExecutionError(RuntimeError):
    """Raised when remote kernel execution fails or disconnects."""


class ColabKernelClient:
    """Manages a remote Jupyter kernel on a Colab runtime proxy."""

    def __init__(
        self,
        proxy: RuntimeProxy,
        *,
        kernel_id: Optional[str] = None,
        session_id: Optional[str] = None,
        log_fn: Optional[Callable[[str], None]] = None,
    ):
        self.proxy = proxy
        self.base_url = proxy.url.rstrip("/")
        self.kernel_id = kernel_id
        self.session_id = session_id or str(uuid.uuid4())
        self._log = log_fn or (lambda _msg: None)
        self._ws = None
        self._headers = {
            "Accept": "application/json",
            "Content-Type": "application/json",
            "X-Colab-Client-Agent": CLIENT_AGENT,
            "X-Colab-Runtime-Proxy-Token": proxy.token,
            "Authorization": f"Bearer {proxy.token}",
        }

    def start(self, kernel_name: str = "python3", max_retries: int = 3) -> str:
        """Create (or verify existing) remote kernel and open the WebSocket channel."""
        if not self.kernel_id:
            url = f"{self.base_url}/api/kernels"
            last_err: Optional[Exception] = None
            for attempt in range(max_retries):
                try:
                    resp = requests.post(
                        url,
                        params={"colab-runtime-proxy-token": self.proxy.token},
                        headers=self._headers,
                        json={"name": kernel_name, "path": ""},
                        timeout=HTTP_TIMEOUT,
                    )
                    if not resp.ok:
                        raise ColabAPIError(
                            f"Failed to start kernel: HTTP {resp.status_code} {resp.text[:300]}",
                            status_code=resp.status_code,
                        )
                    self.kernel_id = resp.json()["id"]
                    break
                except (requests.RequestException, ColabAPIError) as exc:
                    last_err = exc
                    if attempt >= max_retries - 1:
                        raise
                    delay = 5 * (2 ** attempt)
                    self._log(f"Kernel startup retry in {delay}s: {exc}")
                    time.sleep(delay)
            if not self.kernel_id:
                raise KernelExecutionError(f"Could not start kernel: {last_err}")

        self._connect_ws(max_retries=max_retries)
        return self.kernel_id

    def _ws_url(self) -> str:
        ws_base = "wss://" + self.base_url.removeprefix("https://")
        if self.base_url.startswith("http://"):
            ws_base = "ws://" + self.base_url.removeprefix("http://")
        qs = urlencode(
            {
                "session_id": self.session_id,
                "colab-runtime-proxy-token": self.proxy.token,
            }
        )
        return f"{ws_base}/api/kernels/{self.kernel_id}/channels?{qs}"

    def _connect_ws(self, max_retries: int = 3) -> None:
        ws_url = self._ws_url()
        headers = {
            "X-Colab-Client-Agent": CLIENT_AGENT,
            "X-Colab-Runtime-Proxy-Token": self.proxy.token,
        }
        last_err: Optional[Exception] = None
        for attempt in range(max_retries):
            try:
                self._ws = ws_connect(
                    ws_url,
                    additional_headers=headers,
                    open_timeout=30,
                    close_timeout=10,
                    ping_interval=20,
                    ping_timeout=20,
                    max_size=64 * 1024 * 1024,
                )
                return
            except Exception as exc:
                last_err = exc
                if attempt >= max_retries - 1:
                    raise KernelExecutionError(f"Kernel WebSocket connect failed: {exc}") from exc
                delay = 4 * (2 ** attempt)
                self._log(f"Kernel WS retry in {delay}s: {exc}")
                time.sleep(delay)
        raise KernelExecutionError(f"Kernel WebSocket failed: {last_err}")

    def close(self) -> None:
        if self._ws is not None:
            try:
                self._ws.close()
            except Exception:
                pass
            self._ws = None

    def execute(
        self,
        code: str,
        *,
        on_stdout: Optional[Callable[[str], None]] = None,
        on_stderr: Optional[Callable[[str], None]] = None,
        idle_timeout: float = 300.0,
        cancel_check: Optional[Callable[[], bool]] = None,
    ) -> Dict[str, Any]:
        """Execute Python code in the remote kernel and stream outputs.

        Returns a dict with ``status``, ``stdout``, ``stderr``, ``result``,
        ``error``. ``idle_timeout`` bounds silence between messages, so long
        renders that print progress periodically never time out.
        """
        if self._ws is None:
            self.start()

        msg_id = str(uuid.uuid4())
        msg = {
            "header": {
                "msg_id": msg_id,
                "username": "colab-render-farm",
                "session": self.session_id,
                "date": _iso_now(),
                "msg_type": "execute_request",
                "version": "5.3",
            },
            "parent_header": {},
            "metadata": {},
            "content": {
                "code": code,
                "silent": False,
                "store_history": False,
                "user_expressions": {},
                "allow_stdin": False,
                "stop_on_error": True,
            },
            "channel": "shell",
        }
        self._ws.send(json.dumps(msg))

        stdout_parts: List[str] = []
        stderr_parts: List[str] = []
        result_text = ""
        error_info: Optional[Dict[str, Any]] = None
        reply_status = "ok"
        got_idle = False
        got_reply = False
        last_msg_ts = time.monotonic()

        while not (got_idle and got_reply):
            if cancel_check and cancel_check():
                self.interrupt()
                raise KernelExecutionError("Cancelled by user.")

            if idle_timeout > 0 and (time.monotonic() - last_msg_ts) > idle_timeout:
                raise TimeoutError(
                    f"No output from Colab kernel for {idle_timeout:.0f}s."
                )

            try:
                raw = self._ws.recv(timeout=1.0)
            except TimeoutError:
                continue
            except ConnectionClosed as exc:
                raise KernelExecutionError(f"Colab kernel connection closed: {exc}") from exc

            last_msg_ts = time.monotonic()
            if isinstance(raw, bytes):
                # Default Jupyter binary message wraps JSON after offset table; skip if unsupported.
                continue
            try:
                incoming = json.loads(raw)
            except json.JSONDecodeError:
                continue

            msg_type = incoming.get("msg_type") or incoming.get("header", {}).get("msg_type", "")
            content = incoming.get("content") or {}
            parent_id = (incoming.get("parent_header") or {}).get("msg_id")

            # Kernel crash/restart events are broadcast with no parent.
            if msg_type == "status" and content.get("execution_state") in ("dead", "restarting"):
                raise KernelExecutionError(
                    f"Colab kernel became {content.get('execution_state')} during execution."
                )

            if parent_id != msg_id:
                continue

            if msg_type == "stream":
                text = content.get("text", "")
                if content.get("name") == "stderr":
                    stderr_parts.append(text)
                    if on_stderr:
                        on_stderr(text)
                else:
                    stdout_parts.append(text)
                    if on_stdout:
                        on_stdout(text)
            elif msg_type in ("execute_result", "display_data"):
                data = content.get("data") or {}
                txt = data.get("text/plain", "")
                if txt:
                    result_text = str(txt)
            elif msg_type == "error":
                error_info = {
                    "ename": content.get("ename", "Error"),
                    "evalue": content.get("evalue", ""),
                    "traceback": content.get("traceback", []),
                }
                reply_status = "error"
            elif msg_type == "status" and content.get("execution_state") == "idle":
                got_idle = True
            elif msg_type == "execute_reply":
                got_reply = True
                if content.get("status") == "error":
                    reply_status = "error"
                    if error_info is None:
                        error_info = {
                            "ename": content.get("ename", "Error"),
                            "evalue": content.get("evalue", ""),
                            "traceback": content.get("traceback", []),
                        }

        return {
            "status": reply_status,
            "stdout": "".join(stdout_parts),
            "stderr": "".join(stderr_parts),
            "result": result_text,
            "error": error_info,
        }

    def interrupt(self) -> None:
        if not self.kernel_id:
            return
        try:
            requests.post(
                f"{self.base_url}/api/kernels/{self.kernel_id}/interrupt",
                params={"colab-runtime-proxy-token": self.proxy.token},
                headers=self._headers,
                timeout=(10, 15),
            )
        except Exception:
            pass

    def upload_file_chunked(
        self,
        local_path: str,
        remote_path: str,
        *,
        chunk_bytes: int = DEFAULT_CHUNK_BYTES,
        on_progress: Optional[Callable[[int, int], None]] = None,
        cancel_check: Optional[Callable[[], bool]] = None,
    ) -> str:
        """Upload a file of any size to ``remote_path`` with SHA-256 verification.

        Small files upload in one ``PUT /api/contents`` call; larger files are
        uploaded in 4 MiB chunks and reassembled in the remote kernel.
        """
        total_size = os.path.getsize(local_path)
        h = hashlib.sha256()
        with open(local_path, "rb") as f:
            while True:
                buf = f.read(1024 * 1024)
                if not buf:
                    break
                h.update(buf)
        expected_sha = h.hexdigest()

        # Note: Colab Contents API roots paths relative to / (no leading slash) on the VM.
        remote_dir = os.path.dirname(remote_path).replace("\\", "/")
        if not remote_dir.startswith("/"):
            remote_dir = "/" + remote_dir
        remote_full = remote_path if remote_path.startswith("/") else "/" + remote_path

        self.execute(f"import os; os.makedirs({remote_dir!r}, exist_ok=True)")

        if total_size <= chunk_bytes:
            ColabClient.upload_file(self.proxy, local_path, remote_full.lstrip("/"))
            if on_progress:
                on_progress(total_size, total_size)
        else:
            tmp_dir = f"{remote_full}.parts"
            self.execute(
                f"import os, shutil; shutil.rmtree({tmp_dir!r}, ignore_errors=True); "
                f"os.makedirs({tmp_dir!r}, exist_ok=True)"
            )
            sent = 0
            idx = 0
            part_names: List[str] = []
            with open(local_path, "rb") as f:
                while True:
                    if cancel_check and cancel_check():
                        raise KernelExecutionError("Upload cancelled.")
                    chunk = f.read(chunk_bytes)
                    if not chunk:
                        break
                    part_name = f"part_{idx:05d}.bin"
                    part_remote = f"{tmp_dir}/{part_name}".lstrip("/")
                    ColabClient.upload_bytes(self.proxy, chunk, part_remote)
                    part_names.append(part_name)
                    sent += len(chunk)
                    idx += 1
                    if on_progress:
                        on_progress(sent, total_size)

            reassemble_code = f"""
import hashlib, os, shutil
parts_dir = {tmp_dir!r}
out_path = {remote_full!r}
parts = {part_names!r}
h = hashlib.sha256()
with open(out_path, 'wb') as out:
    for name in parts:
        p = os.path.join(parts_dir, name)
        with open(p, 'rb') as pf:
            data = pf.read()
        out.write(data)
        h.update(data)
shutil.rmtree(parts_dir, ignore_errors=True)
print('SHA256:' + h.hexdigest())
"""
            res = self.execute(reassemble_code)
            if res["status"] != "ok" or f"SHA256:{expected_sha}" not in res["stdout"]:
                raise KernelExecutionError(
                    f"Chunked upload integrity check failed: {res['stdout']} {res['stderr']} {res['error']}"
                )
            return expected_sha

        verify = self.execute(
            f"import hashlib\n"
            f"h = hashlib.sha256()\n"
            f"with open({remote_full!r}, 'rb') as f:\n"
            f"    for b in iter(lambda: f.read(1048576), b''): h.update(b)\n"
            f"print('SHA256:' + h.hexdigest())\n"
        )
        if verify["status"] != "ok" or f"SHA256:{expected_sha}" not in verify["stdout"]:
            raise KernelExecutionError(
                f"Upload integrity check failed: {verify['stdout']} {verify['error']}"
            )
        return expected_sha
