"""Pure-Python Google Colab REST client (Tunnel API + Public API fallback).

Implements the exact Google Colab wire protocol using ``requests`` (bundled
with Blender 5.1) with gentle pacing, ``Retry-After`` honoring, and exponential
backoff to avoid gateway timeouts and HTTP 429 rate limits.
"""

from __future__ import annotations

import base64
import json
import time
import uuid
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any, Callable, Dict, List, Optional
from urllib.parse import quote, urljoin, urlparse

import requests

COLAB_DOMAIN = "https://colab.research.google.com"
COLAB_PUBLIC_API = "https://colaboratory.googleapis.com"
TUN_ENDPOINT = "/tun/m"
XSSI_PREFIX = ")]}'\n"
CLIENT_AGENT = "colab-cli"

HIGH_MEM_ONLY_ACCELERATORS = frozenset({"L4", "V5E1", "V6E1"})
RETRYABLE_STATUS_CODES = frozenset({429, 502, 503, 504})
DEFAULT_TIMEOUT = (30, 120)
CONTENTS_TIMEOUT = (30, 300)


class ColabAPIError(RuntimeError):
    """Raised when a Google Colab REST API request fails."""

    def __init__(self, message: str, status_code: Optional[int] = None, body: str = ""):
        super().__init__(message)
        self.status_code = status_code
        self.body = body


class TooManyAssignmentsError(ColabAPIError):
    """Raised when the account has reached its concurrent Colab runtime limit (HTTP 412)."""


def uuid_to_web_safe_nbh(uuid_val: uuid.UUID) -> str:
    """Encode a notebook UUID into Colab's 44-char ``nbh`` query parameter."""
    s = str(uuid_val).replace("-", "_")
    return s + ("." * max(0, 44 - len(s)))


def resolve_variant_and_shape(
    accelerator: str, high_mem: bool = False
) -> tuple[str, str, int]:
    """Return ``(variant, normalized_accelerator, shape_int)`` for Colab assign."""
    acc = (accelerator or "T4").upper()
    if acc in ("CPU", "NONE", ""):
        variant = "DEFAULT"
        norm_acc = "NONE"
    elif acc in ("V5E1", "V6E1"):
        variant = "TPU"
        norm_acc = acc
    else:
        variant = "GPU"
        norm_acc = acc

    shape = 1 if (high_mem and norm_acc not in HIGH_MEM_ONLY_ACCELERATORS) else 0
    return variant, norm_acc, shape


def strip_xssi(text: str) -> str:
    if text.startswith(XSSI_PREFIX):
        return text[len(XSSI_PREFIX):]
    return text


def _retry_delay_seconds(resp: Optional[requests.Response], attempt: int, base: float = 12.0) -> float:
    if resp is not None:
        ra = resp.headers.get("Retry-After")
        if ra:
            try:
                return max(10.0, float(ra))
            except ValueError:
                pass
    return min(120.0, base * (2 ** attempt))


@dataclass
class CcuInfo:
    current_balance: float
    consumption_rate_hourly: float
    assignments_count: int


@dataclass
class RuntimeProxy:
    url: str
    token: str
    expires_in_seconds: int = 3600

    @property
    def expires_at(self) -> float:
        return time.time() + self.expires_in_seconds


@dataclass
class ColabAssignment:
    endpoint: str
    accelerator: str
    variant: Any
    machine_shape: Any
    proxy: RuntimeProxy


class ColabClient:
    """Client for one authenticated Google Colab account."""

    def __init__(
        self,
        token_provider: Callable[[bool], str],
        *,
        use_public_api: bool = False,
        domain: str = COLAB_DOMAIN,
        public_api: str = COLAB_PUBLIC_API,
        min_request_interval: float = 1.0,
        log_fn: Optional[Callable[[str], None]] = None,
    ):
        self._token_provider = token_provider
        self.use_public_api = use_public_api
        self.domain = domain.rstrip("/")
        self.public_api = public_api.rstrip("/")
        self._min_interval = min_request_interval
        self._last_request_ts = 0.0
        self._log = log_fn or (lambda _msg: None)
        self._session = requests.Session()

    def close(self) -> None:
        self._session.close()

    def _pace(self) -> None:
        if self._min_interval <= 0:
            return
        elapsed = time.monotonic() - self._last_request_ts
        if elapsed < self._min_interval:
            time.sleep(self._min_interval - elapsed)
        self._last_request_ts = time.monotonic()

    def _request(
        self,
        url: str,
        method: str = "GET",
        *,
        params: Optional[Dict[str, str]] = None,
        headers: Optional[Dict[str, str]] = None,
        data: Any = None,
        json_data: Any = None,
        timeout: tuple[int, int] = DEFAULT_TIMEOUT,
        max_retries: int = 3,
        expect_json: bool = True,
    ) -> Any:
        parsed = urlparse(url)
        colab_host = urlparse(self.domain).hostname
        req_params = dict(params or {})
        if parsed.hostname == colab_host:
            req_params.setdefault("authuser", "0")

        # Some Google frontends reject body-less POSTs with 411 Length Required.
        if method.upper() == "POST" and data is None and json_data is None:
            data = b"{}"

        refreshed_once = False
        last_err: Optional[Exception] = None

        for attempt in range(max_retries + 1):
            self._pace()
            token = self._token_provider(refreshed_once)
            req_headers = {
                "Accept": "application/json",
                "X-Colab-Client-Agent": CLIENT_AGENT,
                "Authorization": f"Bearer {token}",
            }
            if headers:
                req_headers.update(headers)

            try:
                resp = self._session.request(
                    method,
                    url,
                    params=req_params,
                    headers=req_headers,
                    data=data,
                    json=json_data,
                    timeout=timeout,
                )
            except requests.RequestException as exc:
                last_err = exc
                if attempt >= max_retries:
                    raise ColabAPIError(f"Network error calling {method} {url}: {exc}") from exc
                delay = _retry_delay_seconds(None, attempt)
                self._log(f"Colab network error, retrying in {delay:.0f}s: {exc}")
                time.sleep(delay)
                continue

            if resp.status_code == 401 and not refreshed_once:
                refreshed_once = True
                continue

            if resp.status_code in RETRYABLE_STATUS_CODES and attempt < max_retries:
                delay = _retry_delay_seconds(resp, attempt)
                self._log(f"Colab HTTP {resp.status_code}, backing off {delay:.0f}s...")
                time.sleep(delay)
                continue

            if resp.status_code == 412:
                raise TooManyAssignmentsError(
                    "Account already has the maximum number of active Colab runtimes (HTTP 412).",
                    status_code=412,
                    body=resp.text,
                )

            if not resp.ok:
                raise ColabAPIError(
                    f"Colab API {method} {parsed.path} failed: HTTP {resp.status_code} {resp.reason}",
                    status_code=resp.status_code,
                    body=resp.text[:800],
                )

            if not expect_json:
                return resp.text
            body = strip_xssi(resp.text).strip()
            if not body:
                return None
            return json.loads(body)

        raise ColabAPIError(f"Colab API request exhausted retries: {last_err}")

    # ------------------------------------------------------------------
    # Account & Assignment API
    # ------------------------------------------------------------------

    def get_ccu_info(self) -> CcuInfo:
        url = urljoin(self.domain + "/", f"{TUN_ENDPOINT.lstrip('/')}/ccu-info")
        data = self._request(url) or {}
        return CcuInfo(
            current_balance=float(data.get("currentBalance", 0.0)),
            consumption_rate_hourly=float(data.get("consumptionRateHourly", 0.0)),
            assignments_count=int(data.get("assignmentsCount", 0)),
        )

    def list_assignments(self) -> List[ColabAssignment]:
        if self.use_public_api:
            return self._list_assignments_public()
        return self._list_assignments_tunnel()

    def _list_assignments_tunnel(self) -> List[ColabAssignment]:
        url = urljoin(self.domain + "/", f"{TUN_ENDPOINT.lstrip('/')}/assignments")
        data = self._request(url) or {}
        out: List[ColabAssignment] = []
        for item in data.get("assignments", []) or []:
            rpi = item.get("runtimeProxyInfo") or {}
            out.append(
                ColabAssignment(
                    endpoint=item.get("endpoint", ""),
                    accelerator=str(item.get("accelerator", "NONE")),
                    variant=item.get("variant", 0),
                    machine_shape=item.get("machineShape", 0),
                    proxy=RuntimeProxy(
                        url=rpi.get("url", ""),
                        token=rpi.get("token", ""),
                        expires_in_seconds=int(rpi.get("tokenExpiresInSeconds", 3600)),
                    ),
                )
            )
        return out

    def _list_assignments_public(self) -> List[ColabAssignment]:
        url = urljoin(self.public_api + "/", "v1beta/runtimes")
        data = self._request(url) or {}
        out: List[ColabAssignment] = []
        for r in data.get("runtimes", []) or []:
            ci = r.get("connectionInfo") or {}
            spec = r.get("runtimeSpec") or {}
            expires_in = 3600
            exp_str = ci.get("expireTime", "")
            if exp_str:
                try:
                    dt = datetime.fromisoformat(exp_str.replace("Z", "+00:00"))
                    expires_in = max(0, int((dt - datetime.now(timezone.utc)).total_seconds()))
                except Exception:
                    pass
            out.append(
                ColabAssignment(
                    endpoint=ci.get("endpoint") or r.get("name", "").removeprefix("runtimes/"),
                    accelerator=str(spec.get("accelerator", "NONE")),
                    variant=spec.get("variant", "VARIANT_CPU"),
                    machine_shape=spec.get("shape", "SHAPE_STANDARD"),
                    proxy=RuntimeProxy(
                        url=ci.get("url", ""),
                        token=ci.get("token", ""),
                        expires_in_seconds=expires_in,
                    ),
                )
            )
        return out

    def probe_api_access(self) -> tuple[bool, bool]:
        """Return ``(tunnel_ok, public_ok)`` for this account."""
        tun_ok = False
        pub_ok = False
        try:
            self._list_assignments_tunnel()
            tun_ok = True
        except Exception:
            pass
        try:
            self._list_assignments_public()
            pub_ok = True
        except Exception:
            pass
        return tun_ok, pub_ok

    def assign(
        self,
        *,
        accelerator: str = "T4",
        high_mem: bool = False,
        notebook_hash: Optional[uuid.UUID] = None,
        max_retries: int = 3,
    ) -> ColabAssignment:
        """Allocate a fresh Colab runtime (or return an already-assigned one for ``nbh``)."""
        nbh = notebook_hash or uuid.uuid4()
        variant, norm_acc, shape = resolve_variant_and_shape(accelerator, high_mem=high_mem)
        url = urljoin(self.domain + "/", f"{TUN_ENDPOINT.lstrip('/')}/assign")
        params: Dict[str, str] = {
            "nbh": uuid_to_web_safe_nbh(nbh),
            "variant": variant,
            "accelerator": norm_acc,
        }
        if shape == 1:
            params["shape"] = "hm"

        get_resp = self._request(url, method="GET", params=params, max_retries=max_retries)
        if not get_resp:
            raise ColabAPIError("Empty response from Colab assign endpoint.")

        # Already assigned.
        if "runtimeProxyInfo" in get_resp and "endpoint" in get_resp:
            return self._parse_assignment_response(get_resp, norm_acc, variant, shape)

        xsrf_token = get_resp.get("token", "")
        if not xsrf_token:
            raise ColabAPIError(f"Colab assign GET did not return XSRF token: {get_resp}")

        for attempt in range(max_retries + 1):
            try:
                post_resp = self._request(
                    url,
                    method="POST",
                    params=params,
                    headers={"X-Goog-Colab-Token": xsrf_token},
                    timeout=(30, 180),
                    max_retries=1,
                )
                return self._parse_assignment_response(post_resp, norm_acc, variant, shape)
            except TooManyAssignmentsError:
                raise
            except ColabAPIError as exc:
                if exc.status_code not in RETRYABLE_STATUS_CODES or attempt >= max_retries:
                    raise
                delay = _retry_delay_seconds(None, attempt, base=12.0)
                self._log(f"Runtime assignment transient error ({exc.status_code}); reconciling in {delay:.0f}s...")
                time.sleep(delay)
                check = self._request(url, method="GET", params=params, max_retries=1)
                if check and "runtimeProxyInfo" in check and "endpoint" in check:
                    return self._parse_assignment_response(check, norm_acc, variant, shape)
                if check and check.get("token"):
                    xsrf_token = check["token"]

        raise ColabAPIError("Failed to assign Colab runtime after retries.")

    @staticmethod
    def _parse_assignment_response(
        data: Dict[str, Any], norm_acc: str, variant: str, shape: int
    ) -> ColabAssignment:
        rpi = data.get("runtimeProxyInfo") or {}
        if not rpi.get("url") or not rpi.get("token"):
            raise ColabAPIError(f"Invalid assignment proxy info: {data}")
        return ColabAssignment(
            endpoint=data.get("endpoint", ""),
            accelerator=str(data.get("accelerator", norm_acc)),
            variant=data.get("variant", variant),
            machine_shape=shape,
            proxy=RuntimeProxy(
                url=rpi["url"].rstrip("/"),
                token=rpi["token"],
                expires_in_seconds=int(rpi.get("tokenExpiresInSeconds", 3600)),
            ),
        )

    def unassign(self, endpoint: str) -> None:
        """Release/terminate an active Colab runtime."""
        if not endpoint:
            return
        url = urljoin(self.domain + "/", f"{TUN_ENDPOINT.lstrip('/')}/unassign/{endpoint}")
        get_resp = self._request(url, method="GET", max_retries=2)
        xsrf = (get_resp or {}).get("token", "")
        headers = {"X-Goog-Colab-Token": xsrf} if xsrf else {}
        self._request(url, method="POST", headers=headers, max_retries=2)

    # ------------------------------------------------------------------
    # Runtime Contents API (file transfer to/from the VM)
    # ------------------------------------------------------------------

    @staticmethod
    def contents_request(
        proxy: RuntimeProxy,
        method: str,
        remote_path: str,
        *,
        params: Optional[Dict[str, str]] = None,
        json_data: Optional[Dict[str, Any]] = None,
        timeout: tuple[int, int] = CONTENTS_TIMEOUT,
    ) -> Any:
        quoted = quote(remote_path.strip("/"), safe="/")
        url = f"{proxy.url.rstrip('/')}/api/contents/{quoted}"
        req_params = {"authuser": "0", "colab-runtime-proxy-token": proxy.token}
        if params:
            req_params.update(params)
        resp = requests.request(
            method,
            url,
            params=req_params,
            json=json_data,
            headers={"X-Colab-Client-Agent": CLIENT_AGENT},
            timeout=timeout,
        )
        if resp.status_code == 404:
            raise FileNotFoundError(f"Remote file not found: {remote_path}")
        if not resp.ok:
            raise ColabAPIError(
                f"Contents {method} {remote_path} failed: HTTP {resp.status_code}",
                status_code=resp.status_code,
                body=resp.text[:500],
            )
        if method.upper() == "DELETE":
            return None
        return resp.json()

    @classmethod
    def upload_bytes(cls, proxy: RuntimeProxy, data: bytes, remote_path: str) -> None:
        b64 = base64.b64encode(data).decode("ascii")
        filename = remote_path.rsplit("/", 1)[-1]
        payload = {
            "name": filename,
            "path": remote_path.lstrip("/"),
            "type": "file",
            "format": "base64",
            "content": b64,
            "chunk": 1,
        }
        cls.contents_request(proxy, "PUT", remote_path, json_data=payload)

    @classmethod
    def upload_file(cls, proxy: RuntimeProxy, local_path: str, remote_path: str) -> None:
        with open(local_path, "rb") as f:
            cls.upload_bytes(proxy, f.read(), remote_path)

    @classmethod
    def download_bytes(cls, proxy: RuntimeProxy, remote_path: str) -> bytes:
        data = cls.contents_request(proxy, "GET", remote_path, params={"content": "1"})
        if data.get("type") == "directory":
            raise IsADirectoryError(f"Remote path is a directory: {remote_path}")
        content = data.get("content", "")
        fmt = data.get("format")
        if fmt == "base64":
            return base64.b64decode(content)
        if fmt == "json":
            return json.dumps(content, indent=2).encode("utf-8")
        return str(content).encode("utf-8")

    @classmethod
    def download_file(cls, proxy: RuntimeProxy, remote_path: str, local_path: str) -> None:
        raw = cls.download_bytes(proxy, remote_path)
        with open(local_path, "wb") as f:
            f.write(raw)

    @classmethod
    def delete_file(cls, proxy: RuntimeProxy, remote_path: str) -> None:
        try:
            cls.contents_request(proxy, "DELETE", remote_path)
        except FileNotFoundError:
            pass
