"""Multi-account Google OAuth2 authentication manager for Colab Render Farm.

Supports storing 1 or more independent Google accounts simultaneously using
pure Python + ``requests`` (bundled with Blender 5.1), with automatic token
refresh and two OAuth sign-in flows:

1. Remote copy-paste flow (default): uses the public installed-app client
   configuration shipped with ``google-colab-cli`` and its registered HTTPS
   landing page (``REMOTE_REDIRECT_URI``) so users never hit localhost port
   conflicts or Google's blocked OOB flow.
2. Loopback flow (custom ``client_secret.json``): opens a temporary local HTTP
   callback server on ``127.0.0.1`` with PKCE (S256).
"""

from __future__ import annotations

import base64
import hashlib
import http.server
import json
import os
import secrets
import stat
import threading
import time
import urllib.parse
import webbrowser
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import requests

# Official public desktop OAuth client used by google-colab-cli (Cloud SDK).
DEFAULT_OAUTH_CLIENT = {
    "client_id": "764086051850-6qr4p6gpi6hn506pt8ejuq83di341hur.apps.googleusercontent.com",
    "client_secret": "d-FL95Q19q7MQmFpd7hHD0Ty",
    "auth_uri": "https://accounts.google.com/o/oauth2/auth",
    "token_uri": "https://oauth2.googleapis.com/token",
}

REMOTE_REDIRECT_URI = "https://sdk.cloud.google.com/applicationdefaultauthcode.html"
USERINFO_URL = "https://openidconnect.googleapis.com/v1/userinfo"
TOKEN_INFO_URL = "https://oauth2.googleapis.com/tokeninfo"

COLAB_SCOPES = [
    "openid",
    "https://www.googleapis.com/auth/userinfo.profile",
    "https://www.googleapis.com/auth/userinfo.email",
    "https://www.googleapis.com/auth/cloud-platform",
    "https://www.googleapis.com/auth/colaboratory",
    "https://www.googleapis.com/auth/drive.file",
]

REQUEST_TIMEOUT = (20, 60)


class AuthError(RuntimeError):
    """Raised when Google OAuth authentication or token refresh fails."""


def default_storage_dir() -> Path:
    """Return the default persistent directory for account tokens and state."""
    env_override = os.environ.get("COLAB_RENDER_FARM_DIR")
    if env_override:
        return Path(env_override)
    appdata = os.environ.get("APPDATA")
    if appdata:
        return Path(appdata) / "BlenderColabRender"
    return Path.home() / ".config" / "blender-colab-render"


def _restrict_file_permissions(path: Path) -> None:
    try:
        os.chmod(path, stat.S_IRUSR | stat.S_IWUSR)
    except OSError:
        pass


def _account_id_for_email(email: str) -> str:
    return hashlib.sha256(email.strip().lower().encode("utf-8")).hexdigest()[:16]


def _pkce_pair() -> Tuple[str, str]:
    verifier = secrets.token_urlsafe(48)
    digest = hashlib.sha256(verifier.encode("ascii")).digest()
    challenge = base64.urlsafe_b64encode(digest).rstrip(b"=").decode("ascii")
    return verifier, challenge


def load_oauth_client(client_json_path: Optional[str] = None) -> Dict[str, str]:
    """Load an OAuth client dict from a custom JSON file or the default client."""
    if client_json_path:
        p = Path(client_json_path).expanduser()
        if not p.is_file():
            raise AuthError(f"OAuth client JSON not found: {p}")
        data = json.loads(p.read_text(encoding="utf-8"))
        section = data.get("installed") or data.get("web") or data
        client_id = section.get("client_id")
        if not client_id:
            raise AuthError(f"Missing client_id in OAuth client JSON: {p}")
        return {
            "client_id": client_id,
            "client_secret": section.get("client_secret", ""),
            "auth_uri": section.get("auth_uri", DEFAULT_OAUTH_CLIENT["auth_uri"]),
            "token_uri": section.get("token_uri", DEFAULT_OAUTH_CLIENT["token_uri"]),
        }
    return dict(DEFAULT_OAUTH_CLIENT)


@dataclass
class PendingAuthFlow:
    """In-flight OAuth2 authorization awaiting user consent code."""

    state: str
    auth_url: str
    redirect_uri: str
    code_verifier: str
    client: Dict[str, str]
    label: str = ""
    created_at: float = field(default_factory=time.time)


@dataclass
class AccountRecord:
    """Persisted Google account credentials and metadata."""

    account_id: str
    email: str
    name: str
    label: str
    access_token: str
    refresh_token: str
    token_uri: str
    client_id: str
    client_secret: str
    scopes: List[str]
    expiry: float  # Unix timestamp (UTC)
    enabled: bool = True
    use_public_api: bool = False
    last_balance: Optional[float] = None
    last_rate: Optional[float] = None
    last_assignments: Optional[int] = None
    last_checked: float = 0.0
    last_error: str = ""

    def is_token_expired(self, skew_seconds: float = 120.0) -> bool:
        return not self.access_token or time.time() >= (self.expiry - skew_seconds)

    def to_dict(self) -> Dict:
        return {
            "account_id": self.account_id,
            "email": self.email,
            "name": self.name,
            "label": self.label,
            "access_token": self.access_token,
            "refresh_token": self.refresh_token,
            "token_uri": self.token_uri,
            "client_id": self.client_id,
            "client_secret": self.client_secret,
            "scopes": self.scopes,
            "expiry": self.expiry,
            "enabled": self.enabled,
            "use_public_api": self.use_public_api,
            "last_balance": self.last_balance,
            "last_rate": self.last_rate,
            "last_assignments": self.last_assignments,
            "last_checked": self.last_checked,
            "last_error": self.last_error,
        }

    @classmethod
    def from_dict(cls, data: Dict) -> "AccountRecord":
        email = data.get("email", "")
        return cls(
            account_id=data.get("account_id") or _account_id_for_email(email),
            email=email,
            name=data.get("name", ""),
            label=data.get("label", "") or email,
            access_token=data.get("access_token", ""),
            refresh_token=data.get("refresh_token", ""),
            token_uri=data.get("token_uri", DEFAULT_OAUTH_CLIENT["token_uri"]),
            client_id=data.get("client_id", DEFAULT_OAUTH_CLIENT["client_id"]),
            client_secret=data.get("client_secret", DEFAULT_OAUTH_CLIENT["client_secret"]),
            scopes=list(data.get("scopes") or []),
            expiry=float(data.get("expiry", 0.0)),
            enabled=bool(data.get("enabled", True)),
            use_public_api=bool(data.get("use_public_api", False)),
            last_balance=data.get("last_balance"),
            last_rate=data.get("last_rate"),
            last_assignments=data.get("last_assignments"),
            last_checked=float(data.get("last_checked", 0.0)),
            last_error=data.get("last_error", ""),
        )


def _fetch_userinfo(access_token: str) -> Tuple[str, str]:
    """Return ``(email, name)`` for the authenticated Google user."""
    resp = requests.get(
        USERINFO_URL,
        headers={"Authorization": f"Bearer {access_token}"},
        timeout=REQUEST_TIMEOUT,
    )
    if resp.ok:
        data = resp.json()
        return data.get("email", ""), data.get("name", "")
    # Fallback to tokeninfo
    ti = requests.get(
        TOKEN_INFO_URL,
        params={"access_token": access_token},
        timeout=REQUEST_TIMEOUT,
    )
    if ti.ok:
        data = ti.json()
        return data.get("email", ""), ""
    raise AuthError(f"Failed to fetch Google user profile (HTTP {resp.status_code})")


def _parse_token_response(data: Dict, fallback_refresh: str = "") -> Tuple[str, str, float, List[str]]:
    access_token = data.get("access_token", "")
    if not access_token:
        raise AuthError(f"OAuth response missing access_token: {data}")
    refresh_token = data.get("refresh_token") or fallback_refresh
    expires_in = float(data.get("expires_in", 3600))
    expiry = time.time() + expires_in
    raw_scope = data.get("scope", "")
    scopes = raw_scope.split() if isinstance(raw_scope, str) else list(raw_scope or [])
    return access_token, refresh_token, expiry, scopes


class AccountStore:
    """Thread-safe persistent store managing 1 or more Google Colab accounts."""

    def __init__(self, base_dir: Optional[Path] = None):
        self.base_dir = Path(base_dir) if base_dir else default_storage_dir()
        self.accounts_dir = self.base_dir / "accounts"
        self._lock = threading.RLock()
        self._pending: Optional[PendingAuthFlow] = None

    def _ensure_dirs(self) -> None:
        self.accounts_dir.mkdir(parents=True, exist_ok=True)

    def _account_path(self, account_id: str) -> Path:
        safe = "".join(c for c in account_id if c.isalnum() or c in "-_")
        return self.accounts_dir / f"{safe}.json"

    def list_accounts(self) -> List[AccountRecord]:
        with self._lock:
            if not self.accounts_dir.is_dir():
                return []
            items: List[AccountRecord] = []
            for p in sorted(self.accounts_dir.glob("*.json")):
                try:
                    data = json.loads(p.read_text(encoding="utf-8"))
                    items.append(AccountRecord.from_dict(data))
                except Exception:
                    continue
            return items

    def get_account(self, account_id: str) -> Optional[AccountRecord]:
        with self._lock:
            p = self._account_path(account_id)
            if not p.is_file():
                return None
            return AccountRecord.from_dict(json.loads(p.read_text(encoding="utf-8")))

    def save_account(self, record: AccountRecord) -> None:
        with self._lock:
            self._ensure_dirs()
            p = self._account_path(record.account_id)
            tmp = p.with_suffix(".tmp")
            tmp.write_text(json.dumps(record.to_dict(), indent=2), encoding="utf-8")
            _restrict_file_permissions(tmp)
            os.replace(tmp, p)
            _restrict_file_permissions(p)

    def remove_account(self, account_id: str) -> bool:
        with self._lock:
            p = self._account_path(account_id)
            if p.is_file():
                p.unlink()
                return True
            return False

    def set_enabled(self, account_id: str, enabled: bool) -> None:
        with self._lock:
            rec = self.get_account(account_id)
            if rec:
                rec.enabled = bool(enabled)
                self.save_account(rec)

    def update_status(
        self,
        account_id: str,
        *,
        balance: Optional[float] = None,
        rate: Optional[float] = None,
        assignments: Optional[int] = None,
        error: str = "",
        use_public_api: Optional[bool] = None,
    ) -> None:
        with self._lock:
            rec = self.get_account(account_id)
            if not rec:
                return
            if balance is not None:
                rec.last_balance = balance
            if rate is not None:
                rec.last_rate = rate
            if assignments is not None:
                rec.last_assignments = assignments
            if use_public_api is not None:
                rec.use_public_api = use_public_api
            rec.last_error = error
            rec.last_checked = time.time()
            self.save_account(rec)

    # ------------------------------------------------------------------
    # OAuth2 Flows
    # ------------------------------------------------------------------

    def start_remote_login(
        self,
        *,
        client_json_path: Optional[str] = None,
        label: str = "",
        open_browser: bool = True,
    ) -> PendingAuthFlow:
        """Start the copy-paste OAuth2 flow and optionally open the browser."""
        client = load_oauth_client(client_json_path)
        state = secrets.token_urlsafe(24)
        verifier, challenge = _pkce_pair()
        params = {
            "response_type": "code",
            "client_id": client["client_id"],
            "redirect_uri": REMOTE_REDIRECT_URI,
            "scope": " ".join(COLAB_SCOPES),
            "state": state,
            "access_type": "offline",
            "prompt": "select_account consent",
            "token_usage": "remote",
            "code_challenge": challenge,
            "code_challenge_method": "S256",
        }
        auth_url = f"{client['auth_uri']}?{urllib.parse.urlencode(params)}"
        flow = PendingAuthFlow(
            state=state,
            auth_url=auth_url,
            redirect_uri=REMOTE_REDIRECT_URI,
            code_verifier=verifier,
            client=client,
            label=label.strip(),
        )
        with self._lock:
            self._pending = flow
        if open_browser:
            try:
                webbrowser.open(auth_url)
            except Exception:
                pass
        return flow

    def get_pending_flow(self) -> Optional[PendingAuthFlow]:
        with self._lock:
            return self._pending

    def cancel_pending_flow(self) -> None:
        with self._lock:
            self._pending = None

    def complete_remote_login(self, raw_code: str) -> AccountRecord:
        """Exchange the pasted authorization code (or full redirect URL) for tokens."""
        with self._lock:
            flow = self._pending
        if flow is None:
            raise AuthError("No active Google login flow. Click 'Add Google Account' first.")

        code = raw_code.strip()
        if "code=" in code and (code.startswith("http://") or code.startswith("https://") or "?" in code):
            parsed = urllib.parse.urlparse(code)
            qs = urllib.parse.parse_qs(parsed.query)
            code = (qs.get("code") or [""])[0].strip()
        if not code:
            raise AuthError("Authorization code is empty.")

        record = self._exchange_code_for_account(
            code=code,
            redirect_uri=flow.redirect_uri,
            code_verifier=flow.code_verifier,
            client=flow.client,
            label=flow.label,
        )
        with self._lock:
            self._pending = None
        return record

    def login_loopback(
        self,
        *,
        client_json_path: str,
        label: str = "",
        timeout_seconds: float = 180.0,
    ) -> AccountRecord:
        """Run a loopback ``127.0.0.1`` OAuth2 flow for a custom client_secret.json."""
        client = load_oauth_client(client_json_path)
        state = secrets.token_urlsafe(24)
        verifier, challenge = _pkce_pair()
        result: Dict[str, str] = {}
        done = threading.Event()

        class Handler(http.server.BaseHTTPRequestHandler):
            def do_GET(self):  # noqa: N802
                parsed = urllib.parse.urlparse(self.path)
                qs = urllib.parse.parse_qs(parsed.query)
                if "error" in qs:
                    result["error"] = qs["error"][0]
                elif qs.get("state", [""])[0] != state:
                    result["error"] = "OAuth state mismatch."
                elif "code" in qs:
                    result["code"] = qs["code"][0]
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.end_headers()
                ok = "code" in result
                body = (
                    "<h2>Colab Render Farm: Login complete!</h2>"
                    "<p>You can close this tab and return to Blender.</p>"
                    if ok
                    else f"<h2>Login failed</h2><p>{result.get('error', 'Unknown error')}</p>"
                )
                self.wfile.write(body.encode("utf-8"))
                done.set()

            def log_message(self, format, *args):  # noqa: A002
                return

        server = http.server.HTTPServer(("127.0.0.1", 0), Handler)
        port = server.server_address[1]
        redirect_uri = f"http://127.0.0.1:{port}/"
        params = {
            "response_type": "code",
            "client_id": client["client_id"],
            "redirect_uri": redirect_uri,
            "scope": " ".join(COLAB_SCOPES),
            "state": state,
            "access_type": "offline",
            "prompt": "select_account consent",
            "code_challenge": challenge,
            "code_challenge_method": "S256",
        }
        auth_url = f"{client['auth_uri']}?{urllib.parse.urlencode(params)}"
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            webbrowser.open(auth_url)
            if not done.wait(timeout=timeout_seconds):
                raise AuthError("Timed out waiting for Google sign-in in browser.")
        finally:
            server.shutdown()
            server.server_close()

        if "error" in result:
            raise AuthError(f"Google login error: {result['error']}")
        return self._exchange_code_for_account(
            code=result["code"],
            redirect_uri=redirect_uri,
            code_verifier=verifier,
            client=client,
            label=label.strip(),
        )

    def _exchange_code_for_account(
        self,
        *,
        code: str,
        redirect_uri: str,
        code_verifier: str,
        client: Dict[str, str],
        label: str,
    ) -> AccountRecord:
        payload = {
            "code": code,
            "client_id": client["client_id"],
            "redirect_uri": redirect_uri,
            "grant_type": "authorization_code",
            "code_verifier": code_verifier,
        }
        if client.get("client_secret"):
            payload["client_secret"] = client["client_secret"]

        resp = requests.post(client["token_uri"], data=payload, timeout=REQUEST_TIMEOUT)
        if not resp.ok:
            raise AuthError(
                f"Token exchange failed (HTTP {resp.status_code}): {resp.text[:400]}"
            )
        access_token, refresh_token, expiry, scopes = _parse_token_response(resp.json())
        email, name = _fetch_userinfo(access_token)
        if not email:
            raise AuthError("Authenticated token did not return an email address.")

        record = AccountRecord(
            account_id=_account_id_for_email(email),
            email=email,
            name=name,
            label=label or email,
            access_token=access_token,
            refresh_token=refresh_token,
            token_uri=client["token_uri"],
            client_id=client["client_id"],
            client_secret=client.get("client_secret", ""),
            scopes=scopes,
            expiry=expiry,
            enabled=True,
        )
        self.save_account(record)
        return record

    def import_authorized_user_json(self, token_json: str, label: str = "") -> AccountRecord:
        """Import a Google authorized-user JSON (e.g., from google-colab-cli or ADC)."""
        data = json.loads(token_json)
        client_id = data.get("client_id") or DEFAULT_OAUTH_CLIENT["client_id"]
        client_secret = data.get("client_secret") or ""
        if not client_secret and client_id == DEFAULT_OAUTH_CLIENT["client_id"]:
            client_secret = DEFAULT_OAUTH_CLIENT["client_secret"]
        token_uri = data.get("token_uri") or DEFAULT_OAUTH_CLIENT["token_uri"]
        refresh_token = data.get("refresh_token", "")
        access_token = data.get("token") or data.get("access_token") or ""
        scopes = list(data.get("scopes") or [])

        record = AccountRecord(
            account_id="",
            email="",
            name="",
            label=label.strip(),
            access_token=access_token,
            refresh_token=refresh_token,
            token_uri=token_uri,
            client_id=client_id,
            client_secret=client_secret,
            scopes=scopes,
            expiry=0.0 if not access_token else time.time() + 60.0,
            enabled=True,
        )
        token = self._refresh_record(record) if refresh_token else access_token
        if not token:
            raise AuthError("Imported JSON has neither refresh_token nor access_token.")
        email, name = _fetch_userinfo(token)
        if not email:
            raise AuthError("Imported token could not verify account email.")
        record.email = email
        record.name = name
        record.account_id = _account_id_for_email(email)
        record.label = label.strip() or email
        self.save_account(record)
        return record

    def _refresh_record(self, record: AccountRecord) -> str:
        if not record.refresh_token:
            raise AuthError(
                f"Account {record.email or record.label} has no refresh token; please sign in again."
            )
        payload = {
            "client_id": record.client_id,
            "refresh_token": record.refresh_token,
            "grant_type": "refresh_token",
        }
        if record.client_secret:
            payload["client_secret"] = record.client_secret

        resp = requests.post(record.token_uri, data=payload, timeout=REQUEST_TIMEOUT)
        if not resp.ok:
            raise AuthError(
                f"Token refresh failed for {record.email} (HTTP {resp.status_code}): {resp.text[:300]}"
            )
        access_token, refresh_token, expiry, scopes = _parse_token_response(
            resp.json(), fallback_refresh=record.refresh_token
        )
        record.access_token = access_token
        record.refresh_token = refresh_token
        record.expiry = expiry
        if scopes:
            record.scopes = scopes
        return access_token

    def get_valid_access_token(self, account_id: str, force_refresh: bool = False) -> str:
        """Return a valid Bearer access token for ``account_id``, refreshing if needed."""
        with self._lock:
            record = self.get_account(account_id)
            if record is None:
                raise AuthError(f"Unknown account id: {account_id}")
            if force_refresh or record.is_token_expired():
                token = self._refresh_record(record)
                self.save_account(record)
                return token
            return record.access_token
