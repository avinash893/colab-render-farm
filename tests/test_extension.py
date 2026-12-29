"""Unit tests for Colab Render Farm (pure-Python modules)."""

import ast
import json
import sys
import tempfile
import unittest
import uuid
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import types

PKG_DIR = ROOT / "colab_render_farm"
if "colab_render_farm" not in sys.modules:
    pkg = types.ModuleType("colab_render_farm")
    pkg.__path__ = [str(PKG_DIR)]
    sys.modules["colab_render_farm"] = pkg

from colab_render_farm import auth, colab_client, job_manager, render_worker


class TestAuth(unittest.TestCase):
    def test_remote_login_and_persistence(self):
        with tempfile.TemporaryDirectory() as tmp:
            store = auth.AccountStore(base_dir=Path(tmp))
            flow = store.start_remote_login(label="Test1", open_browser=False)
            self.assertIn("https://accounts.google.com/o/oauth2/auth", flow.auth_url)
            self.assertIn("code_challenge_method=S256", flow.auth_url)
            self.assertIn("token_usage=remote", flow.auth_url)
            self.assertIn("prompt=select_account+consent", flow.auth_url)

            def fake_post(url, data=None, timeout=None):
                m = mock.Mock(ok=True, status_code=200)
                m.json.return_value = {
                    "access_token": "acc_123",
                    "refresh_token": "ref_456",
                    "expires_in": 3600,
                    "scope": "openid email",
                }
                return m

            def fake_get(url, headers=None, params=None, timeout=None):
                m = mock.Mock(ok=True, status_code=200)
                m.json.return_value = {"email": "alice@example.com", "name": "Alice"}
                return m

            with mock.patch.object(auth.requests, "post", side_effect=fake_post), \
                 mock.patch.object(auth.requests, "get", side_effect=fake_get):
                rec = store.complete_remote_login("sample_auth_code_xyz")

            self.assertEqual(rec.email, "alice@example.com")
            self.assertEqual(rec.label, "Test1")
            self.assertEqual(store.get_valid_access_token(rec.account_id), "acc_123")

            # Add second account
            store.start_remote_login(label="Test2", open_browser=False)
            with mock.patch.object(auth.requests, "post", side_effect=fake_post), \
                 mock.patch.object(
                     auth.requests,
                     "get",
                     side_effect=lambda *a, **kw: mock.Mock(
                         ok=True, status_code=200, json=lambda: {"email": "bob@example.com", "name": "Bob"}
                     ),
                 ):
                rec2 = store.complete_remote_login("https://example.com/?code=url_code_999&state=abc")

            self.assertEqual(len(store.list_accounts()), 2)
            store.set_enabled(rec.account_id, False)
            self.assertFalse(store.get_account(rec.account_id).enabled)
            self.assertTrue(store.remove_account(rec2.account_id))
            self.assertEqual(len(store.list_accounts()), 1)

    def test_token_auto_refresh(self):
        with tempfile.TemporaryDirectory() as tmp:
            store = auth.AccountStore(base_dir=Path(tmp))
            rec = auth.AccountRecord(
                account_id="acc1",
                email="user@example.com",
                name="User",
                label="User",
                access_token="expired",
                refresh_token="ref_ok",
                token_uri="https://oauth2.googleapis.com/token",
                client_id="cid",
                client_secret="csec",
                scopes=["openid"],
                expiry=0.0,
            )
            store.save_account(rec)

            def fake_post(url, data=None, timeout=None):
                self.assertEqual(data["grant_type"], "refresh_token")
                m = mock.Mock(ok=True, status_code=200)
                m.json.return_value = {"access_token": "fresh_tok", "expires_in": 3600}
                return m

            with mock.patch.object(auth.requests, "post", side_effect=fake_post):
                tok = store.get_valid_access_token("acc1")
            self.assertEqual(tok, "fresh_tok")
            self.assertEqual(store.get_account("acc1").refresh_token, "ref_ok")


class TestColabClient(unittest.TestCase):
    def test_helpers(self):
        self.assertEqual(colab_client.strip_xssi(")]}'\n{\"a\": 1}"), '{"a": 1}')
        nbh = colab_client.uuid_to_web_safe_nbh(uuid.UUID("12345678-1234-5678-1234-567812345678"))
        self.assertEqual(len(nbh), 44)
        self.assertNotIn("-", nbh)
        self.assertEqual(colab_client.resolve_variant_and_shape("CPU"), ("DEFAULT", "NONE", 0))
        self.assertEqual(colab_client.resolve_variant_and_shape("T4", high_mem=True), ("GPU", "T4", 1))
        self.assertEqual(colab_client.resolve_variant_and_shape("L4", high_mem=True), ("GPU", "L4", 0))

    def test_ccu_and_assign_flow(self):
        client = colab_client.ColabClient(lambda _f: "tok", min_request_interval=0.0)
        responses = [
            mock.Mock(ok=True, status_code=200, text=")]}'\n" + json.dumps({
                "currentBalance": 42.5, "consumptionRateHourly": 1.2, "assignmentsCount": 0
            })),
            mock.Mock(ok=True, status_code=200, text=")]}'\n" + json.dumps({
                "token": "xsrf_abc", "acc": "T4", "nbh": "x", "variant": "GPU"
            })),
            mock.Mock(ok=True, status_code=200, text=")]}'\n" + json.dumps({
                "endpoint": "ep-1",
                "accelerator": "T4",
                "variant": 1,
                "runtimeProxyInfo": {"url": "https://proxy.example/", "token": "ptok", "tokenExpiresInSeconds": 3600},
            })),
        ]
        with mock.patch.object(client._session, "request", side_effect=responses):
            ccu = client.get_ccu_info()
            self.assertAlmostEqual(ccu.current_balance, 42.5)
            assign = client.assign(accelerator="T4")
            self.assertEqual(assign.endpoint, "ep-1")
            self.assertEqual(assign.proxy.url, "https://proxy.example")
        client.close()


class TestRenderWorker(unittest.TestCase):
    def test_urls_and_generated_scripts_syntax(self):
        self.assertEqual(
            render_worker.blender_download_url("5.1.1"),
            "https://download.blender.org/release/Blender5.1/blender-5.1.1-linux-x64.tar.xz",
        )
        self.assertEqual(
            render_worker.blender_download_url("5.1"),
            "https://download.blender.org/release/Blender5.1/blender-5.1.0-linux-x64.tar.xz",
        )
        ast.parse(render_worker.build_probe_script())
        ast.parse(render_worker.build_setup_blender_script("5.1.1"))
        ast.parse(
            render_worker.build_render_script(
                blender_binary="/content/blender_cache/blender-5.1.1-linux-x64/blender",
                remote_blend_path="/content/job/scene.blend",
                remote_out_dir="/content/job/out",
                frames=[1, 2],
            )
        )

    def test_parse_event_lines(self):
        txt = 'noise\nCRF_EVENT:{"type":"frame_done","frame":3}\nbad\nCRF_EVENT:{not json}\n'
        evts = render_worker.parse_event_lines(txt)
        self.assertEqual(evts, [{"type": "frame_done", "frame": 3}])


class TestJobManagerMultiAccount(unittest.TestCase):
    def test_two_accounts_split_frames_without_duplicates(self):
        import time

        with tempfile.TemporaryDirectory() as tmp:
            store = auth.AccountStore(base_dir=Path(tmp) / "store")
            out_dir = Path(tmp) / "out"
            blend = Path(tmp) / "scene.blend"
            blend.write_bytes(b"BLENDER")

            accs = []
            for idx, email in enumerate(("a@example.com", "b@example.com")):
                rec = auth.AccountRecord(
                    account_id=f"acc{idx}",
                    email=email,
                    name=email,
                    label=email,
                    access_token=f"tok{idx}",
                    refresh_token="ref",
                    token_uri="https://oauth2.googleapis.com/token",
                    client_id="cid",
                    client_secret="csec",
                    scopes=["openid"],
                    expiry=time.time() + 3600,
                    enabled=True,
                )
                store.save_account(rec)
                accs.append(rec)

            assigned_eps = []
            unassigned_eps = []
            rendered_frames = []

            import threading
            ep_lock = threading.Lock()

            class FakeClient:
                def __init__(self, *args, **kwargs):
                    with ep_lock:
                        self.ep = f"ep-{len(assigned_eps)}"
                        assigned_eps.append(self.ep)
                def assign(self, **kwargs):
                    return colab_client.ColabAssignment(
                        endpoint=self.ep, accelerator="T4", variant=1, machine_shape=0,
                        proxy=colab_client.RuntimeProxy(url=f"https://{self.ep}.example", token="pt"),
                    )
                def unassign(self, ep):
                    with ep_lock:
                        unassigned_eps.append(ep)
                def close(self):
                    pass
                @staticmethod
                def download_file(proxy, remote_path, local_path):
                    Path(local_path).write_bytes(b"PNG")

            class FakeKernel:
                def __init__(self, proxy, **kwargs):
                    self.proxy = proxy
                def start(self):
                    return "k-1"
                def upload_file_chunked(self, local_path, remote_path, on_progress=None, cancel_check=None):
                    if on_progress:
                        on_progress(7, 7)
                    return "deadbeef"
                def execute(self, code, on_stdout=None, **kwargs):
                    if "nvidia-smi" in code:
                        out = 'CRF_EVENT:{"type":"probe","gpu":"Tesla T4","cwd":"/content"}\n'
                    elif "blender_cache" in code:
                        out = 'CRF_EVENT:{"type":"blender_ready","binary":"/b/blender","version":"Blender 5.1.1"}\n'
                    elif "CRF_RENDER_CONFIG" in code:
                        import re
                        m = re.search(r'"frames":\s*\[(\d+)\]', code)
                        fr = int(m.group(1))
                        rendered_frames.append(fr)
                        time.sleep(0.02)
                        out = f'CRF_EVENT:{{"type":"frame_done","frame":{fr},"filename":"frame_{fr:04d}.png","size_bytes":123}}\n'
                    else:
                        out = ""
                    if on_stdout and out:
                        on_stdout(out)
                    return {"status": "ok", "stdout": out, "stderr": "", "result": "", "error": None}
                def close(self):
                    pass

            def fake_download(proxy, remote_path, local_path):
                Path(local_path).write_bytes(b"PNG")

            mgr = job_manager.RenderJobManager(store)
            cfg = job_manager.RenderJobConfig(
                blend_path=str(blend),
                output_dir=str(out_dir),
                frames=[1, 2, 3, 4, 5],
                blender_version="5.1.1",
                accelerator="T4",
                auto_unassign=True,
            )
            with mock.patch.object(job_manager, "ColabClient", FakeClient), \
                 mock.patch.object(job_manager, "ColabKernelClient", FakeKernel):
                mgr.start_job(cfg, accs)
                deadline = time.time() + 10.0
                while mgr.is_running() and time.time() < deadline:
                    time.sleep(0.05)

            snap = mgr.state.snapshot()
            self.assertFalse(snap["running"])
            self.assertEqual(snap["done_count"], 5)
            self.assertEqual(sorted(rendered_frames), [1, 2, 3, 4, 5])
            self.assertEqual(len(assigned_eps), 2)
            self.assertEqual(sorted(unassigned_eps), sorted(assigned_eps))


if __name__ == "__main__":
    unittest.main()
