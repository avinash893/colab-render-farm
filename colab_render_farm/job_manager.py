"""Thread-safe multi-account render orchestrator for Colab Render Farm.

Worker threads NEVER touch ``bpy.*``. They mutate ``JobState`` under a lock,
and Blender's main-thread ``bpy.app.timers`` callback reads snapshots and
imports completed frames into Blender safely.
"""

from __future__ import annotations

import os
import queue
import threading
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional

from .auth import AccountRecord, AccountStore
from .colab_client import ColabAssignment, ColabClient, TooManyAssignmentsError
from .kernel_client import ColabKernelClient, KernelExecutionError
from .render_worker import (
    build_probe_script,
    build_render_script,
    build_setup_blender_script,
    parse_event_lines,
)


@dataclass
class RenderJobConfig:
    blend_path: str
    output_dir: str
    frames: List[int]
    blender_version: str
    accelerator: str = "T4"
    high_mem: bool = False
    engine_override: str = "AUTO"
    samples_override: int = 0
    file_format: str = "PNG"
    auto_unassign: bool = True
    prefer_optix: bool = True
    reuse_existing_runtime: bool = False


@dataclass
class WorkerStatus:
    account_id: str
    email: str
    phase: str = "Idle"
    detail: str = ""
    gpu: str = ""
    endpoint: str = ""
    frames_done: int = 0
    last_error: str = ""


class JobState:
    """Thread-safe shared state for an active or finished Colab render job."""

    def __init__(self):
        self._lock = threading.RLock()
        self.running: bool = False
        self.cancelled: bool = False
        self.job_id: str = ""
        self.total_frames: int = 0
        self.completed_frames: List[str] = []
        self.pending_import: List[str] = []
        self.workers: Dict[str, WorkerStatus] = {}
        self.logs: List[str] = []
        self.last_error: str = ""
        self.started_at: float = 0.0
        self.finished_at: float = 0.0
        self.output_dir: str = ""

    def log(self, msg: str) -> None:
        stamp = time.strftime("%H:%M:%S")
        line = f"[{stamp}] {msg}"
        with self._lock:
            self.logs.append(line)
            if len(self.logs) > 200:
                self.logs = self.logs[-200:]

    def set_worker(self, account_id: str, **kwargs) -> None:
        with self._lock:
            ws = self.workers.get(account_id)
            if ws:
                for k, v in kwargs.items():
                    setattr(ws, k, v)

    def add_completed_frame(self, account_id: str, local_path: str) -> None:
        with self._lock:
            self.completed_frames.append(local_path)
            self.pending_import.append(local_path)
            ws = self.workers.get(account_id)
            if ws:
                ws.frames_done += 1

    def pop_pending_imports(self) -> List[str]:
        with self._lock:
            items = list(self.pending_import)
            self.pending_import.clear()
            return items

    def snapshot(self) -> Dict:
        with self._lock:
            return {
                "running": self.running,
                "cancelled": self.cancelled,
                "job_id": self.job_id,
                "total_frames": self.total_frames,
                "done_count": len(self.completed_frames),
                "completed_frames": list(self.completed_frames),
                "workers": [
                    WorkerStatus(
                        account_id=w.account_id,
                        email=w.email,
                        phase=w.phase,
                        detail=w.detail,
                        gpu=w.gpu,
                        endpoint=w.endpoint,
                        frames_done=w.frames_done,
                        last_error=w.last_error,
                    )
                    for w in self.workers.values()
                ],
                "logs": list(self.logs[-15:]),
                "last_error": self.last_error,
                "started_at": self.started_at,
                "finished_at": self.finished_at,
                "output_dir": self.output_dir,
            }


def _stream_parser(on_event):
    buf = {"text": ""}

    def feed(chunk: str) -> None:
        buf["text"] += chunk
        while "\n" in buf["text"]:
            line, buf["text"] = buf["text"].split("\n", 1)
            for evt in parse_event_lines(line):
                on_event(evt)

    def flush() -> None:
        if buf["text"]:
            for evt in parse_event_lines(buf["text"]):
                on_event(evt)
            buf["text"] = ""

    return feed, flush


class RenderJobManager:
    """Dispatches a render job across 1 or more authenticated Google Colab accounts."""

    def __init__(self, store: AccountStore):
        self.store = store
        self.state = JobState()
        self._cancel_event = threading.Event()
        self._threads: List[threading.Thread] = []
        self._active_assignments: List[tuple[AccountRecord, ColabClient, ColabAssignment]] = []
        self._assign_lock = threading.Lock()

    def is_running(self) -> bool:
        return self.state.running

    def start_job(self, config: RenderJobConfig, accounts: List[AccountRecord]) -> None:
        if self.state.running:
            raise RuntimeError("A Colab render job is already running.")
        enabled = [a for a in accounts if a.enabled]
        if not enabled:
            raise RuntimeError("No enabled Google accounts. Sign in and enable at least one account.")
        if not config.frames:
            raise RuntimeError("No frames selected to render.")
        if not os.path.isfile(config.blend_path):
            raise RuntimeError(f".blend file not found: {config.blend_path}")

        Path(config.output_dir).mkdir(parents=True, exist_ok=True)
        self._cancel_event.clear()
        self._active_assignments.clear()

        self.state = JobState()
        self.state.running = True
        self.state.job_id = uuid.uuid4().hex[:10]
        self.state.total_frames = len(config.frames)
        self.state.started_at = time.time()
        self.state.output_dir = config.output_dir

        frame_queue: queue.Queue[int] = queue.Queue()
        for f in config.frames:
            frame_queue.put(int(f))

        # Don't spin up more runtimes than frames!
        chosen_accounts = enabled[: len(config.frames)]
        for acc in chosen_accounts:
            self.state.workers[acc.account_id] = WorkerStatus(
                account_id=acc.account_id,
                email=acc.email or acc.label,
                phase="Starting",
            )
        self.state.log(
            f"Job {self.state.job_id}: {len(config.frames)} frame(s) across {len(chosen_accounts)} Colab account(s)."
        )

        self._threads = []
        for acc in chosen_accounts:
            t = threading.Thread(
                target=self._worker_loop,
                args=(acc, config, frame_queue),
                daemon=True,
            )
            self._threads.append(t)
            t.start()

        watcher = threading.Thread(target=self._wait_for_workers, daemon=True)
        watcher.start()

    def _wait_for_workers(self) -> None:
        for t in self._threads:
            t.join()
        snap = self.state.snapshot()
        with self.state._lock:
            self.state.running = False
            self.state.finished_at = time.time()
            if not self.state.completed_frames and not self.state.cancelled:
                errs = [w.last_error for w in self.state.workers.values() if w.last_error]
                if errs:
                    self.state.last_error = errs[0]
        if self.state.cancelled:
            self.state.log("Job cancelled.")
        else:
            elapsed = self.state.finished_at - self.state.started_at
            self.state.log(
                f"Job finished in {elapsed:.1f}s ({snap['done_count']}/{snap['total_frames']} frames)."
            )

    def cancel_and_unassign(self) -> None:
        """Signal all workers to stop and immediately release active Colab runtimes."""
        self._cancel_event.set()
        with self.state._lock:
            self.state.cancelled = True
        self.state.log("Cancellation requested; stopping and unassigning runtimes...")
        with self._assign_lock:
            active = list(self._active_assignments)
            self._active_assignments.clear()
        for acc, client, assignment in active:
            try:
                client.unassign(assignment.endpoint)
                self.state.log(f"[{acc.email}] Unassigned runtime {assignment.endpoint}.")
            except Exception as exc:
                self.state.log(f"[{acc.email}] Unassign failed: {exc}")

    def _make_client(self, acc: AccountRecord) -> ColabClient:
        return ColabClient(
            token_provider=lambda force: self.store.get_valid_access_token(
                acc.account_id, force_refresh=force
            ),
            use_public_api=acc.use_public_api,
            log_fn=lambda msg: self.state.log(f"[{acc.email}] {msg}"),
        )

    def _worker_loop(
        self,
        acc: AccountRecord,
        config: RenderJobConfig,
        frame_queue: "queue.Queue[int]",
    ) -> None:
        client = self._make_client(acc)
        assignment: Optional[ColabAssignment] = None
        kernel: Optional[ColabKernelClient] = None
        assigned_by_us = False
        tag = f"[{acc.email or acc.label}]"
        remote_root = f"/content/crf_jobs/{self.state.job_id}"
        remote_blend = f"{remote_root}/scene.blend"
        remote_out = f"{remote_root}/out"

        try:
            # 1. Assign or reuse runtime
            if config.reuse_existing_runtime:
                existing = client.list_assignments()
                if existing:
                    assignment = existing[0]
                    self.state.log(f"{tag} Reusing existing runtime {assignment.endpoint} ({assignment.accelerator}).")

            if assignment is None:
                self.state.set_worker(acc.account_id, phase="Allocating GPU", detail=config.accelerator)
                self.state.log(f"{tag} Requesting {config.accelerator} runtime...")
                assignment = client.assign(
                    accelerator=config.accelerator,
                    high_mem=config.high_mem,
                )
                assigned_by_us = True
                self.state.log(f"{tag} Allocated {assignment.endpoint} ({assignment.accelerator}).")

            with self._assign_lock:
                self._active_assignments.append((acc, client, assignment))
            self.state.set_worker(acc.account_id, endpoint=assignment.endpoint, phase="Connecting")

            # 2. Start kernel + probe
            kernel = ColabKernelClient(
                assignment.proxy,
                log_fn=lambda msg: self.state.log(f"{tag} {msg}"),
            )
            kernel.start()

            probe_res = kernel.execute(
                build_probe_script(),
                cancel_check=self._cancel_event.is_set,
                idle_timeout=60.0,
            )
            gpu_name = assignment.accelerator
            for evt in parse_event_lines(probe_res["stdout"]):
                if evt.get("type") == "probe" and evt.get("gpu"):
                    gpu_name = evt["gpu"]
            self.state.set_worker(acc.account_id, gpu=gpu_name, phase="Installing Blender")
            self.state.log(f"{tag} Connected ({gpu_name}). Ensuring Blender {config.blender_version}...")

            # 3. Install/cache matching Blender version on Colab
            blender_bin = ""
            def on_setup_event(evt: Dict) -> None:
                nonlocal blender_bin
                et = evt.get("type")
                if et == "status":
                    self.state.set_worker(acc.account_id, detail=evt.get("message", ""))
                    self.state.log(f"{tag} {evt.get('message', '')}")
                elif et == "blender_ready":
                    blender_bin = evt.get("binary", "")
                    self.state.log(f"{tag} Ready: {evt.get('version', blender_bin)}")
                elif et == "warn":
                    self.state.log(f"{tag} WARN: {evt.get('message', '')}")

            feed, flush = _stream_parser(on_setup_event)
            setup_res = kernel.execute(
                build_setup_blender_script(config.blender_version),
                on_stdout=feed,
                idle_timeout=300.0,
                cancel_check=self._cancel_event.is_set,
            )
            flush()
            if setup_res["status"] != "ok" or not blender_bin:
                err_txt = setup_res.get("error") or setup_res.get("stderr") or "Blender setup failed."
                raise KernelExecutionError(f"Blender setup failed: {err_txt}")

            # 4. Upload .blend with chunking + SHA-256 verification
            self.state.set_worker(acc.account_id, phase="Uploading .blend", detail="0%")
            mb = os.path.getsize(config.blend_path) / (1024 * 1024)
            self.state.log(f"{tag} Uploading .blend ({mb:.1f} MB)...")

            def on_upload_prog(sent: int, total: int) -> None:
                pct = int((sent / max(1, total)) * 100)
                self.state.set_worker(acc.account_id, detail=f"{pct}%")

            kernel.upload_file_chunked(
                config.blend_path,
                remote_blend,
                on_progress=on_upload_prog,
                cancel_check=self._cancel_event.is_set,
            )
            self.state.log(f"{tag} Upload verified (SHA-256 OK).")

            # 5. Pull frames dynamically one at a time so faster GPUs do more work
            while not self._cancel_event.is_set():
                try:
                    frame = frame_queue.get_nowait()
                except queue.Empty:
                    break

                self.state.set_worker(acc.account_id, phase="Rendering", detail=f"Frame {frame}")
                self.state.log(f"{tag} Rendering frame {frame}...")

                downloaded_any = False

                def handle_frame_done(evt: Dict) -> None:
                    nonlocal downloaded_any
                    filename = evt["filename"]
                    remote_file = f"{remote_out}/{filename}"
                    local_file = os.path.join(config.output_dir, filename)
                    self.state.set_worker(acc.account_id, phase="Downloading", detail=filename)
                    # Colab Contents API root is '/' — strip leading '/'
                    ColabClient.download_file(assignment.proxy, remote_file.lstrip("/"), local_file)
                    self.state.add_completed_frame(acc.account_id, local_file)
                    self.state.log(
                        f"{tag} Saved frame {evt['frame']} -> {filename} ({evt.get('size_bytes', 0) // 1024} KB)"
                    )
                    downloaded_any = True

                def on_render_event(evt: Dict) -> None:
                    et = evt.get("type")
                    if et == "render_config":
                        self.state.log(
                            f"{tag} Engine={evt.get('engine')} Device={evt.get('device')} "
                            f"Res={evt.get('resolution')} Samples={evt.get('samples')}"
                        )
                    elif et == "sample":
                        self.state.set_worker(
                            acc.account_id,
                            detail=f"Frame {frame} ({evt['current']}/{evt['total']} smp)",
                        )
                    elif et == "frame_done":
                        handle_frame_done(evt)
                    elif et in ("log", "error"):
                        self.state.log(f"{tag} {evt.get('message', '')}")

                rfeed, rflush = _stream_parser(on_render_event)
                res = kernel.execute(
                    build_render_script(
                        blender_binary=blender_bin,
                        remote_blend_path=remote_blend,
                        remote_out_dir=remote_out,
                        frames=[frame],
                        engine_override=config.engine_override,
                        samples_override=config.samples_override,
                        prefer_optix=config.prefer_optix,
                        file_format=config.file_format,
                    ),
                    on_stdout=rfeed,
                    idle_timeout=600.0,
                    cancel_check=self._cancel_event.is_set,
                )
                rflush()
                if res["status"] != "ok" or not downloaded_any:
                    raise KernelExecutionError(
                        f"Frame {frame} render failed: {res.get('error') or res.get('stderr')}"
                    )

            self.state.set_worker(acc.account_id, phase="Done", detail="Finished")

        except TooManyAssignmentsError as exc:
            self.state.set_worker(acc.account_id, phase="Error", last_error=str(exc))
            self.state.log(f"{tag} ERROR: {exc}")
        except Exception as exc:
            if self._cancel_event.is_set():
                self.state.set_worker(acc.account_id, phase="Cancelled", detail="")
            else:
                self.state.set_worker(acc.account_id, phase="Error", last_error=str(exc))
                self.state.log(f"{tag} ERROR: {exc}")
        finally:
            if kernel is not None:
                try:
                    kernel.execute(f"import shutil; shutil.rmtree({remote_root!r}, ignore_errors=True)", idle_timeout=20.0)
                except Exception:
                    pass
                kernel.close()
            if assignment is not None:
                with self._assign_lock:
                    self._active_assignments = [
                        entry for entry in self._active_assignments
                        if entry[2].endpoint != assignment.endpoint
                    ]
                if config.auto_unassign and assigned_by_us:
                    try:
                        client.unassign(assignment.endpoint)
                        self.state.log(f"{tag} Unassigned runtime {assignment.endpoint}.")
                    except Exception as exc:
                        self.state.log(f"{tag} Warning: failed to unassign {assignment.endpoint}: {exc}")
            client.close()


def test_account_connection(
    store: AccountStore,
    account_id: str,
    *,
    deep_probe: bool = False,
    accelerator: str = "CPU",
) -> Dict:
    """Test Google Colab API authentication and optionally spin up + tear down a probe VM."""
    rec = store.get_account(account_id)
    if not rec:
        raise RuntimeError(f"Account not found: {account_id}")
    client = ColabClient(
        token_provider=lambda force: store.get_valid_access_token(account_id, force_refresh=force),
        use_public_api=rec.use_public_api,
    )
    try:
        ccu = client.get_ccu_info()
        tun_ok, pub_ok = client.probe_api_access()
        use_pub = rec.use_public_api
        if not tun_ok and pub_ok:
            use_pub = True
        elif tun_ok and not pub_ok:
            use_pub = False
        store.update_status(
            account_id,
            balance=ccu.current_balance,
            rate=ccu.consumption_rate_hourly,
            assignments=ccu.assignments_count,
            error="",
            use_public_api=use_pub,
        )
        result = {
            "email": rec.email,
            "balance": ccu.current_balance,
            "rate": ccu.consumption_rate_hourly,
            "assignments": ccu.assignments_count,
            "tunnel_api": tun_ok,
            "public_api": pub_ok,
            "probe": None,
        }
        if deep_probe:
            assignment = client.assign(accelerator=accelerator)
            kernel = None
            try:
                kernel = ColabKernelClient(assignment.proxy)
                kernel.start()
                out = kernel.execute(build_probe_script(), idle_timeout=60.0)
                evts = parse_event_lines(out["stdout"])
                result["probe"] = evts[0] if evts else {"raw": out["stdout"]}
            finally:
                if kernel is not None:
                    kernel.close()
                client.unassign(assignment.endpoint)
        return result
    except Exception as exc:
        store.update_status(account_id, error=str(exc))
        raise
    finally:
        client.close()
