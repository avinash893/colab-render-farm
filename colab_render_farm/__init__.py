"""Colab Render Farm — Blender 4.2+ / 5.1 Extension.

Sign in to 1 or more Google accounts, render single frames or animations on
Google Colab GPUs in parallel, and automatically bring the rendered outputs
back into Blender.
"""

from __future__ import annotations

import os
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path
from typing import List, Optional

import bpy
from bpy.props import (
    BoolProperty,
    CollectionProperty,
    EnumProperty,
    IntProperty,
    PointerProperty,
    StringProperty,
)

from .auth import AccountStore, AuthError
from .job_manager import RenderJobConfig, RenderJobManager, test_account_connection


def _get_storage_dir() -> Path:
    try:
        return Path(bpy.utils.extension_path_user(__package__, create=True))
    except Exception:
        return None  # falls back to default_storage_dir()


_STORE: Optional[AccountStore] = None
_MANAGER: Optional[RenderJobManager] = None
_STATUS_BANNER: str = "Ready."
_TIMER_REGISTERED: bool = False
_ASYNC_LOCK = threading.Lock()
_PENDING_UI_REFRESH: bool = False
_LAST_RENDERED_PATH: str = ""
_PENDING_STATUS_MSG: Optional[str] = None
_INITIAL_SYNC_DONE: bool = False


def _store() -> AccountStore:
    global _STORE
    if _STORE is None:
        base = _get_storage_dir()
        _STORE = AccountStore(base_dir=base)
    return _STORE


def _manager() -> RenderJobManager:
    global _MANAGER
    if _MANAGER is None:
        _MANAGER = RenderJobManager(_store())
    return _MANAGER


def _set_banner(msg: str) -> None:
    global _PENDING_STATUS_MSG
    with _ASYNC_LOCK:
        _PENDING_STATUS_MSG = msg


def _request_refresh() -> None:
    global _PENDING_UI_REFRESH
    with _ASYNC_LOCK:
        _PENDING_UI_REFRESH = True


def _tag_redraw() -> None:
    wm = bpy.context.window_manager if hasattr(bpy.context, "window_manager") else None
    if not wm:
        return
    for window in wm.windows:
        if not window.screen:
            continue
        for area in window.screen.areas:
            if area.type in ("VIEW_3D", "PROPERTIES", "IMAGE_EDITOR", "SEQUENCE_EDITOR"):
                area.tag_redraw()


def _sync_accounts_to_scene(scene) -> None:
    props = getattr(scene, "colab_render", None)
    if props is None:
        return
    records = _store().list_accounts()
    existing_ids = [item.account_id for item in props.accounts]
    new_ids = [r.account_id for r in records]
    if existing_ids != new_ids:
        old_idx = props.account_index
        props.accounts.clear()
        for r in records:
            item = props.accounts.add()
            item.account_id = r.account_id
            item.email = r.email
            item.label = r.label or r.email
            item.enabled = r.enabled
            item.balance = -1.0 if r.last_balance is None else float(r.last_balance)
            item.assignments = -1 if r.last_assignments is None else int(r.last_assignments)
            item.last_error = r.last_error
        props.account_index = min(old_idx, max(0, len(props.accounts) - 1))
    else:
        for item, r in zip(props.accounts, records):
            item.email = r.email
            item.label = r.label or r.email
            item.enabled = r.enabled
            item.balance = -1.0 if r.last_balance is None else float(r.last_balance)
            item.assignments = -1 if r.last_assignments is None else int(r.last_assignments)
            item.last_error = r.last_error


def _load_image_into_blender(filepath: str, open_in_editor: bool = True) -> None:
    global _LAST_RENDERED_PATH
    if not os.path.isfile(filepath):
        return
    _LAST_RENDERED_PATH = filepath
    img = bpy.data.images.load(filepath, check_existing=False)
    img.name = os.path.basename(filepath)
    if open_in_editor and bpy.context.window_manager:
        for window in bpy.context.window_manager.windows:
            if not window.screen:
                continue
            for area in window.screen.areas:
                if area.type == "IMAGE_EDITOR":
                    area.spaces.active.image = img
                    return


def _load_sequence_into_vse(scene, frame_paths: List[str]) -> None:
    if len(frame_paths) < 2:
        return
    sorted_paths = sorted(frame_paths)
    first = sorted_paths[0]
    folder = os.path.dirname(first)
    if not scene.sequence_editor:
        scene.sequence_editor_create()
    seq_ed = scene.sequence_editor
    strips = getattr(seq_ed, "strips", None) or getattr(seq_ed, "sequences", None)
    if strips is None:
        return
    name = f"ColabRender_{time.strftime('%H%M%S')}"
    strip = strips.new_image(
        name=name,
        filepath=first,
        channel=1,
        frame_start=scene.frame_start,
    )
    for p in sorted_paths[1:]:
        strip.elements.append(os.path.basename(p))


def _poll_timer() -> float:
    global _STATUS_BANNER, _PENDING_UI_REFRESH, _PENDING_STATUS_MSG, _INITIAL_SYNC_DONE
    scene = getattr(bpy.context, "scene", None)
    changed = False

    if not _INITIAL_SYNC_DONE and scene is not None:
        _sync_accounts_to_scene(scene)
        _INITIAL_SYNC_DONE = True
        changed = True

    with _ASYNC_LOCK:
        if _PENDING_STATUS_MSG is not None:
            _STATUS_BANNER = _PENDING_STATUS_MSG
            _PENDING_STATUS_MSG = None
            changed = True
        if _PENDING_UI_REFRESH:
            _PENDING_UI_REFRESH = False
            if scene is not None:
                _sync_accounts_to_scene(scene)
            changed = True

    mgr = _manager()
    new_frames = mgr.state.pop_pending_imports()
    if new_frames and scene is not None:
        props = scene.colab_render
        if props.auto_import_image:
            for fp in new_frames:
                try:
                    _load_image_into_blender(fp, open_in_editor=True)
                except Exception as exc:
                    mgr.state.log(f"Image import warning: {exc}")
        changed = True

    if scene is not None and not mgr.is_running():
        props = scene.colab_render
        if props.was_running:
            props.was_running = False
            snap = mgr.state.snapshot()
            if props.auto_import_vse and len(snap["completed_frames"]) > 1:
                try:
                    _load_sequence_into_vse(scene, snap["completed_frames"])
                except Exception as exc:
                    mgr.state.log(f"VSE import warning: {exc}")
            if snap["last_error"]:
                _STATUS_BANNER = f"Error: {snap['last_error']}"
            elif snap["cancelled"]:
                _STATUS_BANNER = f"Cancelled ({snap['done_count']}/{snap['total_frames']} frames saved)."
            elif snap["done_count"] > 0:
                _STATUS_BANNER = f"Done! {snap['done_count']}/{snap['total_frames']} frames imported."
            changed = True

    if mgr.is_running():
        changed = True

    if changed:
        _tag_redraw()
    return 0.75 if mgr.is_running() else 2.0


def _ensure_timer() -> None:
    global _TIMER_REGISTERED
    if not _TIMER_REGISTERED:
        bpy.app.timers.register(_poll_timer, first_interval=0.5, persistent=True)
        _TIMER_REGISTERED = True


def _parse_frame_spec(spec: str) -> List[int]:
    frames = set()
    for part in spec.split(","):
        p = part.strip()
        if not p:
            continue
        if "-" in p:
            lo, hi = p.split("-", 1)
            a, b = int(lo.strip()), int(hi.strip())
            step = 1 if b >= a else -1
            for f in range(a, b + step, step):
                frames.add(f)
        else:
            frames.add(int(p))
    return sorted(frames)


# ---------------------------------------------------------------------------
# Property Groups
# ---------------------------------------------------------------------------


def _on_account_enabled_update(self, context):
    if self.account_id:
        _store().set_enabled(self.account_id, self.enabled)


class CRF_AccountItem(bpy.types.PropertyGroup):
    account_id: StringProperty(name="ID")
    email: StringProperty(name="Email")
    label: StringProperty(name="Label")
    enabled: BoolProperty(name="Use", default=True, update=_on_account_enabled_update)
    balance: bpy.props.FloatProperty(name="CCU Balance", default=-1.0)
    assignments: IntProperty(name="Active", default=-1)
    last_error: StringProperty(name="Error")


class CRF_SceneProperties(bpy.types.PropertyGroup):
    accounts: CollectionProperty(type=CRF_AccountItem)
    account_index: IntProperty(name="Selected Account", default=0)

    # Login UI state
    new_account_label: StringProperty(
        name="Label",
        description="Optional nickname for the Google account (e.g. Personal, Studio)",
        default="",
    )
    oauth_code: StringProperty(
        name="Auth Code",
        description="Paste the authorization code shown by Google after signing in",
        default="",
    )
    custom_client_json: StringProperty(
        name="OAuth Client JSON",
        description="Optional custom Google Desktop OAuth client_secret.json (leave blank for built-in Colab CLI client)",
        subtype="FILE_PATH",
        default="",
    )
    import_json_path: StringProperty(
        name="Token JSON",
        description="Path to an authorized-user token JSON to import",
        subtype="FILE_PATH",
        default="",
    )

    # Runtime settings
    accelerator: EnumProperty(
        name="Accelerator",
        items=[
            ("T4", "T4 GPU", "NVIDIA T4 GPU (cost-effective, best default)"),
            ("L4", "L4 GPU", "NVIDIA L4 GPU (fast Cycles rendering)"),
            ("A100", "A100 GPU", "NVIDIA A100 GPU (maximum speed)"),
            ("H100", "H100 GPU", "NVIDIA H100 GPU (if available on account)"),
            ("G4", "G4 GPU", "Google G4 accelerator"),
            ("CPU", "CPU Only", "Standard CPU runtime (minimal compute units)"),
        ],
        default="T4",
    )
    high_mem: BoolProperty(
        name="High-RAM",
        description="Request high-memory runtime shape when supported",
        default=False,
    )
    auto_unassign: BoolProperty(
        name="Auto-Unassign After Render",
        description="Automatically release Colab runtimes when rendering finishes or fails to save compute units",
        default=True,
    )
    reuse_runtime: BoolProperty(
        name="Reuse Active Runtime",
        description="Reuse an already-running Colab assignment if present",
        default=False,
    )
    blender_version: StringProperty(
        name="Blender Version",
        description="Linux Blender version to run on Colab (leave blank to match local version)",
        default="",
    )

    # Render job settings
    render_mode: EnumProperty(
        name="Mode",
        items=[
            ("SINGLE", "Current Frame", "Render the current frame"),
            ("ANIM", "Animation Range", "Render Scene Frame Start to Frame End"),
            ("CUSTOM", "Custom Frames", "Render specific frames or ranges (e.g. 1,5,10-20)"),
        ],
        default="SINGLE",
    )
    custom_frames: StringProperty(
        name="Frames",
        description="Comma-separated frames or ranges (e.g. 1, 5, 10-20)",
        default="1",
    )
    engine_override: EnumProperty(
        name="Engine",
        items=[
            ("AUTO", "Use Scene Engine", "Keep the .blend file's render engine"),
            ("CYCLES", "Cycles (GPU)", "Force Cycles with CUDA/OptiX GPU detection"),
            ("BLENDER_WORKBENCH", "Workbench", "Fast Workbench render"),
        ],
        default="AUTO",
    )
    samples_override: IntProperty(
        name="Samples Override",
        description="If > 0, overrides Cycles samples on Colab",
        default=0,
        min=0,
        max=65536,
    )
    output_dir: StringProperty(
        name="Output Folder",
        description="Local folder to save rendered frames from Colab",
        subtype="DIR_PATH",
        default="//colab_renders/",
    )
    pack_external: BoolProperty(
        name="Pack External Assets",
        description="Pack linked textures into the temporary uploaded copy of the .blend",
        default=True,
    )
    auto_import_image: BoolProperty(
        name="Load Into Image Editor",
        description="Automatically load finished frames into Blender's Image Editor",
        default=True,
    )
    auto_import_vse: BoolProperty(
        name="Add Animation to VSE",
        description="Automatically add multi-frame sequences as an Image Strip in the Video Sequencer",
        default=True,
    )
    was_running: BoolProperty(default=False, options={"HIDDEN"})


# ---------------------------------------------------------------------------
# UI List
# ---------------------------------------------------------------------------


class CRF_UL_Accounts(bpy.types.UIList):
    def draw_item(self, context, layout, data, item, icon, active_data, active_propname, index):
        row = layout.row(align=True)
        row.prop(item, "enabled", text="")
        title = item.email or item.label
        row.label(text=title, icon="USER")
        if item.last_error:
            row.label(text="Err", icon="ERROR")
        elif item.balance >= 0.0:
            row.label(text=f"{item.balance:.1f} CCU")


# ---------------------------------------------------------------------------
# Operators
# ---------------------------------------------------------------------------


class CRF_OT_AddAccount(bpy.types.Operator):
    bl_idname = "colab_render.add_account"
    bl_label = "Sign In with Google"
    bl_description = "Open your browser to sign in to a Google account (supports 1 or more accounts)"

    def execute(self, context):
        props = context.scene.colab_render
        client_json = bpy.path.abspath(props.custom_client_json).strip() if props.custom_client_json else ""
        try:
            if client_json and os.path.isfile(client_json):
                def _run_loopback():
                    try:
                        rec = _store().login_loopback(
                            client_json_path=client_json,
                            label=props.new_account_label,
                        )
                        _set_banner(f"Signed in: {rec.email}")
                        _request_refresh()
                    except Exception as exc:
                        _set_banner(f"Login failed: {exc}")
                _set_banner("Waiting for Google sign-in in browser...")
                threading.Thread(target=_run_loopback, daemon=True).start()
                self.report({"INFO"}, "Complete Google sign-in in the browser window.")
            else:
                flow = _store().start_remote_login(
                    client_json_path=client_json or None,
                    label=props.new_account_label,
                    open_browser=True,
                )
                context.window_manager.clipboard = flow.auth_url
                _set_banner("Browser opened (URL copied). Paste the Google auth code below.")
                self.report({"INFO"}, "Browser opened. Approve access, then paste the auth code.")
        except Exception as exc:
            self.report({"ERROR"}, str(exc))
            return {"CANCELLED"}
        _ensure_timer()
        return {"FINISHED"}


class CRF_OT_CompleteLogin(bpy.types.Operator):
    bl_idname = "colab_render.complete_login"
    bl_label = "Complete Sign-In"
    bl_description = "Exchange the pasted Google authorization code and save this account"

    def execute(self, context):
        props = context.scene.colab_render
        code = props.oauth_code.strip()
        if not code:
            self.report({"ERROR"}, "Paste the Google authorization code first.")
            return {"CANCELLED"}

        def _finish():
            try:
                rec = _store().complete_remote_login(code)
                try:
                    test_account_connection(_store(), rec.account_id, deep_probe=False)
                except Exception:
                    pass
                _set_banner(f"Added Google account: {rec.email}")
                _request_refresh()
            except Exception as exc:
                _set_banner(f"Sign-in failed: {exc}")

        props.oauth_code = ""
        _set_banner("Exchanging authorization code...")
        threading.Thread(target=_finish, daemon=True).start()
        _ensure_timer()
        return {"FINISHED"}


class CRF_OT_CancelLogin(bpy.types.Operator):
    bl_idname = "colab_render.cancel_login"
    bl_label = "Cancel"
    bl_description = "Cancel the pending Google sign-in flow"

    def execute(self, context):
        _store().cancel_pending_flow()
        context.scene.colab_render.oauth_code = ""
        _set_banner("Cancelled pending sign-in.")
        return {"FINISHED"}


class CRF_OT_ImportTokenJSON(bpy.types.Operator):
    bl_idname = "colab_render.import_token_json"
    bl_label = "Import Token JSON"
    bl_description = "Import an existing Google authorized-user token JSON file"

    def execute(self, context):
        props = context.scene.colab_render
        p = bpy.path.abspath(props.import_json_path).strip() if props.import_json_path else ""
        if not p or not os.path.isfile(p):
            self.report({"ERROR"}, "Select a valid token JSON file first.")
            return {"CANCELLED"}

        def _run():
            try:
                raw = Path(p).read_text(encoding="utf-8")
                rec = _store().import_authorized_user_json(raw, label=props.new_account_label)
                _set_banner(f"Imported account: {rec.email}")
                _request_refresh()
            except Exception as exc:
                _set_banner(f"Import failed: {exc}")

        threading.Thread(target=_run, daemon=True).start()
        _ensure_timer()
        return {"FINISHED"}


class CRF_OT_RemoveAccount(bpy.types.Operator):
    bl_idname = "colab_render.remove_account"
    bl_label = "Remove Account"
    bl_description = "Remove the selected Google account from this extension"

    def execute(self, context):
        props = context.scene.colab_render
        if not props.accounts or props.account_index >= len(props.accounts):
            return {"CANCELLED"}
        item = props.accounts[props.account_index]
        _store().remove_account(item.account_id)
        _sync_accounts_to_scene(context.scene)
        _set_banner(f"Removed account: {item.email}")
        return {"FINISHED"}


class CRF_OT_RefreshAccounts(bpy.types.Operator):
    bl_idname = "colab_render.refresh_accounts"
    bl_label = "Refresh Balances"
    bl_description = "Refresh compute-unit balance and API access for all saved accounts"

    def execute(self, context):
        accounts = _store().list_accounts()
        if not accounts:
            _sync_accounts_to_scene(context.scene)
            self.report({"INFO"}, "No saved Google accounts yet.")
            return {"FINISHED"}

        def _run():
            ok = 0
            for acc in accounts:
                try:
                    test_account_connection(_store(), acc.account_id, deep_probe=False)
                    ok += 1
                except Exception as exc:
                    _set_banner(f"{acc.email}: {exc}")
                time.sleep(1.5)  # gentle pacing between accounts
            _set_banner(f"Refreshed {ok}/{len(accounts)} account(s).")
            _request_refresh()

        _set_banner("Refreshing Google Colab account balances...")
        threading.Thread(target=_run, daemon=True).start()
        _ensure_timer()
        return {"FINISHED"}


class CRF_OT_TestConnection(bpy.types.Operator):
    bl_idname = "colab_render.test_connection"
    bl_label = "Test Colab Connection"
    bl_description = "Spin up a brief CPU probe runtime on the selected account, verify execution, and unassign immediately"

    def execute(self, context):
        props = context.scene.colab_render
        _sync_accounts_to_scene(context.scene)
        if not props.accounts or props.account_index >= len(props.accounts):
            self.report({"ERROR"}, "Add and select a Google account first.")
            return {"CANCELLED"}
        acc_id = props.accounts[props.account_index].account_id

        def _run():
            try:
                res = test_account_connection(_store(), acc_id, deep_probe=True, accelerator="CPU")
                probe = res.get("probe") or {}
                gpu = probe.get("gpu") or "CPU"
                _set_banner(
                    f"Connected OK ({res['email']} | {res['balance']:.1f} CCU | {gpu}, Python {probe.get('python', '?')})"
                )
                _request_refresh()
            except Exception as exc:
                _set_banner(f"Connection test failed: {exc}")
                _request_refresh()

        _set_banner("Running live Colab connection probe (CPU)...")
        threading.Thread(target=_run, daemon=True).start()
        _ensure_timer()
        return {"FINISHED"}


class CRF_OT_StartRender(bpy.types.Operator):
    bl_idname = "colab_render.start_render"
    bl_label = "Render on Colab"
    bl_description = "Package the current .blend, dispatch frames to enabled Google Colab account(s), and import outputs"

    def execute(self, context):
        scene = context.scene
        props = scene.colab_render
        _sync_accounts_to_scene(scene)
        mgr = _manager()
        if mgr.is_running():
            self.report({"WARNING"}, "A render job is already running.")
            return {"CANCELLED"}

        accounts = [a for a in _store().list_accounts() if a.enabled]
        if not accounts:
            self.report({"ERROR"}, "Add and enable at least one Google account first.")
            return {"CANCELLED"}

        if props.render_mode == "SINGLE":
            frames = [int(scene.frame_current)]
        elif props.render_mode == "ANIM":
            frames = list(range(int(scene.frame_start), int(scene.frame_end) + 1))
        else:
            try:
                frames = _parse_frame_spec(props.custom_frames)
            except ValueError as exc:
                self.report({"ERROR"}, f"Invalid custom frames: {exc}")
                return {"CANCELLED"}

        if not frames:
            self.report({"ERROR"}, "No frames selected.")
            return {"CANCELLED"}

        # Save a temporary packed copy so we never overwrite the user's open .blend.
        tmp_dir = Path(tempfile.gettempdir()) / "colab_render_farm"
        tmp_dir.mkdir(parents=True, exist_ok=True)
        tmp_blend = str(tmp_dir / f"job_{int(time.time())}.blend")

        if props.pack_external:
            try:
                bpy.ops.file.pack_all()
            except Exception:
                pass
        bpy.ops.wm.save_as_mainfile(filepath=tmp_blend, copy=True)

        out_dir = bpy.path.abspath(props.output_dir) if props.output_dir else ""
        if not out_dir:
            out_dir = str(Path(bpy.data.filepath).parent / "colab_renders") if bpy.data.filepath else str(tmp_dir / "renders")

        ver = props.blender_version.strip() or bpy.app.version_string
        fmt = scene.render.image_settings.file_format or "PNG"
        cfg = RenderJobConfig(
            blend_path=tmp_blend,
            output_dir=out_dir,
            frames=frames,
            blender_version=ver,
            accelerator=props.accelerator,
            high_mem=props.high_mem,
            engine_override=props.engine_override,
            samples_override=props.samples_override,
            file_format=fmt,
            auto_unassign=props.auto_unassign,
            reuse_existing_runtime=props.reuse_runtime,
        )
        try:
            mgr.start_job(cfg, accounts)
            props.was_running = True
            _set_banner(f"Rendering {len(frames)} frame(s) on {min(len(accounts), len(frames))} Colab account(s)...")
        except Exception as exc:
            self.report({"ERROR"}, str(exc))
            return {"CANCELLED"}

        _ensure_timer()
        return {"FINISHED"}


class CRF_OT_CancelRender(bpy.types.Operator):
    bl_idname = "colab_render.cancel_render"
    bl_label = "Cancel & Unassign"
    bl_description = "Stop rendering and immediately release active Colab runtimes"

    def execute(self, context):
        _manager().cancel_and_unassign()
        _set_banner("Cancelling and unassigning Colab runtimes...")
        return {"FINISHED"}


class CRF_OT_LoadLastRender(bpy.types.Operator):
    bl_idname = "colab_render.load_last_render"
    bl_label = "Load Last Output"
    bl_description = "Load the most recently downloaded Colab render into the Image Editor"

    def execute(self, context):
        if _LAST_RENDERED_PATH and os.path.isfile(_LAST_RENDERED_PATH):
            _load_image_into_blender(_LAST_RENDERED_PATH, open_in_editor=True)
            self.report({"INFO"}, f"Loaded {_LAST_RENDERED_PATH}")
            return {"FINISHED"}
        self.report({"WARNING"}, "No completed Colab render available yet.")
        return {"CANCELLED"}


class CRF_OT_OpenOutputFolder(bpy.types.Operator):
    bl_idname = "colab_render.open_output_folder"
    bl_label = "Open Output Folder"
    bl_description = "Open the local folder containing downloaded Colab renders"

    def execute(self, context):
        out_dir = bpy.path.abspath(context.scene.colab_render.output_dir)
        if not out_dir:
            self.report({"WARNING"}, "Output folder is empty.")
            return {"CANCELLED"}
        os.makedirs(out_dir, exist_ok=True)
        if sys.platform == "win32":
            os.startfile(out_dir)
        elif sys.platform == "darwin":
            subprocess.Popen(["open", out_dir])
        else:
            subprocess.Popen(["xdg-open", out_dir])
        return {"FINISHED"}


# ---------------------------------------------------------------------------
# UI Panels
# ---------------------------------------------------------------------------


def _draw_panel(layout, context):
    scene = context.scene
    props = scene.colab_render
    mgr = _manager()
    snap = mgr.state.snapshot()

    # 1. Google Accounts
    box = layout.box()
    hdr = box.row(align=True)
    hdr.label(text="Google Accounts", icon="WORLD")
    hdr.operator("colab_render.refresh_accounts", text="", icon="FILE_REFRESH")

    box.template_list("CRF_UL_Accounts", "", props, "accounts", props, "account_index", rows=3)

    row = box.row(align=True)
    row.operator("colab_render.add_account", icon="ADD")
    row.operator("colab_render.remove_account", text="", icon="REMOVE")
    row.operator("colab_render.test_connection", text="Test", icon="LINKED")

    pending = _store().get_pending_flow()
    if pending is not None:
        pbox = box.box()
        pbox.label(text="Paste Google authorization code:", icon="KEYINGSET")
        pbox.prop(props, "oauth_code", text="")
        prow = pbox.row(align=True)
        prow.operator("colab_render.complete_login", icon="CHECKMARK")
        prow.operator("colab_render.cancel_login", icon="X")

    with_adv = box.row(align=True)
    with_adv.prop(props, "new_account_label", text="Nickname")
    box.prop(props, "custom_client_json", text="Client JSON")
    irow = box.row(align=True)
    irow.prop(props, "import_json_path", text="Token JSON")
    irow.operator("colab_render.import_token_json", text="Import", icon="IMPORT")

    # 2. Runtime Settings
    rbox = layout.box()
    rbox.label(text="Colab Runtime", icon="PREFERENCES")
    rbox.prop(props, "accelerator")
    rrow = rbox.row(align=True)
    rrow.prop(props, "high_mem")
    rrow.prop(props, "auto_unassign")
    rbox.prop(props, "reuse_runtime")
    rbox.prop(props, "blender_version", text="Blender Ver")

    # 3. Render Job Settings
    jbox = layout.box()
    jbox.label(text="Render Job", icon="RENDER_STILL")
    jbox.prop(props, "render_mode", expand=True)
    if props.render_mode == "CUSTOM":
        jbox.prop(props, "custom_frames")
    jbox.prop(props, "engine_override")
    jbox.prop(props, "samples_override")
    jbox.prop(props, "output_dir")
    jrow = jbox.row(align=True)
    jrow.prop(props, "pack_external")
    jrow.prop(props, "auto_import_image")
    jbox.prop(props, "auto_import_vse")

    # 4. Actions
    act = layout.row(align=True)
    act.scale_y = 1.4
    if snap["running"]:
        act.operator("colab_render.cancel_render", icon="CANCEL")
    else:
        act.operator("colab_render.start_render", icon="RENDER_ANIMATION")

    util = layout.row(align=True)
    util.operator("colab_render.load_last_render", icon="IMAGE_DATA")
    util.operator("colab_render.open_output_folder", icon="FILE_FOLDER")

    # 5. Live Status & Logs
    sbox = layout.box()
    sbox.label(text=_STATUS_BANNER, icon="INFO")
    if snap["total_frames"] > 0:
        pct = int((snap["done_count"] / max(1, snap["total_frames"])) * 100)
        sbox.label(text=f"Progress: {snap['done_count']}/{snap['total_frames']} frames ({pct}%)")
    for w in snap["workers"]:
        line = f"{w.email}: {w.phase}"
        if w.detail:
            line += f" — {w.detail}"
        if w.frames_done:
            line += f" ({w.frames_done} done)"
        sbox.label(text=line, icon="ERROR" if w.phase == "Error" else "DOT")
    if snap["logs"]:
        lbox = sbox.box()
        for line in snap["logs"][-6:]:
            lbox.label(text=line[-85:])


class CRF_PT_SidebarPanel(bpy.types.Panel):
    bl_label = "Colab Render Farm"
    bl_idname = "CRF_PT_sidebar_panel"
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_category = "Colab Render"

    def draw(self, context):
        _draw_panel(self.layout, context)


class CRF_PT_RenderPanel(bpy.types.Panel):
    bl_label = "Colab Render Farm"
    bl_idname = "CRF_PT_render_panel"
    bl_space_type = "PROPERTIES"
    bl_region_type = "WINDOW"
    bl_context = "render"
    bl_options = {"DEFAULT_CLOSED"}

    def draw(self, context):
        _draw_panel(self.layout, context)


# ---------------------------------------------------------------------------
# Registration
# ---------------------------------------------------------------------------

CLASSES = (
    CRF_AccountItem,
    CRF_SceneProperties,
    CRF_UL_Accounts,
    CRF_OT_AddAccount,
    CRF_OT_CompleteLogin,
    CRF_OT_CancelLogin,
    CRF_OT_ImportTokenJSON,
    CRF_OT_RemoveAccount,
    CRF_OT_RefreshAccounts,
    CRF_OT_TestConnection,
    CRF_OT_StartRender,
    CRF_OT_CancelRender,
    CRF_OT_LoadLastRender,
    CRF_OT_OpenOutputFolder,
    CRF_PT_SidebarPanel,
    CRF_PT_RenderPanel,
)


def register() -> None:
    for cls in CLASSES:
        bpy.utils.register_class(cls)
    bpy.types.Scene.colab_render = PointerProperty(type=CRF_SceneProperties)
    _ensure_timer()


def unregister() -> None:
    global _TIMER_REGISTERED, _INITIAL_SYNC_DONE
    if _TIMER_REGISTERED and bpy.app.timers.is_registered(_poll_timer):
        bpy.app.timers.unregister(_poll_timer)
    _TIMER_REGISTERED = False
    _INITIAL_SYNC_DONE = False
    if hasattr(bpy.types.Scene, "colab_render"):
        del bpy.types.Scene.colab_render
    for cls in reversed(CLASSES):
        bpy.utils.unregister_class(cls)
