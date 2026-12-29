"""Remote Colab script generators for installing Blender and rendering frames."""

from __future__ import annotations

import json
import re
from typing import Dict, List, Optional

EVENT_PREFIX = "CRF_EVENT:"


def blender_download_url(version: str) -> str:
    """Return the official Blender Linux x64 archive URL for ``version`` (e.g. '5.1.1')."""
    clean = version.strip()
    m = re.match(r"^(\d+\.\d+)(?:\.\d+)?$", clean)
    if not m:
        raise ValueError(f"Invalid Blender version string: {version!r}")
    major_minor = m.group(1)
    if clean.count(".") == 1:
        clean = f"{clean}.0"
    return f"https://download.blender.org/release/Blender{major_minor}/blender-{clean}-linux-x64.tar.xz"


def build_probe_script() -> str:
    """Return a tiny diagnostic script to verify connectivity, GPU, and Contents root."""
    return r'''
import json, os, shutil, subprocess, sys
info = {
    "cwd": os.getcwd(),
    "python": sys.version.split()[0],
    "cpu_count": os.cpu_count(),
    "disk_free_gb": round(shutil.disk_usage("/content" if os.path.exists("/content") else "/").free / (1024**3), 1),
    "gpu": None,
}
try:
    out = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"],
        stderr=subprocess.DEVNULL,
        text=True,
        timeout=10,
    ).strip()
    if out:
        info["gpu"] = out.splitlines()[0]
except Exception:
    info["gpu"] = None
print("CRF_EVENT:" + json.dumps({"type": "probe", **info}))
'''


def build_setup_blender_script(blender_version: str, cache_dir: str = "/content/blender_cache") -> str:
    """Return Python code that downloads, extracts, and caches Blender Linux x64 on Colab."""
    parts = blender_version.strip().split(".")
    if len(parts) == 2:
        blender_version = f"{parts[0]}.{parts[1]}.0"
    major_minor = ".".join(blender_version.split(".")[:2])
    url = blender_download_url(blender_version)
    fallback_url = f"https://download.blender.org/release/Blender{major_minor}/blender-{major_minor}.0-linux-x64.tar.xz"

    return f'''
import glob, json, os, shutil, subprocess, sys, tarfile, urllib.request

CACHE_DIR = {cache_dir!r}
VERSION = {blender_version!r}
URLS = [{url!r}, {fallback_url!r}]
os.makedirs(CACHE_DIR, exist_ok=True)

def emit(evt):
    print("CRF_EVENT:" + json.dumps(evt), flush=True)

def find_blender_bin(ver_prefix):
    for pat in (
        os.path.join(CACHE_DIR, f"blender-{{ver_prefix}}*-linux-x64", "blender"),
        os.path.join(CACHE_DIR, "blender-*-linux-x64", "blender"),
    ):
        matches = sorted(glob.glob(pat))
        for m in matches:
            if os.path.isfile(m) and os.access(m, os.X_OK):
                return m
    return None

# Ensure required runtime shared libs exist (safe no-op if already installed).
try:
    missing_libs = subprocess.run(
        ["bash", "-lc", "ldconfig -p | grep -q libXi.so.6 && ldconfig -p | grep -q libSM.so.6 && ldconfig -p | grep -q libXrender.so.1"],
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
    ).returncode != 0
    if missing_libs and shutil.which("apt-get"):
        emit({{"type": "status", "message": "Installing minimal Linux display libs for Blender..."}})
        subprocess.run(
            ["apt-get", "update", "-qq"],
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=False,
        )
        subprocess.run(
            ["apt-get", "install", "-y", "-qq", "libxi6", "libsm6", "libxrender1", "libxfixes3", "libxkbcommon0", "libgl1", "libgomp1", "xz-utils"],
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=False,
        )
except Exception as e:
    emit({{"type": "warn", "message": f"Optional lib check skipped: {{e}}"}})

blender_bin = find_blender_bin(VERSION)
if not blender_bin:
    archive_path = os.path.join(CACHE_DIR, "blender.tar.xz")
    downloaded = None
    for candidate in dict.fromkeys(URLS):
        try:
            emit({{"type": "status", "message": f"Downloading Blender from {{candidate}}..."}})
            if shutil.which("curl"):
                rc = subprocess.run(["curl", "-fSL", "--retry", "3", "-o", archive_path, candidate]).returncode
                if rc == 0 and os.path.getsize(archive_path) > 50_000_000:
                    downloaded = candidate
                    break
            else:
                urllib.request.urlretrieve(candidate, archive_path)
                if os.path.getsize(archive_path) > 50_000_000:
                    downloaded = candidate
                    break
        except Exception as exc:
            emit({{"type": "warn", "message": f"Download attempt failed for {{candidate}}: {{exc}}"}})
    if not downloaded:
        raise RuntimeError(f"Failed to download Blender {{VERSION}} Linux archive.")

    emit({{"type": "status", "message": "Extracting Blender archive..."}})
    rc = subprocess.run(["tar", "-xf", archive_path, "-C", CACHE_DIR]).returncode
    if rc != 0:
        with tarfile.open(archive_path, "r:xz") as tf:
            tf.extractall(CACHE_DIR)
    try:
        os.remove(archive_path)
    except OSError:
        pass
    blender_bin = find_blender_bin(VERSION)

if not blender_bin:
    raise RuntimeError("Blender binary not found after extraction.")

ver_out = subprocess.check_output([blender_bin, "--version"], text=True).splitlines()[0]
emit({{"type": "blender_ready", "binary": blender_bin, "version": ver_out}})
'''


def build_render_script(
    *,
    blender_binary: str,
    remote_blend_path: str,
    remote_out_dir: str,
    frames: List[int],
    engine_override: str = "AUTO",
    samples_override: int = 0,
    prefer_optix: bool = True,
    file_format: str = "PNG",
) -> str:
    """Return Python code that invokes headless Blender to render ``frames``."""
    helper_py = r'''
import json, os, sys
import bpy

cfg = json.loads(os.environ["CRF_RENDER_CONFIG"])
scene = bpy.context.scene

# Output config
out_dir = cfg["out_dir"]
os.makedirs(out_dir, exist_ok=True)
fmt = cfg.get("file_format", "PNG").upper()
scene.render.image_settings.file_format = fmt
scene.render.use_overwrite = True
scene.render.use_file_extension = True

# Engine override if requested
eng_override = cfg.get("engine_override", "AUTO").upper()
if eng_override in ("CYCLES", "BLENDER_EEVEE", "BLENDER_EEVEE_NEXT", "BLENDER_WORKBENCH"):
    if eng_override == "BLENDER_EEVEE_NEXT" and bpy.app.version >= (5, 0, 0):
        eng_override = "BLENDER_EEVEE"
    scene.render.engine = eng_override

# Configure Cycles GPU automatically if available
active_device = "CPU"
if scene.render.engine == "CYCLES":
    prefs = bpy.context.preferences.addons.get("cycles")
    cprefs = prefs.preferences if prefs else None
    gpu_selected = False
    if cprefs is not None:
        order = ("OPTIX", "CUDA") if cfg.get("prefer_optix", True) else ("CUDA", "OPTIX")
        for backend in order:
            try:
                cprefs.compute_device_type = backend
                cprefs.get_devices()
                devs = [d for d in cprefs.devices if d.type == backend]
                if devs:
                    for d in cprefs.devices:
                        d.use = (d.type == backend)
                    scene.cycles.device = "GPU"
                    active_device = f"{backend}:{devs[0].name}"
                    gpu_selected = True
                    break
            except Exception:
                continue
    if not gpu_selected:
        scene.cycles.device = "CPU"
        active_device = "CPU"

if cfg.get("samples_override", 0) > 0 and scene.render.engine == "CYCLES":
    scene.cycles.samples = int(cfg["samples_override"])

print("CRF_EVENT:" + json.dumps({
    "type": "render_config",
    "engine": scene.render.engine,
    "device": active_device,
    "resolution": [scene.render.resolution_x, scene.render.resolution_y, scene.render.resolution_percentage],
    "samples": getattr(scene.cycles, "samples", None) if scene.render.engine == "CYCLES" else None,
}), flush=True)

for frame in cfg["frames"]:
    scene.frame_set(int(frame))
    stem = f"frame_{int(frame):04d}"
    scene.render.filepath = os.path.join(out_dir, stem)
    before = set(os.listdir(out_dir))
    bpy.ops.render.render(write_still=True)
    after = set(os.listdir(out_dir))
    created = sorted(f for f in (after - before) if f.startswith(stem))
    if not created:
        created = sorted(f for f in after if f.startswith(stem))
    if not created:
        raise RuntimeError(f"Frame {frame} finished but no output file found in {out_dir}")
    out_path = os.path.join(out_dir, created[-1])
    print("CRF_EVENT:" + json.dumps({
        "type": "frame_done",
        "frame": int(frame),
        "path": out_path,
        "filename": created[-1],
        "size_bytes": os.path.getsize(out_path),
    }), flush=True)
'''

    cfg = {
        "out_dir": remote_out_dir,
        "frames": [int(f) for f in frames],
        "engine_override": engine_override,
        "samples_override": int(samples_override),
        "prefer_optix": bool(prefer_optix),
        "file_format": file_format,
    }
    return f'''
import json, os, re, subprocess, sys, time

os.makedirs({remote_out_dir!r}, exist_ok=True)
helper_path = os.path.join({remote_out_dir!r}, "_crf_render_helper.py")
with open(helper_path, "w", encoding="utf-8") as f:
    f.write({helper_py!r})

env = os.environ.copy()
env["CRF_RENDER_CONFIG"] = {json.dumps(cfg)!r}

cmd = [{blender_binary!r}, "--background", {remote_blend_path!r}, "--python", helper_path]
t0 = time.monotonic()
proc = subprocess.Popen(
    cmd,
    stdout=subprocess.PIPE,
    stderr=subprocess.STDOUT,
    text=True,
    bufsize=1,
    env=env,
)
sample_re = re.compile(r"Sample\\s+(\\d+)/(\\d+)")
last_sample_emit = 0.0
tail = []
for raw_line in proc.stdout:
    line = raw_line.rstrip("\\n")
    if line.startswith("CRF_EVENT:"):
        print(line, flush=True)
        continue
    tail.append(line)
    if len(tail) > 40:
        tail.pop(0)
    m = sample_re.search(line)
    if m:
        now = time.monotonic()
        if now - last_sample_emit >= 2.0 or m.group(1) == m.group(2):
            last_sample_emit = now
            print("CRF_EVENT:" + json.dumps({{"type": "sample", "current": int(m.group(1)), "total": int(m.group(2))}}), flush=True)
    elif any(k in line for k in ("Error", "ERROR", "Traceback", "Exception")) and "HIPEW" not in line:
        print("CRF_EVENT:" + json.dumps({{"type": "log", "message": line[:300]}}), flush=True)

rc = proc.wait()
elapsed = round(time.monotonic() - t0, 2)
if rc != 0:
    print("CRF_EVENT:" + json.dumps({{"type": "error", "message": f"Blender exited with code {{rc}}", "tail": tail[-15:]}}), flush=True)
    raise RuntimeError(f"Blender render failed (exit code {{rc}}): " + "\\n".join(tail[-10:]))

print("CRF_EVENT:" + json.dumps({{"type": "chunk_done", "elapsed_sec": elapsed}}), flush=True)
'''


def parse_event_lines(text: str) -> List[Dict]:
    """Extract JSON dicts from stdout lines prefixed with ``CRF_EVENT:``."""
    events: List[Dict] = []
    for line in text.splitlines():
        s = line.strip()
        if s.startswith(EVENT_PREFIX):
            try:
                events.append(json.loads(s[len(EVENT_PREFIX):]))
            except json.JSONDecodeError:
                continue
    return events
