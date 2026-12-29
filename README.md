# Colab Render Farm

[![Blender 4.2+](https://img.shields.io/badge/Blender-4.2%2B%20%7C%205.1-orange)](https://www.blender.org/)
[![License: GPL-3.0-or-later](https://img.shields.io/badge/License-GPL--3.0--or--later-blue.svg)](LICENSE)

Pure-Python Blender extension that signs in to **1 or more Google accounts**, dispatches single-frame or animation renders to **Google Colab GPUs in parallel**, and loads finished outputs straight back into Blender — **no WSL, Docker, or extra `pip` packages required**.

![Sample render produced on Google Colab Tesla T4](docs/sample_room_render.png)
*Sample `1280×720` Cycles (`OPTIX:Tesla T4`, 64 samples) room rendered on Google Colab directly via `colab_render_farm`.*

## Features
- **Multi-account Google OAuth2**: Add 1 or more Google accounts with independent auto-refreshing tokens stored locally under Blender's extension user directory.
  - Default **Sign In with Google** copy-paste flow (uses the public `google-colab-cli` desktop OAuth client — zero localhost port conflicts).
  - Optional custom Desktop `client_secret.json` (uses a `127.0.0.1` loopback server with PKCE S256).
  - Optional **Import Token JSON** for existing authorized-user credential files.
- **Direct Google Colab connection**: Pure-Python Tunnel API (`/tun/m/*`) + Public API probe, live CCU balance display, one-click **Test** connection probe, gentle pacing/backoff, and Jupyter Kernel WebSocket streaming.
- **Automatic GPU setup**: Downloads and caches the matching Blender Linux x64 release on Colab, enables **Cycles OptiX / CUDA** automatically (with CPU fallback), and verifies `.blend` uploads via SHA-256 (4 MiB chunked for large scenes).
- **Parallel animation farm**: Splits frames dynamically across all enabled accounts so faster GPUs pull more work.
- **Auto-unassign**: Releases Colab runtimes automatically after finishing, failing, or cancelling so compute units aren't wasted.
- **Direct Blender import**: Downloads frames as they finish into the **Image Editor** and optionally adds multi-frame sequences as an **Image Strip in the VSE**.

## Installation
1. Download `colab_render_farm-1.0.0.zip` from the [Releases](https://github.com/avinash893/colab-render-farm/releases) page.
2. In Blender (`4.2+` / `5.1`), go to **Edit → Preferences → Get Extensions → ▾ → Install from Disk...** and select the `.zip` (or drag and drop it into Blender).
3. Enable **Colab Render Farm**.

## Quick Start
1. Open **3D Viewport → Sidebar (`N`) → `Colab Render`** (also under **Properties → Render → `Colab Render Farm`**).
2. Click **Sign In with Google**, approve access in the browser, paste the authorization code back into Blender, and click **Complete Sign-In**. Repeat for additional accounts.
3. Click **Test** to verify live Colab connectivity and balance.
4. Choose an accelerator (`T4` recommended), render mode (`Current Frame` / `Animation Range` / `Custom Frames`), and click **Render on Colab**.

## Free vs Paid Colab
- **Colab Free**: Works with **T4 GPU / CPU** via the Tunnel API, subject to dynamic availability and standard free-tier runtime/idle limits.
- **Colab Pro / Pay-As-You-Go**: Adds access to faster accelerators (`L4`, `A100`, `H100`, High-RAM) when available on your account.

> **Important:** Multi-account support is intended for legitimate separate accounts/projects (e.g., personal + studio). Respect [Google Colab's Terms of Service](https://research.google.com/colaboratory/faq.html) — do not cycle free accounts to evade usage quotas.

## Security Note
- The default OAuth client in `auth.py` is the public installed-app client shipped with [`googlecolab/google-colab-cli`](https://github.com/googlecolab/google-colab-cli). You can supply your own Google Cloud Desktop OAuth `client_secret.json` in the panel at any time.
- OAuth tokens are stored locally with restricted file permissions in Blender's extension user folder — never uploaded anywhere except Google's official OAuth token endpoint.

## Development & Tests
Run the unit & multi-account concurrency suite with Blender's bundled Python (or Python 3.10+ with `requests` and `websockets`):

```bash
python -m unittest discover -s tests -v
```

Validate or rebuild the extension package:

```bash
blender --command extension validate colab_render_farm
blender --command extension build --source-dir colab_render_farm --output-dir dist
```

## License
[GPL-3.0-or-later](LICENSE)
