# Linux 4 GB GPU / NVENC tuning (fork additions)

### Debugging Intel VAAPI open failures (`Failed to open Intel VAAPI device`)

The backend now registers an `av_log` bridge so **FFmpeg and libva's own error/warning messages** are forwarded to ALVR's `Warn` log and `/tmp/alvr-tuning-build.log` (previously they only went to `vrserver` stderr, invisible in dashboard). Before opening the device it logs node `vendor=`, `kernel_driver=`, `LIBVA_DRIVER_NAME` env, and forced driver name; on success it logs `INTEL VAAPI OPENED OK ... vendor_string=` and then `INTEL QUICK SYNC ACTIVE`.

Notes and env knobs for common hybrid-laptop failures:
- `intel-media-driver` (driver **`iHD`**) is required — old `libva-intel-driver` (`i965`) does **not** support Alder Lake Gen12. Host check: `vainfo --display drm --device /dev/dri/renderD128 | head -20` must say `Driver version: Intel iHD driver`.
- The backend now passes FFmpeg's `"driver"` option (`vaSetDriverName`) defaulting to **`iHD`**, overriding a stray `LIBVA_DRIVER_NAME=nvidia` env var on Intel nodes.
- `ALVR_INTEL_VAAPI_DRIVER`: override driver name (default `iHD`; set `none` or empty to not force via option).
- If host `vainfo` works **but** `vrserver` fails inside Steam's runtime (libva inside Steam runtime looks in its bundled driver dir), try adding to SteamVR launch options:
  `LIBVA_DRIVERS_PATH=/usr/lib/dri` (or `/usr/lib/x86_64-linux-gnu/dri` if that's where `iHD_drv_video.so` is — on Arch it is `/usr/lib/dri`).

## Server-side spatial upscalers: FSR1 or CAS (no client rebuild, works with NVENC and QSV)

Unlike XeSS or FSR2/3 (temporal upscalers needing motion vectors, depth and jitter — unavailable in ALVR's post-compositor image), **spatial-only** upscalers run cleanly on ALVR's final stereo frame on the **NVIDIA GPU where ALVR already renders**, before encoding. Running them on Intel after the NV12 bridge would add another PCIe round-trip and Vulkan device sync.

Two algorithms selectable in **Video → Server-side FSR1 upscaling** → **Upscaler algorithm**:
- **FSR 1 (EASU+RCAS):** 2 passes (`fsr1_easu` → `fsr1_rcas_warp`). Sharpest edge reconstruction, needs a full-resolution intermediate staging image. Best at moderate upscale ratios (roughly 1.3x–2x linear). At very low input resolutions (like 800p to a much larger encode size) EASU's strong directional filtering can look blocky or ringy.
- **CAS (single-pass, lighter):** 1 pass (`cas_scale_warp`) — AMD's official CAS scaling filter with ALVR warp folded in. **No intermediate RGBA image, lower GPU cost and latency**, and AMD CAS handles large ratios smoothly up to **4x area** (e.g. 800p → 1100p/1440p) without FSR1's directional edge-clumping look. Slightly softer/finer grain than FSR1.

**Live resolution switching:** dimensions come from push constants each frame (`usesDynamicDims`), not resolution-baked constants. Switching SteamVR resolution (800p ↔ 1100p ↔ custom) uses ALVR's **live texture swap** (`Swapped in new WxH textures, encoder kept`) instead of tearing down and rebuilding the QSV encoder session — no black-screen pause from encoder rebuilds.

Other details:
- **Sharpness slider:** FSR1 maps 0–100 to RCAS stops (`exp2`); CAS maps 0–100 directly to CAS's `sharpness` parameter (for CAS, `40–60` is a good range; CAS sharpness `0` = AMD's default low-ringing level, `100` = max).
- **Env overrides:** `ALVR_SERVER_UPSCALER=fsr1|cas|off` and `ALVR_UPSCALER_SHARPNESS=0..100`.
- **Verify:** look for `=== SERVER UPSCALER ACTIVE algo=FSR1|CAS <inW>x<inH> -> <outW>x<outH> ... live_resize=1 ===` in dashboard Log and `/tmp/alvr-tuning-build.log`.
- **Limits:** disabled automatically (with a warning) if foveated encoding (FFR) is on. Per-eye clamping prevents stereo seam bleed. CAS/FSR1 area limit: keep upscale ≤ 4x area (≤ 2x linear).

## Client-side effects (requires client APK rebuild — works on Pico, not Meta-only)

Built on branch `fix/linux-4gb-tuning` for `alvr/client_openxr` (package `alvr.client.dev`). Protocol ID is still `21-dev14` and settings travel as JSON with defaults, so server and rebuilt client pair cleanly. **No `prepare-deps` needed for the server**; server changes are only in `alvr_session` JSON settings schema.

### Why stock client post-effects / SGSR were broken on Pico
- `clientside_post_processing` was applied exclusively via `CompositionLayerSettingsFB` (`XR_FB_composition_layer_settings`) — a Meta/Facebook OpenXR extension unsupported by Pico's OpenXR runtime. Stock code dropped it to `None`.
- Stock SGSR (`upscaling`) only enlarged the OpenXR swapchain by `upscale_factor` (1.5x) without lowering server encode resolution, and used Qualcomm's `textureGather` swizzle port (fragile across drivers).

### What this client patch does
1. **New `Video → Client effects (upscaler + film grain)` group** (Switch, off by default, `steamvr-restart` flag so dashboard groups restart cleanly). Everything runs inside ALVR's own `StreamRenderer` fragment shader on the headset GPU — no OpenXR extension dependency:
   - **Client upscaler** button group:
     - `Off` (normal bilinear sample)
     - `SGSR`: Qualcomm SGSR v1-style directional luma filter ported with explicit `textureLoad` integer texel coordinates on a symmetric 12-tap neighborhood (no `textureGather` ordering ambiguity), luma gradient direction + anisotropic Lanczos2 weights, neighborhood-clamped luma delta added to RGB. Sharpness slider `0..100` maps to SGSR edge sharpness `0.0..4.0` (`50` = official `2.0`).
     - `AMD CAS`: AMD's official CAS scaling filter in **one pass** (full RGB filtering + contrast-adaptive sharpening, `0..100` maps to CAS sharpness `0.0..1.0`, `40–60` good starting point).
     - `FSR 1 (sharpest)`: AMD FSR 1 **EASU** edge-adaptive full-RGB 12-tap kernel (strongest visible upscaling improvement — much more noticeable than SGSR's mild ±23/255 luma delta or CAS's gentle sharpening). Sharpness `50` = stock EASU kernel lobe, `50–80` crisper, `100` tightest kernel.
   - **Big dark/mid film grain layer** (sliders `big_grain_strength` 0–100 default 20 → `bigStrength` 0.03, `big_grain_size` px default 4, `big_grain_speed` default 1): uses `postFilmNoise` with pixel-quantized clumps (`floor(fragCoord/bigSize)*bigSize`) and luma weight `w = 1 - smoothstep(0.35, 0.85, luma)` so clumps mostly affect darks and midtones and fade before highlights (`0` strength disables big grain independently of fine grain).
   - When `Client upscaler` is `SGSR` or `AMD CAS`, the OpenXR swapchains are allocated at **native headset recommended resolution** (`views_config[0].recommended_image_rect_width/height`), and the shader upscales the decoded stream into them.
   - **Film grain (`0 = off`, `1–100` strength, `50` = classic):** added **after decode** on the client → **zero stream bitrate cost** and never quantized away by QSV/NVENC. Uses the multiplicative mod-based grain formula `1.0 - (mod((mod(x,13)+1)*(mod(x,123)+1), 0.01) - 0.005) * strength` with `x = (uv.x+4)*(uv.y+4)*phase` (debug center line omitted; `%` used for positive float modulo in WGSL; phase wrapped for fp32 precision stability). When animated, `phase = mod(time*10, 64)`. Multiplicative grain scales pixel brightness without lifting blacks.
2. **Existing `Client-side post-processing` (`clientside_post_processing`) now works on Pico:** when `XR_FB_composition_layer_settings` is absent, `StreamRenderer` applies its `sharpening` (`Normal`/`Quality`) inside the client shader using `RealTimeConfig.clientside_post_processing` — which is already marked `real-time` on the server, so **changing that setting updates sharpening live without restarting the stream**! On Quest (where the FB extension exists) runtime layer flags are still used so there is no double sharpening.

### Recommended way to use client upscaling with QSV (biggest win for your 4 GB RTX 3050 Ti)
- Enable **Video → Client effects** → `Client upscaler = SGSR` (or `AMD CAS`) and connect once with client upscaling active so OpenXR swapchains are native-sized.
- Set **Video → Transcoding view resolution** (server encode resolution) **lower** than native — e.g. **`1200`–`1400`** px per eye (keep `Emulated headset view resolution` / SteamVR render res moderate as well so SteamVR renders fewer pixels too, or higher if game renders it).
- Result: server NV12 bridge copy and QSV encode scale **linearly with encode pixels** (dropping encode from ~1856² to ~1250² cuts `upload_ms` roughly in half and lowers QSV HW encode time and stream bitrate), then Pico's GPU upscales cleanly to native swapchain with SGSR/CAS.
- For pure film grain (no upscaling), enable `Client effects` with `Client upscaler = Off` and `Film grain = 15–35` — only post-decode grain on native stream, no extra encode cost.

### Building the client APK on your machine
Repo manifest `alvr/client_openxr/Cargo.toml` has `package = "alvr.client.dev"`. If you already built `dev14` from this repo (`cargo-apk`, `cargo-ndk`, Android NDK and OpenXR loaders in `deps/` are already set up):

```bash
cd /path/to/ALVR_vibe_linux_fix
git pull --ff-only origin fix/linux-4gb-tuning
# Protocol pre part is unchanged (still 21-dev14), package name is alvr.client.dev
cargo xtask build-client --release
```

Output APK: **`build/alvr_client_android/alvr_client_android.apk`**.

Install over ADB to your headset:
```bash
adb install -r build/alvr_client_android/alvr_client_android.apk
# If signature mismatch (INSTALL_FAILED_UPDATE_INCOMPATIBLE) because this build
# auto-generates debug.keystore while your old dev APK used another key:
adb uninstall alvr.client.dev && adb install build/alvr_client_android/alvr_client_android.apk
```
(Or set `CARGO_APK_RELEASE_KEYSTORE=/path/to/your/previous.keystore` + `CARGO_APK_RELEASE_KEYSTORE_PASSWORD` env before `build-client` to keep the original signing key and update in place without uninstalling.)

Note: `cargo xtask package-client` runs `dependencies::build_android_deps(...)` and `Profile::Distribution` — use it only if you want the full packaged distribution build; `build-client --release` is much faster when deps are already present.

### Fixed: client never reconnects after server shutdown / TCP timeout
Root cause in `alvr/sockets/src/stream_socket/tcp.rs` `MultiplexedTcpReader::recv`:
- The header `peek()` loop only broke on `count == PACKET_PREFIX_SIZE`, and the payload loop only advanced `cursor += recv(...)`. On TCP EOF (`Ok(0)` — exactly what the OS delivers when the server process closes the socket or dies), `count`/`read` is `0` → **infinite busy loop inside `stream_socket.recv()`**.
- That thread (`stream_receive_thread`) is joined in `client_core` `connection_pipeline` teardown → `.join()` blocked forever → `connection_lifecycle_loop` never ran again → client stayed unconnectable until the APK was restarted.
- Fix: `tcp.rs` now treats `0` reads/peeks as EOF (`ConnectionError::Other`) and backs off 1 ms on partial prefix peeks; also client `connection.rs` no longer holds `ctx.state` write lock across the pipeline or blocks on a predicate-less `Condvar` — worker threads set `ConnectionState::Disconnecting` immediately on error/timeout and main polls `is_streaming` every 50 ms, then joins threads (bounded read timeouts) and returns to auto-discovery within a few seconds. (Server side also benefits from the `tcp.rs` EOF fix — dead TCP peers no longer spin reader threads.)

## Server film grain filter (optional, off by default)

Adds procedural film grain on **NVIDIA in ALVR's final existing Vulkan pass** (`quad` / `color` / `fsr1_rcas_warp` / `cas_scale_warp`) — **no extra pass, no extra intermediate texture**, negligible latency.

- Enable in **Video → Server film grain filter** (`amount` 0–100, default 20; `Animate film grain` toggle).
- Like your Shadertoy snippet it uses `fract(sin(dot(uv, ...)*2.0) * 43758.5453)` hash and `(sin(time) + 2.5)` breathing modulation, with two small improvements:
  - Noise is **centered around zero** (`(noise - 0.5) * mdf`) instead of pure subtraction — pure `tex - noise*mdf` would darken overall image brightness by `0.5*mdf` and crush shadow detail.
  - A per-frame seed is mixed into the hash so the grain pattern itself changes every frame (animated mode), rather than a static pattern only changing brightness.
- **Encoder caveat (you called it correctly):** server-side grain is added **before** HEVC/H.264 compression, so the encoder spends bitrate trying to code pseudo-random high-frequency noise (raising target bitrate spikes or reducing quality budget for edges). Client-side grain applied **after decode on the headset** costs zero stream bitrate and is the better long-term place if you rebuild the client.
- **Env overrides:** `ALVR_FILM_GRAIN=0..100` (percentage) and `ALVR_FILM_GRAIN_ANIMATE=0|1` (read every frame once binary is running).

## Intel Quick Sync (Alder Lake iGPU) encoder backend

Offloads ALVR's **encoder** to Intel Quick Sync (`VAAPI` via `iHD`) while game, SteamVR compositor and ALVR's Vulkan compose/warp/FFR renderer stay on NVIDIA. Frees roughly ~350–600 MB of NVIDIA VRAM (CUDA context + NVENC input/internal surfaces). SteamVR compositor and per-eye render cannot move to Intel because cross-vendor Vulkan imports of SteamVR's NVIDIA swap textures fail.

**How it works:**
1. After ALVR's normal Vulkan render pass on NVIDIA, a compute shader (`nv12_readback.comp`) converts the final RGBA image to **NV12** (BT.709 full-range, 1.5 B/px instead of 4 B/px) directly into a host-visible linear `VkBuffer` (in RAM, no NVIDIA VRAM for the buffer). Waits on a Vulkan fence — no CUDA context, no `cuStreamSynchronize`, no NVENC.
2. A dedicated thread uploads host NV12 frames (from CPU-cacheable coherent host RAM) into VAAPI surfaces (`av_hwframe_transfer_data`) drawn from a **dynamic** VAAPI surface pool (`initial_pool_size=0`) and encodes `h264_vaapi` or `hevc_vaapi` with `compression_level=7` (fastest), `async_depth=1` (encodes the exact frame pushed this tick — lowest motion-to-photon latency), CBR (500 ms VBV), `refs=1` and `max_b_frames = 0`.

**Bitrate note (important for latency):** FFmpeg's VAAPI encoders only apply `VAEncMiscParameterTypeRateControl` at `avcodec_open2` — runtime bitrate changes from ALVR's **Adaptive** bitrate controller are ignored by Intel HW. If you use **Adaptive** with Intel QSV, ALVR's target bitrate oscillates (yellow graph line) while HW keeps encoding at the open bitrate (flat white throughput line), which can build network/decoder queues and raise motion-to-photon latency. **Use Video → Bitrate mode → Constant** (e.g. `120–150 Mbps` for USB 3.0) with Intel QSV. `Packet wait timeout (ms)` should be ~`12` when `async_depth=1` so `present()` actually waits for and returns the current frame's packet (~9–11 ms total bridge+encode).
3. Overload safety: only **unencoded input jobs** are dropped when queue is full — already-encoded packets are sent in order with their own `pts`, so P-frame reference chains never corrupt. **IDR requests are never lost**: if an IDR frame is dropped by backpressure or queue trimming, its IDR flag is carried over to the next frame that actually enters the encoder (`m_idrPending`).

### Toggle in dashboard settings (restart SteamVR after changing)

- **Video → Encode on Intel iGPU (Quick Sync)** — main toggle (default `false`).
- **Video → Encoder config → Intel Quick Sync (iGPU) encoder**:
  - `Unencoded queue depth` (default `1`, range 1–4)
  - `Packet wait timeout (ms)` (default `12` — fits upload ~4 ms + HW encode sync inside one 72 Hz frame)
  - `Fall back to NVENC on Intel failure` (default `true` — safe to try: if Intel VAAPI fails to init, it warns and keeps running on NVENC)
  - `QSV compression level (speed)` (default `7` = fastest; `0` = driver default quality; `1` = higher quality, slower)
  - `QSV internal parallelism` (`async_depth`, default `1`, range 1–4; `1` = lowest latency, `2+` adds ~1 frame of pipeline latency per unit)

Prerequisites on the RTX host: `sudo pacman -S --needed intel-media-driver libva libva-utils` and verify `vainfo --display drm --device /dev/dri/by-path/pci-0000:00:02.0-render` shows `VAEntrypointEncSlice` or `EncSliceLP` for H264/HEVC. Codec must be HEVC or H.264 (AV1 falls back to NVENC on Alder Lake-P). **No `prepare-deps` or client rebuild needed** — FFmpeg already builds `h264_vaapi`/`hevc_vaapi` alongside NVENC.

### Env overrides (put in SteamVR launch options)

| Env var | Values / default | Meaning |
|---|---|---|
| `ALVR_ENCODER_BACKEND` | `nvenc` / `vaapi-intel` (default: setting toggle) | Fast backend switch without touching session.json |
| `ALVR_INTEL_VAAPI_DEVICE` | e.g. `/dev/dri/renderD128` (default: auto scan `/sys/class/drm/renderD*/device/vendor` for `0x8086`) | Force Intel render node |
| `ALVR_INTEL_VAAPI_DRIVER` | `iHD` (default), or `none` | Force VAAPI driver via `vaSetDriverName` |
| `ALVR_INTEL_VAAPI_QUEUE` | `1`–`4` (default setting `1`) | Unencoded input queue cap |
| `ALVR_INTEL_VAAPI_WAIT_MS` | `0`–`20` (default setting `12`) | Packet wait budget per frame |
| `ALVR_INTEL_VAAPI_FALLBACK_NVENC` | `1`/`0` (default setting `1`) | Fallback to NVENC on Intel failure |
| `ALVR_INTEL_VAAPI_COMPRESSION` | `0`–`7` (default setting `7`) | VAAPI `quality_level` (higher = faster) |
| `ALVR_INTEL_VAAPI_ASYNC_DEPTH` | `1`–`4` (default setting `1`) | FFmpeg VAAPI `async_depth` |
| `ALVR_INTEL_VAAPI_RC_MODE` | `CBR` (default), `CQP`, `VBR` | Rate control mode override |
| `ALVR_INTEL_VAAPI_QP` | `1`–`51` (default `24`) | QP when `ALVR_INTEL_VAAPI_RC_MODE=CQP` |
| `ALVR_INTEL_VAAPI_LP_MODE` | `1`/`0` (default setting `1`) | Intel `EncSliceLP` low-power VDEnc entrypoint; automatically retries standard VME entrypoint if `avcodec_open2` rejects `low_power=1` |
| `ALVR_INTEL_VAAPI_DROP_STALE_PACKETS` | `0`/`1` (default setting `0`) | `0` = never drop already-encoded P-packets from output queue: on overload the headset cleanly holds its last good decoded frame ("freeze") rather than showing broken P-frame reference-chain frames until next IDR. `1` = always chase newest packet age (opt-in low-age / glitch-prone) |

If CBR rate control still stalls, test CQP (no rate-control VBV buffering at all, ~constant latency, stream bitrate floats with scene complexity) via SteamVR launch options:
`ALVR_INTEL_VAAPI_RC_MODE=CQP ALVR_INTEL_VAAPI_QP=24 %command%`

### Verify and compare

Run `bash scripts/vram-log.sh ~/vram_nvenc_vs_qsv.txt` for each mode and compare peak VRAM (`used`) and jitter:
- Check `/tmp/alvr-tuning-build.log` (or dashboard Log): look for `=== INTEL QUICK SYNC ACTIVE codec=... device=... ===` (also printed as `Warn` when `avcodec_open2` succeeded). If Intel init failed, you will see `Intel Quick Sync unavailable (...)` and fallback message.
- Every 5 s the backend prints:
  `INTEL QSV STATS thread_fps=... packet_fps=... nv12_ms=... upload_ms=... encode_ms=... max_nv12_ms=... max_up_ms=... max_enc_ms=... drops_slot_starved=... drops_queue_unencoded=... drops_stale_packet=... errors=... y_mean=...`
  `max_*` columns are worst-frame spikes in that 5 s window (averages alone hide jitter spikes).
  - `thread_fps` / `packet_fps` should be close to headset refresh rate. If low, look at which stage is slow:
    - `nv12_ms` high → NVIDIA compute shader / readback fence wait is slow.
    - `upload_ms` high → CPU copy into VAAPI surfaces (`vaMapBuffer` / memcpy) is slow.
    - `encode_ms` high → Intel QSV submit/sync or RC mode is slow (try `compression_level=7`, `async_depth=2`/`3`, or `RC_MODE=CQP`).
  - `errors` > 0 → surface allocation or upload/send_frame errors.
  - `y_mean` should be a plausible luma mean (roughly 20–220 depending on scene; near 0 or stuck constant suggests bridge shader output is blank).
- `Encode worker drops (last 5s)` lines also reflect QSV behavior (`no_packet` when encode exceeds packet wait budget or input frames were starved).
- Compare identical resolution/codec/bitrate: `ALVR_ENCODER_BACKEND=nvenc` vs `ALVR_ENCODER_BACKEND=vaapi-intel` in SteamVR launch options. To switch backends via env you still restart SteamVR between runs.

## Visible version label (`21.0.0-dev14+vibe`) and dashboard startup log

`Cargo.toml` workspace version is set to `21.0.0-dev14+vibe` — **not** `21.0.0-dev15-vibe`. Reason: ALVR computes `protocol_id()` from `major` + `pre` (`21-dev14`). Changing `-dev14` to `-dev15-vibe` would change the protocol ID and break handshake with your already-built `21.0.0-dev14` headset client. Build metadata `+vibe` shows up in `ALVR_VERSION` Display (`v21.0.0-dev14+vibe`) — in the dashboard window title, About tab and `/version` HTTP endpoint — while leaving `pre = dev14` and the headset protocol ID unchanged.

On startup the dashboard process also writes its own Log-tab entry (via `from_dashboard: true`, visible even when not connected to any streamer):
`ALVR VIBE DASHBOARD STARTUP: version=21.0.0-dev14+vibe build_tag=... dashboard_exe=... driver_lib=...`
If window title or that line still shows `21.0.0-dev14` without `+vibe`, you launched the old installed `alvr_dashboard` binary (app menu / `/usr/bin`), not the new build. Run the dashboard binary from the new build package explicitly.

## Build stamp / proving which driver `.so` is loaded

Driver and NVENC code log a loud `Warn` banner (yellow in dashboard Log, also written to SteamVR's driver log via `DriverLog`) with git commit, dirty flag, branch, build tag and the **actual `.so` path loaded by `vrserver`**:

- `=== ALVR TUNING BUILD [cpp-init] ... | driver_lib=/path/to/driver.so | vrserver_pid=... ===` at driver init
- `=== ALVR TUNING BUILD [encoder-init] ... ===` on each encoder creation
- `=== ALVR NVENC ACTIVE v... commit=... | preset=... | driver_lib=... ===` after NVENC `avcodec_open2` succeeds
- `ALVR TUNING RUST BUILD [initialize_runtime] ... driver_root=...` via Rust logging

Pass a custom tag to make builds unmistakable:

```bash
ALVR_BUILD_TAG=ping42 cargo xtask build-streamer --release --keep-config
```

Every driver banner is also appended directly to **`/tmp/alvr-tuning-build.log`** from inside the driver `.so`, bypassing dashboard logs entirely — check it with `cat /tmp/alvr-tuning-build.log`.

If `tag=ping42` does **not** appear in the log (or `driver_lib=` points to `/usr/lib/...` / another old install directory instead of `build/alvr_streamer_linux/...`), `vrserver` is loading a different, older `.so` — copy/install the whole streamer tree or check SteamVR's registered driver path. Search the Log tab for `ALVR TUNING` or `ALVR NVENC ACTIVE`.

Changes on top of `claude/happy-einstein-9esbbg`, targeted at RTX 3050 Ti Mobile 4 GB + Intel iGPU desktop (KDE on iGPU, SteamVR/ALVR/VRChat on NVIDIA) with ALVR over USB.

## What changed in code

- **Zero NVENC output delay by default + correct timestamps**: `delay` (FFmpeg `async_depth`) defaults to `0` instead of `1`, `PushFrame` now receives the real target timestamp instead of `0` (previously every NVENC frame got `pts = 0`), and `ParseFrameNals` uses the encoded packet's own `pts` instead of the current loop's timestamp.
- **Faster, cleaner encode worker**: once writer `sync_file` fences signal in the worker's `poll`, their fds are closed and **not** imported again as Vulkan semaphores (no double fence wait), and the fixed `4 ms` guard sleep is **0 ms** when fences were ready (fallback 3 ms only when fences are missing or timed out). Sub-ms `poll` timeouts now round up instead of busy-spinning.
- **Real timings + drop counters**: `ReportPresent`/`ReportComposed` report actual measured intervals instead of hardcoded `0`. The worker logs a 5-second summary **only when frames were dropped**:
  `Encode worker drops (last 5s): mailbox_overwrite=... age_limit=... stale_generation=... no_packet=...`
- **Automatic encoder recovery instead of going permanently `Idle`**: NVENC init failures (e.g. temporary VRAM exhaustion at high resolution) and worker exceptions tear down and schedule a retry after a cooldown instead of requiring a manual client reconnect.
- **NVENC dynamic bitrate without 1 Hz resets/IDRs**:
  - C++ `SetParams` throttles bitrate reconfigurations (default: at most every 2 s and only on >= 10 % change).
  - New FFmpeg patch `alvr/xtask/patches/0009-nvenc-dynamic-bitrate-without-encoder-reset.patch` sets `resetEncoder = 0` and `forceIDR = 0` on dynamic bitrate reconfig (Windows ALVR parity; bundled FFmpeg otherwise resets NVENC and forces an IDR on every bitrate update).
- **NVENC options actually applied**: `multi_pass` from settings is now passed to `multipass`, plus env overrides for preset/tuning/multipass.
- **Color correction / PC sharpening keeps head-pose reprojection**: `color.comp` now folds the rotational warp (applied on the last pass only, so chains with FFR never double-warp), uses `textureSize` for the sharpening kernel, and no longer blocks `tryReplaceInputs` on input texture changes.
- **Opt-in software fallback**: CPU `x264` fallback on NVENC failure is disabled by default (it only supports H.264 and silently caused heavy CPU load); can be re-enabled via setting or env.
- **Lower staging VRAM**: staging images are allocated according to the number of passes actually used (single-pass chains allocate one instead of two full-stereo RGBA buffers).
- **Rebuild compatibility on modern NVIDIA drivers**: `nv-codec-headers` bumped to `13.0.19.1` (needed by NVIDIA 570+, fixes NVENC on 580+/590+/610+ drivers; PR #3434 equivalent).

## Building on the Arch RTX host

`prepare-deps --platform linux` wipes and rebuilds `deps/linux` with the new `nv-codec-headers` and the new `0009` patch. Do **not** pass `--no-nvidia` on this machine.

```bash
git submodule update --init
# Full rebuild including new FFmpeg + nv-codec-headers + 0009 patch (recommended):
cargo xtask prepare-deps --platform linux
cargo xtask build-streamer --release --keep-config
# Output: build/alvr_streamer_linux
```

- To use the LTO `distribution` profile (`lto = true` in root `Cargo.toml`), use `cargo xtask package-streamer` (slower build; archive produced).
- For a **quick C++/Rust-only iteration** (if your existing `deps/` NVENC already works), skip `prepare-deps` and just run `cargo xtask build-streamer --release --keep-config`. The C++ `SetParams` throttle works immediately; the `0009` FFmpeg patch and `nv-codec-headers` bump only apply after the next `prepare-deps`.
- Install/run using your usual method (`alvr_dashboard` inside `build/alvr_streamer_linux`), and make sure the headset client matches the streamer protocol version. No client rebuild is required for the server changes here (no new settings are sent to old client fields differently; existing client fields unchanged).

## New dashboard settings

All under **Video → Encoder config** (restart SteamVR after changing):

| Setting | Default | Env override | Meaning |
|---|---|---|---|
| `NVENC → Pipeline delay (frames)` | `0` | `ALVR_NVENC_DELAY` | Extra NVENC frames held back (`async_depth`). Keep `0`. |
| `NVENC → Surfaces (concurrent frames)` | `0` (auto = 4) | `ALVR_NVENC_SURFACES` | Registered NVENC surfaces; each pins a full RGBA CUDA input frame in VRAM. Try `3` (or `2`) on 4 GB cards; if `GetEncoded` EAGAIN / `no_packet` drops rise, go back to `0`. |
| `Software (CPU) encoding → Allow software fallback on failure` | off | `ALVR_SW_FALLBACK` | Allow CPU `x264` when hardware encoder fails (only for H.264). |
| `Linux encoder tuning → Guard sleep (ms)` | `0` | `ALVR_GUARD_SLEEP_MS` | Extra sleep on worker when writer fences were ready. When fences are missing/timed out, at least 3 ms is used unless `ALVR_NO_FENCE_GUARD_SLEEP_MS` overrides. |
| `Linux encoder tuning → Encoder retry interval (ms)` | `1500` | `ALVR_ENCODER_RETRY_MS` | Cooldown before retrying failed encoder creation (min 100 ms). |
| `Linux encoder tuning → Bitrate reconfigure interval (ms)` | `2000` | `ALVR_NVENC_RECONFIG_INTERVAL_MS` | Minimum time between forwarding dynamic bitrate updates to NVENC (`0` = no interval limit). |
| `Linux encoder tuning → Bitrate reconfigure min change (%)` | `10` | `ALVR_NVENC_RECONFIG_MIN_PCT` | Ignore dynamic bitrate changes smaller than this % of last applied bitrate (`0` = no threshold). |

## What reduces NVIDIA VRAM in this branch (and knobs to test more)

Already built in:
- **Fewer staging RGBA buffers**: single-pass chains allocate one stereo RGBA staging image instead of two (saves tens of MB depending on input render size).
- **Fewer encoder/CUDA rebuilds**: `tryReplaceInputs` now works even with color correction, and less VRAM churn avoids spiking memory usage and triggering temporary OOM.
- **Automatic OOM recovery without x264 churn**: NVENC init OOM no longer spawns a CPU x264 path or permanently kills the stream — it frees encoder/renderer resources and retries after cooldown. Your branch's own CUDA-import and CUDA-context leak fixes (`04381dce`, `ca2bc0a8`) are kept.

Knobs/config to reduce VRAM further:
1. **`NVENC → Surfaces` (`surfaces` / `ALVR_NVENC_SURFACES`)**: FFmpeg NVENC defaults to 4 surfaces and each registered input surface also pins an RGBA frame in CUDA device memory. Dropping to `3` can save roughly one full frame worth of VRAM (often 30–60 MB at VR resolutions). Only set `2` if stable — too few surfaces with async encode can cause backpressure (`no_packet` drops in the new drop log).
2. **Match resolutions to avoid oversized intermediate staging**: ALVR's `stagingImgs[0]` is allocated at **SteamVR's input render size** (`inputEyeExtent`), not encode size. Keep SteamVR render resolution and ALVR `emulated_headset_view_resolution` / `transcoding_view_resolution` equal (SteamVR per-app at 100%) so SteamVR's swap textures and ALVR staging are the smaller target size.
3. **Keep KDE/desktop apps on the Intel iGPU** (`prime-run` only on SteamVR + VR games) so compositor/desktop/browser VRAM isn't sitting in NVIDIA memory.
4. **Not yet implemented (bigger future VRAM + bandwidth win)**: converting to NV12 in ALVR's Vulkan compute shader and feeding NV12 surfaces to NVENC instead of RGBA — shrinks NVENC input surfaces and CUDA uploads from 4 bytes/pixel to 1.5 bytes/px (~60 % less). Not included in this pass because it needs on-device testing of the Vulkan layout/color conversion.

Extra environment-only NVENC knobs:

| Env var | Effect |
|---|---|
| `ALVR_NVENC_PRESET` | FFmpeg NVENC preset string (`p1` fastest … `p5`/`p6` slower, e.g. `p3` for more quality on 3050 Ti if NVENC keeps up). |
| `ALVR_NVENC_TUNING` | FFmpeg `tune`: `1` High quality, `2` Low latency (default), `3` Ultra low latency, `4` Lossless. |
| `ALVR_NVENC_MULTIPASS` | FFmpeg `multipass`: `0` Disabled, `1` Quarter resolution, `2` Full resolution. |
| `ALVR_NO_FENCE_GUARD_SLEEP_MS` | Sleep in ms when writer fences are missing/timed out (default `max(3, guard_sleep_ms)`). |
| `ALVR_FENCE_DISARM_THRESHOLD` | Consecutive writer fence poll timeouts before disabling CPU fence polling until next encoder rebuild (default `30`, `0` disables disarming). |
| `ALVR_NV_CODEC_HEADERS_VERSION` | Build-time (`prepare-deps`) override for `nv-codec-headers` tag version, e.g. `12.1.14.0` for drivers < 570. |

## Passing env overrides (important: must reach `vrserver`)

The encoder runs inside `vrserver`. Env vars exported only on `alvr_dashboard` will **not** reach SteamVR if Steam is already running (the already-running Steam client spawns `vrserver` with its own environment). Put them directly in **SteamVR's launch options**, before the wrapper command.

Example (keeps NVIDIA offload on hybrid laptop; adjust `vrmonitor.sh` path to your Steam library):

```text
ALVR_NVENC_DELAY=0 ALVR_SW_FALLBACK=0 __NV_PRIME_RENDER_OFFLOAD=1 __GLX_VENDOR_LIBRARY_NAME=nvidia VK_DRIVER_FILES=/usr/share/vulkan/icd.d/nvidia_icd.json ~/.local/share/Steam/steamapps/common/SteamVR/bin/vrmonitor.sh %command%
```

Or with `prime-run` (env vars before `prime-run` are inherited by the command):

```text
ALVR_NVENC_DELAY=0 ALVR_SW_FALLBACK=0 prime-run ~/.local/share/Steam/steamapps/common/SteamVR/bin/vrmonitor.sh %command%
```

## How to read the logs to tell GPU/VRAM from decode/network

1. Confirm hardware encoder is actually running: `Using NvEnc encoder` and `NvEnc settings: preset=... multipass=... tune=... delay=0` in the ALVR Log tab. `Using software (x264) encoder` should never appear unless you enabled fallback. Also check `Encoding on Vulkan device N: ...` — it must name the **NVIDIA** GPU, not Intel.
2. Watch the new `Encode worker drops (last 5s): ...` lines during a stutter:
   - `mailbox_overwrite` / `age_limit` high → **the worker cannot finish one frame within the frame period**. That's GPU/VRAM stall (or 4 ms fallback sleep / fence timeouts), not bitrate. Lower SteamVR render resolution / emulated headset resolution, lower VRChat textures, or check `nvidia-smi` VRAM.
   - `no_packet` high (and `mailbox_overwrite` low) → encoder not returning packets in time (rate-control/VBV bursts or NVENC backpressure).
   - Worker drop lines absent while headset still stutters → frames are being produced on time; suspect **headset decoder load** (try H.264/CAVLC or slightly lower resolution) or **USB/ADB transport** (check `lsusb -t` for `480M` vs `5000M`, and network/USB latency in ALVR stats).
3. Suggested baseline for RTX 3050 Ti 4 GB + HEVC + wired ALVR:
   - `Pipeline delay`: `0`
   - `NVENC quality_preset`: `P1`–`P3` (`P2`–`P3` if smooth at target res), `tuning_preset`: `LowLatency` (or `UltraLowLatency` to test)
   - `transcoding_view_resolution` = `emulated_headset_view_resolution` (same per-eye resolution), SteamVR per-app render resolution for VRChat at `100%` so nothing renders extra pixels before ALVR downscales
   - Foveated encoding **on** (shrinks encoded resolution and keeps warp active); client-side upscaling/post-processing off (unreliable)
   - Color correction **can** be enabled now for server-side sharpening without losing warp — test with e.g. `sharpening` ~0.3–0.6 (costs one small compute pass)
   - Keep constant bitrate at a value your USB link handles cleanly (e.g. 100–200 Mbps HEVC) while testing; with `0009` + throttle applied, adaptive bitrate is also safer to test.
