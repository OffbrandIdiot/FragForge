# FragForge

Windows app (Python + PySide6) that turns CS2 clips and a song into a beat-synced edit.
Notes carried over from the design chat. The code in this repo is the source of truth.

## What the owner asked for
- An exe with an icon, built by double-clicking `build.bat`. Internet is OK for that build only; the app must run fully offline.
- One-click "Make Edit", with clip reordering, Auto / Chronological / Manual order, selectable aspect ratio.
- High-energy style: short kill shots, an effect and slow-mo on each kill, quick transition, no dead footage.
- Handle very long clips. Auto-detect FPS (mostly 60, newer recordings 150).
- Toggles for keeping game sound and for removing voices (keep game SFX).
- Use the GPU as much as possible (RTX 3090).
- Detect kills from the icon at the bottom middle, not the killfeed (replaced the killfeed
  detector and its manual setup screen).
- Effect pulses only on kills and transitions, scaled by how hard the song hits there.

## Layout
- `app.py` UI
- `ff/detect.py` finds your kills: kill cards above the team icon at the bottom middle
- `ff/music.py` beats and drops (numpy only)
- `ff/plan.py` puts kills on beats; one short shot per kill cluster; applies the kill offset and slow-mo speeds
- `ff/styles.py` effect/transition lists, presets (Balanced, High energy, Calm cinematic, Glitch, Clean, Chaos), `normalize`; the look is one dict (`cfg["fx"]`)
- `ff/demo.py` Demo mode logic: built-in clip `assets/demo.mp4` -> scan -> plan -> render, generated 128 BPM test beat, saved-demo folder
- `ff/advanced.py` Advanced dialog: checkbox cards with looping previews drawn by the real shader (`render.Previewer`)
- `ff/render.py` OpenGL (moderngl) shader effects, FFmpeg decode/encode, optional RIFE frames
- `ff/audio.py` music + game audio; voice removal = mix minus DeepFilterNet speech estimate
- `build.bat` downloads uv/Python, FFmpeg, rife-ncnn-vulkan, deep-filter, then runs PyInstaller

## Detector facts (from real footage)
- Each kill deals a card above your icon (gold as T, blue as CT) with a beam, and the icon's
  ring flashes white. The beam leans further right with each card; kill 6+ has no beam.
- Spectating shows the same cards over the watched player's avatar. Matching your own team's
  icon shape is what filters that out.
- Assumes the default HUD size and position of the owner's recordings.
- Bump `VERSION` in `detect.py` when detection logic changes (it keys the scan cache).

## State
- Tested in a Linux cloud sandbox with stand-in clips, a software renderer and x264.
- Never run there: `build.bat`/the exe, NVENC/NVDEC, RIFE, DeepFilterNet.
- "Extend edit", output folder, any-format input and AMD/Intel encoders were added outside
  that chat and have not been reviewed or tested in it.
- Not done: reading headshot / wallbang / noscope icons to rank kills.

## Performance facts (measured on the owner's PC: Ryzen 7 5800XT + RTX 3090, 1080p H.264 at 150 fps)
- NVDEC is *slower* than CPU decode here (scan 22 s vs 12 s per 4x30 s; ~1 s start-up per FFmpeg launch).
  `prefer_hw_decode` (common.py) uses the GPU only for non-H.264 or above 1440p; both paths fall back to each other.
- Render path: shader draws RGB, a second GPU pass converts to NV12 (BT.709) so only 1.5 B/px is read back and
  NVENC takes it natively. The next shot's decoder is opened while the current one renders.
- Probe each file once per render (ffprobe on these 800 MB clips costs ~0.5 s).
- RIFE already runs on the 3090 (device 0; the software D3D12 device is ~2.7x slower). Output is JPEG, decoded ahead on threads.
- Benchmarked 8 clips / 30 s edit: 53 s -> 23 s (45 -> 87 fps). Scan ~24 s -> 11-16 s per 2-minute clip.
- Still CPU: kill detection maths (OpenCV), music analysis, voice removal (deep-filter), PNG input frames for RIFE.

## Style settings
- Kill offset (default +0.20 s) shifts the whole kill moment later than detected: slow-mo, effects and the gunshot slice all use `kill["src"]`. Negative = earlier.
- New shader uniforms need a matching entry in `Effects.at` (every key it returns must exist in FRAG or be skipped).
- Never call `Main.settings()` from test scripts without pointing LOCALAPPDATA elsewhere: it overwrites the owner's settings.json.

## Demo mode
- Separate "Demo" tab (`DemoTab` in app.py). Style, effects, delay, ratio and game sound are shared with the Edit tab (Edit's widgets are the source of truth; the tab re-reads them on every tab switch).
- `assets/demo.mp4`: 22 s excerpt (1080p150, x264 crf 26, 25 MB, game-audio track only) of a Dust II clip with 3 kills at 6.7 s, 8.0 s, 14.7 s. build.bat copies `assets` next to the exe. To swap it, keep it short and re-check that detect finds its kills.
- A single pass is only ~3 s of edit, so "Repeat clip" defaults to 4. Saved to <output folder>\Demos, else Videos\FragForge Demos, else %LOCALAPPDATA%\FragForge\Demos (Videos can be a broken redirect, so folders are really tried).
