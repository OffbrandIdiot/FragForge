# FragForge

Windows app (Python + PySide6) that turns CS2 clips and a song into a beat-synced edit.
Notes carried over from the design chat. The code in this repo is the source of truth.

## What the owner asked for
- An exe with an icon, built by double-clicking `build.bat`. Internet is OK for that build only; the app must run fully offline.
- One-click "Make Edit", with clip reordering, Auto / Chronological / Manual order, selectable aspect ratio.
- High-energy style: short kill shots, an effect and slow-mo on each kill, quick transition, no dead footage.
- Handle very long clips. Auto-detect FPS (mostly 60, newer recordings 150).
- Toggles for keeping game sound and for removing voices (keep game SFX).
- Use the GPU as much as possible (RTX 3090). Manual killfeed box + colour pipette as a fallback.

## Layout
- `app.py` UI, killfeed calibration
- `ff/detect.py` finds your kills: hollow red box in the killfeed
- `ff/music.py` beats and drops (numpy only)
- `ff/plan.py` puts kills on beats; one short shot per kill cluster
- `ff/render.py` OpenGL (moderngl) shader effects, FFmpeg decode/encode, optional RIFE frames
- `ff/audio.py` music + game audio; voice removal = mix minus DeepFilterNet speech estimate
- `build.bat` downloads uv/Python, FFmpeg, rife-ncnn-vulkan, deep-filter, then runs PyInstaller

## Detector facts (from real footage)
- Your kills have a red outline; a filled red entry is your death and must be ignored.
- One entry can flicker out for seconds and change width by a few pixels, so matching
  compares the text in thirds and remembers entries for 12 s. Entries only move up.
- Bump `VERSION` in `detect.py` when detection logic changes (it keys the scan cache).

## State
- Tested in a Linux cloud sandbox with stand-in clips, a software renderer and x264.
- Never run there: `build.bat`/the exe, NVENC/NVDEC, RIFE, DeepFilterNet.
- "Extend edit", output folder, any-format input and AMD/Intel encoders were added outside
  that chat and have not been reviewed or tested in it.
- Not done: reading headshot / wallbang / noscope icons to rank kills.
