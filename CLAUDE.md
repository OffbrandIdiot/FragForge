# FragForge

Windows app (Python + PySide6) that turns CS2 clips and a song into a beat-synced edit.
Notes carried over from the design chat. The code in this repo is the source of truth.

## What the owner asked for
- An exe with an icon, built by double-clicking `build.bat`. Internet is OK for that build only; the app must run fully offline.
- One-click "Make Edit", with clip reordering, Auto / Chronological / Manual order, selectable aspect ratio.
- High-energy style: short kill shots, an effect and slow-mo on each kill, quick transition, no dead footage.
- Handle very long clips. Auto-detect FPS (mostly 60, newer recordings 150).
- Toggles for keeping game sound and for removing voices (keep game SFX).
- Game sound of all clips is brought to the same volume, loud enough to hear over the song (`audio.level_gain`, tuned with
  `GAME_LEVEL`; it follows the song's loudness, and `limit` tames peaks instead of turning the whole mix down).
- Use the GPU as much as possible (RTX 3090).
- Detect kills from the icon at the bottom middle, not the killfeed (replaced the killfeed
  detector and its manual setup screen).
- Effect pulses only on kills and transitions, scaled by how hard the song hits there.
- Edits always start at the start of the song, even with little footage (no skipping ahead to a drop); they end when the footage does.

## Layout
- `app.py` UI
- `ff/detect.py` finds your kills: kill cards above the team icon at the bottom middle
- `ff/music.py` beats and drops (numpy only)
- `ff/plan.py` puts kills on beats; one short shot per kill cluster; applies the kill offset and slow-mo speeds
- `ff/styles.py` effect/transition lists, presets (Balanced, High energy, Calm cinematic, Glitch, Clean, Chaos), `normalize`; the look is one dict (`cfg["fx"]`)
- `ff/demo.py` Demo tab logic: your own one tap + spray clips -> scan -> plan -> render, generated 128 BPM test beat
- `ff/killtype.py` one tap or spray, from the gunshots heard before the kill; calibrated by the Demo clips
- `ff/gpus.py` graphics card list (from rife's Vulkan output) and the card choice
- `ff/advanced.py` Advanced dialog: checkbox cards with looping previews drawn by the real shader (`render.Previewer`)
- `ff/render.py` OpenGL (moderngl) shader effects, FFmpeg decode/encode, optional RIFE frames
- `ff/audio.py` music + game audio; voice removal = mix minus DeepFilterNet speech estimate
- `build.bat` downloads uv/Python, FFmpeg, rife-ncnn-vulkan, deep-filter, runs PyInstaller into `_build\dist`, then swaps it into `dist\FragForge` (keeps `data`, `Edits`, `Demos` there)
- `assets/ui` tick and arrow pictures used by the stylesheet (orange/black/white theme, `STYLE` in app.py)

## Detector facts (from real footage)
- Each kill deals a card above your icon (gold as T, blue as CT) with a beam, and the icon's
  ring flashes white. The beam leans further right with each card; kill 6+ has no beam.
- Spectating shows the same cards over the watched player's avatar. Matching your own team's
  icon shape is what filters that out.
- Assumes the default HUD size and position of the owner's recordings.
- Bump `VERSION` in `detect.py` when detection logic changes (it keys the scan cache).

## State
- Runs on the owner's Windows PC: scan, render, NVENC, extend, Demo and reverse mode were tested there from source.
- Lyrics were tried and removed at the owner's request - don't bring them back.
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
- Transitions: `styles.TRANSITIONS` (its order is the order they cycle in) + a branch in `Effects.at`. `styles.SETTLE` lets the punchy ones ring out longer after the cut.
- Pixel sizes in `Effects.at` (shake, split, blur, pixelate) are for 1080p and scaled by `self.px`, so half-size previews match the full render.
- A look saved under an unchanged preset name follows that preset when the preset is changed (`Main.load_fx`).
- New shader uniforms need a matching entry in `Effects.at` (every key it returns must exist in FRAG or be skipped).
- Never call `Main.settings()` from test scripts without setting FRAGFORGE_HOME to a scratch folder: it overwrites the owner's settings.json.

## Demo mode
- "Demo" tab (`DemoTab`): load a one tap and a spray clip, tune each kind's effects and timing (`fx["types"]`), Preview (half size) or full size. The same settings are used for real edits.
- Mode, ratio, look and game sound are shared with the Edit tab (Edit's widgets are the source of truth; the tab re-reads them whenever it is shown).
- `assets/demo.mp4` (22 s, kills at 6.7, 8.0, 14.7 s) is only the picture behind the Advanced previews and a handy test clip.

## Reverse edit
- `fx["mode"] == "reverse"`: each shot plays normally, then rewinds after its last kill (`plan._rewind`, `render.RewindSource`, reversed game audio in `audio.mix`; the music always plays forward). Timing is `fx["rev"]`. No blur transition here: the owner said it hides the rewind.
- Each mode keeps its own look (`fx_stash`).

## Output and extension data
- Extension data (song, last_end, cfg) is a `fragforge` tag inside the MP4 (`common.meta_args` / `read_meta`, mov `use_metadata_tags`); old `.fragforge.json` sidecars are still read, and deleted after a successful render of that file.
- The output folder and name are asked once, before the first run (`ensure_output`), or with "Change...". New edits render into `Edits` and are then moved there without a dialog; an existing file is never replaced ("edit (2)"). If the folder is gone at the end, the edit stays in `Edits` and an "Export..." button appears. "Extend edit" writes straight back into the chosen MP4.
- The tag holds only the song path and the settings extending needs - no other folders, since edits get shared.
- A cancelled or failed render deletes its unfinished file.

## Where files go
- Everything lives in the exe's folder (`common.HOME`; the repo when run from source, ignored by git): `data\` (settings, scan cache, error.log, test beat), `data\temp\` (render/voice/extend scratch, old entries cleared on start), `Edits\`, `Demos\`. Only exported edits go elsewhere.
- Falls back to %LOCALAPPDATA%\FragForge if the exe folder isn't writable; settings.json from there is copied over once. `FRAGFORGE_HOME` overrides the folder for tests.
- Running PyInstaller straight into `dist` wipes `data`, `Edits` and `Demos` in it; use build.bat or carry them over.

## Testing
- UI tests: drive `Main` with `QTimer` + `app.exec()`. `QTest.qWait` loops deadlock with the scan threads.
