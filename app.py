import json, os, sys, traceback
from pathlib import Path
from PySide6.QtCore import Qt, QThread, Signal, QSize
from PySide6.QtGui import QIcon
from PySide6.QtWidgets import *

from ff import common, detect, music, plan, render, audio, styles
from ff.advanced import Advanced

AUDIO_EXT = {".mp3", ".wav", ".flac", ".m4a", ".ogg", ".aac"}

STYLE = """
QWidget { background:#15161b; color:#e8e8ee; font-size:13px; }
QPushButton { background:#272935; border:1px solid #373a4a; border-radius:6px; padding:7px 14px; }
QPushButton:hover { border-color:#ff7a1a; }
QPushButton:disabled { color:#666; }
QPushButton#go { background:#ff7a1a; color:#14100c; font-weight:bold; font-size:16px; padding:12px; }
QPushButton#go:disabled { background:#6b4222; }
QTreeWidget, QPlainTextEdit, QComboBox, QSpinBox { background:#1d1f27; border:1px solid #333643; border-radius:5px; }
QTreeWidget::item { padding:3px; } QTreeWidget::item:selected { background:#3a2a1c; }
QHeaderView::section { background:#232530; border:0; padding:5px; }
QProgressBar { border:1px solid #333643; border-radius:5px; text-align:center; }
QProgressBar::chunk { background:#ff7a1a; }
"""

class Worker(QThread):
    progress = Signal(float)
    log = Signal(str)
    done = Signal(object)
    failed = Signal(str)

    def __init__(self, fn):
        super().__init__()
        self.fn, self.stop = fn, False

    def run(self):
        try:
            self.done.emit(self.fn(self))
        except InterruptedError:
            self.failed.emit("Cancelled")
        except Exception as e:
            (common.DATA / "error.log").write_text(traceback.format_exc())
            self.failed.emit(str(e) or type(e).__name__)

class ClipTree(QTreeWidget):
    """Reorders its own rows; files dropped on it are passed up to the window."""
    def dragEnterEvent(self, e):
        e.ignore() if e.mimeData().hasUrls() else super().dragEnterEvent(e)

    def dragMoveEvent(self, e):
        e.ignore() if e.mimeData().hasUrls() else super().dragMoveEvent(e)

    def dropEvent(self, e):
        e.ignore() if e.mimeData().hasUrls() else super().dropEvent(e)

class Main(QMainWindow):
    def __init__(self):
        super().__init__()
        self.cfg = common.load_cfg()
        self.song, self.worker = None, None
        self.output_dir = Path(self.cfg.get("output_dir")) if self.cfg.get("output_dir") else None
        self.extend_state = None
        self.extend_target = None
        self.scanned = {}      # clip path -> list of moments
        self.setWindowTitle("FragForge")
        self.setAcceptDrops(True)
        self.resize(1100, 720)
        root = QWidget()
        self.setCentralWidget(root)
        lay = QHBoxLayout(root)

        left = QVBoxLayout()
        lay.addLayout(left, 3)
        top = QHBoxLayout()
        for text, fn in (("Choose song", self.pick_song), ("Add clips", self.pick_clips),
                         ("Output folder", self.pick_output_folder), ("Extend edit", self.pick_extend),
                         ("Remove", self.remove)):
            b = QPushButton(text)
            b.clicked.connect(fn)
            top.addWidget(b)
        left.addLayout(top)
        self.song_label = QLabel("No song yet. You can drag files straight into this window.")
        left.addWidget(self.song_label)
        self.tree = ClipTree()
        self.tree.setHeaderLabels(["Clips and kills (drag to reorder)", "Info", "★"])
        self.tree.setColumnWidth(0, 380)
        self.tree.setColumnWidth(1, 220)
        self.tree.setDragDropMode(QAbstractItemView.InternalMove)
        self.tree.setIconSize(QSize(36, 44))
        self.tree.itemClicked.connect(self.toggle_star)
        left.addWidget(self.tree, 1)
        self.log = QPlainTextEdit(readOnly=True)
        self.log.setFixedHeight(110)
        left.addWidget(self.log)
        self.bar = QProgressBar()
        self.bar.setRange(0, 1000)
        left.addWidget(self.bar)

        side = QVBoxLayout()
        lay.addLayout(side, 1)
        form = QFormLayout()
        self.ratio = QComboBox()
        self.ratio.addItems(render.SIZES)
        self.ratio.setCurrentText(self.cfg["ratio"])
        self.order = QComboBox()
        self.order.addItems(["Auto", "Chronological", "Manual"])
        self.order.setCurrentText(self.cfg["order"])
        self.intensity = QSlider(Qt.Horizontal)
        self.intensity.setRange(0, 100)
        self.intensity.setValue(self.cfg["intensity"])
        self.fx = styles.normalize(self.cfg.get("fx"))
        self.style = QComboBox()
        self.style.addItems(list(styles.PRESETS) + ["Custom"])
        self.style.setToolTip("Ready-made looks. Use Advanced to tweak effects, transitions and timing.")
        self.advanced = QPushButton("Advanced...")
        self.advanced.clicked.connect(self.open_advanced)
        self.refresh_style()
        self.style.activated.connect(self.pick_style)
        self.intensity.valueChanged.connect(lambda _: self.refresh_style())
        self.game = QCheckBox("Keep game sound")
        self.game.setChecked(self.cfg["game_audio"])
        self.voice = QCheckBox("Remove voices")
        self.voice.setChecked(self.cfg["remove_voice"])
        if not audio.voice_tool():
            self.voice.setEnabled(False)
            self.voice.setToolTip("bin/deep-filter is missing - run build.bat again")
        self.game.toggled.connect(lambda on: self.voice.setEnabled(on and bool(audio.voice_tool())))
        self.track = QSpinBox()
        self.track.setRange(1, 8)
        self.track.setValue(self.cfg["audio_track"])
        self.track.setToolTip("If your recordings have game and mic on separate tracks, pick the game one")
        self.extension_metadata = QCheckBox("Save extension metadata")
        self.extension_metadata.setChecked(self.cfg.get("extension_metadata", True))
        self.extension_metadata.setToolTip("Stores a small sidecar file so this edit can be extended later.")
        form.addRow("Ratio", self.ratio)
        form.addRow("Order", self.order)
        form.addRow("Style", self.style)
        form.addRow("Effects", self.intensity)
        form.addRow(self.advanced)
        form.addRow(self.game)
        form.addRow(self.voice)
        form.addRow("Audio track", self.track)
        form.addRow(self.extension_metadata)
        side.addLayout(form)
        side.addStretch(1)
        self.scan_btn = QPushButton("Find kills")
        self.scan_btn.clicked.connect(lambda: self.start_scan(False))
        self.go = QPushButton("MAKE EDIT")
        self.go.setObjectName("go")
        self.go.clicked.connect(self.make)
        self.cancel = QPushButton("Cancel")
        self.cancel.setEnabled(False)
        self.cancel.clicked.connect(lambda: self.worker and setattr(self.worker, "stop", True))
        for b in (self.scan_btn, self.go, self.cancel):
            side.addWidget(b)
        if not common.tool("ffmpeg"):
            self.say("FFmpeg is missing from the bin folder. Run build.bat again.")

    # ---- files
    def say(self, s):
        self.log.appendPlainText(s)

    def dragEnterEvent(self, e):
        if e.mimeData().hasUrls():
            e.acceptProposedAction()

    def dropEvent(self, e):
        self.add_files([u.toLocalFile() for u in e.mimeData().urls()])

    def add_files(self, files):
        for f in files:
            path = Path(f)
            if not path.is_file():
                continue
            ext = path.suffix.lower()
            if ext in AUDIO_EXT:
                self.set_song(f)
                continue
            if f in self.clips():
                continue
            # Detect video by its actual streams, not its filename extension.
            # This lets FFmpeg-supported containers/codecs work without keeping
            # an ever-growing list of extensions in the UI.
            try:
                common.probe(f)
            except Exception as e:
                self.say(f"Skipped {path.name}: not a readable video ({e})")
                continue
            it = QTreeWidgetItem([path.name, "not scanned"])
            it.setData(0, Qt.UserRole, f)
            it.setFlags((it.flags() | Qt.ItemIsUserCheckable) & ~Qt.ItemIsDropEnabled)
            it.setCheckState(0, Qt.Checked)
            self.tree.addTopLevelItem(it)

    def set_song(self, f):
        self.song = f
        self.song_label.setText("Song: " + Path(f).name)

    def pick_song(self):
        # an MP4 chosen here is the song; added any other way it is a clip
        f, _ = QFileDialog.getOpenFileName(self, "Song", "",
                                           "Audio or MP4 (*.mp3 *.wav *.flac *.m4a *.ogg *.aac *.mp4)")
        if f:
            self.set_song(f)

    def pick_clips(self):
        f, _ = QFileDialog.getOpenFileNames(self, "Clips", "", "Video files (all formats) (*)")
        self.add_files(f)

    def pick_output_folder(self):
        start = str(self.output_dir or (Path(self.song).parent if self.song else Path.home()))
        folder = QFileDialog.getExistingDirectory(self, "Choose output folder", start)
        if folder:
            self.output_dir = Path(folder)
            self.cfg["output_dir"] = folder
            common.save_cfg(self.cfg)
            self.say(f"Output folder: {folder}")

    def pick_extend(self):
        path, _ = QFileDialog.getOpenFileName(self, "Choose a FragForge edit to extend", "",
                                               "MP4 video (*.mp4)")
        if not path:
            return
        sidecar = Path(path + ".fragforge.json")
        try:
            state = json.loads(sidecar.read_text(encoding="utf-8"))
            if not state.get("song") or not Path(state["song"]).is_file():
                raise ValueError("The original music file is missing.")
            if not Path(path).is_file() or not state.get("last_end"):
                raise ValueError("The edit or its saved extension point is missing.")
        except Exception as e:
            return self.say(f"Can't extend this file: {e}. It needs FragForge extension data from a previous render.")
        self.extend_target = Path(path)
        self.extend_state = state
        self.song = state["song"]
        self.song_label.setText("Song: " + Path(self.song).name + "  ·  extending " + Path(path).name)
        saved = state.get("cfg", {})
        self.ratio.setCurrentText(saved.get("ratio", self.ratio.currentText()))
        self.order.setCurrentText(saved.get("order", self.order.currentText()))
        self.intensity.setValue(int(saved.get("intensity", self.intensity.value())))
        self.game.setChecked(bool(saved.get("game_audio", self.game.isChecked())))
        self.voice.setChecked(bool(saved.get("remove_voice", self.voice.isChecked())))
        self.track.setValue(int(saved.get("audio_track", self.track.value())))
        self.say("Edit loaded. Add more clips, scan them, then click MAKE EDIT. Only the new section will be rendered.")

    def items(self):
        return [self.tree.topLevelItem(i) for i in range(self.tree.topLevelItemCount())]

    def clips(self):
        return [i.data(0, Qt.UserRole) for i in self.items()]

    def remove(self):
        for it in self.tree.selectedItems():
            if it.parent() is None:
                self.scanned.pop(it.data(0, Qt.UserRole), None)
                self.tree.takeTopLevelItem(self.tree.indexOfTopLevelItem(it))

    def toggle_star(self, it, col):
        m = it.data(0, Qt.UserRole + 1)
        if col == 2 and m is not None:
            star = it.text(2) != "★"
            it.setText(2, "★" if star else "☆")

    def refresh_style(self):
        """Show which preset the current settings equal ('Custom' if none)."""
        name = styles.matching_preset(self.intensity.value(), self.fx)
        self.style.blockSignals(True)
        self.style.setCurrentText(name)
        self.style.blockSignals(False)

    def pick_style(self, _):
        name = self.style.currentText()
        if name in styles.PRESETS:
            self.fx = styles.normalize(styles.PRESETS[name]["fx"])
            self.intensity.setValue(styles.PRESETS[name]["intensity"])
        self.refresh_style()

    def open_advanced(self):
        clips = self.clips()
        dlg = Advanced(self, self.fx, self.intensity.value(), clips[0] if clips else None)
        if dlg.exec():
            self.fx = dlg.values()
            self.intensity.setValue(dlg.intensity)
            self.refresh_style()

    def settings(self):
        self.cfg.update(ratio=self.ratio.currentText(), order=self.order.currentText(),
                        style=self.style.currentText(), fx=self.fx,
                        intensity=self.intensity.value(), game_audio=self.game.isChecked(),
                        remove_voice=self.voice.isChecked() and self.voice.isEnabled(),
                        audio_track=self.track.value(),
                        extension_metadata=self.extension_metadata.isChecked())
        common.save_cfg(self.cfg)
        return dict(self.cfg)

    # ---- work
    def busy(self, on):
        for w in (self.go, self.scan_btn, self.tree):
            w.setEnabled(not on)
        self.cancel.setEnabled(on)
        self.advanced.setEnabled(not on)

    def launch(self, fn, done):
        self.busy(True)
        self.bar.setValue(0)
        w = self.worker = Worker(fn)
        w.progress.connect(lambda f: self.bar.setValue(int(f * 1000)))
        w.log.connect(self.say)
        w.failed.connect(lambda s: (self.busy(False), self.say("Stopped: " + s)))
        w.done.connect(lambda r: (self.busy(False), done(r)))
        w.start()

    def start_scan(self, then_render):
        cfg = self.settings()
        todo = [p for p in self.clips() if p not in self.scanned or self.scanned[p] != cfg["audio_track"]]
        if not todo:
            return self.render_now() if then_render else self.say("Everything is already scanned.")

        def job(w):
            out = {}
            for i, p in enumerate(todo):
                w.log.emit(f"Scanning {Path(p).name}...")
                try:
                    info = common.probe(p)
                    kills = detect.scan(p, cfg, lambda f: w.progress.emit((i + f) / len(todo)), lambda: w.stop)
                    out[p] = (info, detect.moments(p, kills))
                    w.log.emit(f"  {len(kills)} kills")
                except InterruptedError:
                    raise
                except Exception as e:
                    w.log.emit(f"  skipped: {e}")
            return out

        def done(res):
            for it in self.items():
                p = it.data(0, Qt.UserRole)
                if p not in res:
                    continue
                info, moms = res[p]
                it.takeChildren()
                self.scanned[p] = cfg["audio_track"]
                n = sum(len(m["kills"]) for m in moms)
                it.setText(1, f"{info['fps']:.0f} FPS · {info['duration'] / 60:.1f} min · {n} kills")
                for m in moms:
                    t = m["kills"][0]["t"]
                    c = QTreeWidgetItem([f"{int(t // 60)}:{t % 60:04.1f}",
                                         f"{len(m['kills'])}K" if len(m["kills"]) > 1 else "1 kill", "☆"])
                    c.setData(0, Qt.UserRole + 1, m)
                    c.setIcon(0, QIcon(m["kills"][0]["png"]))
                    c.setFlags((c.flags() | Qt.ItemIsUserCheckable) & ~(Qt.ItemIsDropEnabled | Qt.ItemIsDragEnabled))
                    c.setCheckState(0, Qt.Checked)
                    it.addChild(c)
                it.setExpanded(True)
            if then_render:
                self.render_now()
            else:
                self.say("Scan done. Untick anything you don't want, star your favourites.")

        self.launch(job, done)

    def make(self):
        if not self.song:
            return self.say("Choose a song first.")
        if not self.clips():
            return self.say("Add some clips first.")
        self.start_scan(True)

    def selected_moments(self):
        out = []
        for top in self.items():
            if top.checkState(0) != Qt.Checked:
                continue
            for i in range(top.childCount()):
                c = top.child(i)
                m = dict(c.data(0, Qt.UserRole + 1))
                m["on"] = c.checkState(0) == Qt.Checked
                m["star"] = c.text(2) == "★"
                out.append(m)
        return [m for m in out if m["on"]]

    def render_now(self):
        cfg = self.settings()
        moms = self.selected_moments()
        if not moms:
            return self.say("No kills found. Your team icon must be visible at the bottom middle of the recording.")
        extending = bool(self.extend_state and self.extend_target)
        if extending:
            out = str(self.extend_target)
            state = dict(self.extend_state)
        else:
            folder = self.output_dir or (Path(self.song).parent if self.song else Path.home())
            folder.mkdir(parents=True, exist_ok=True)
            out, _ = QFileDialog.getSaveFileName(self, "Save edit", str(folder / "edit.mp4"), "MP4 (*.mp4)")
            if not out:
                return
            state = None
        inputs = {os.path.normcase(os.path.abspath(p)) for p in [self.song, *self.clips()]}
        if not extending and os.path.normcase(os.path.abspath(out)) in inputs:
            return self.say("Pick a new file name - that one is one of your inputs.")
        song = self.song

        def job(w):
            w.log.emit("Listening to the song...")
            mus = music.analyze(song)
            w.log.emit(f"{mus['bpm']:.0f} BPM, {len(mus['drops'])} drops found")
            start_time = float(state["last_end"]) if extending else 0.0
            p = plan.build(moms, mus, cfg["order"], start_time=start_time, fx=cfg["fx"])
            if extending:
                chunk = str(Path(out).with_name(Path(out).stem + ".fragforge_append.mp4"))
                w.log.emit("Rendering only the new section...")
                render.render(p, song, chunk, cfg, w.progress.emit, w.log.emit, lambda: w.stop)
                w.log.emit("Appending new section to the existing edit...")
                concat_list = Path(out + ".concat.txt")
                combined = Path(out + ".combined.mp4")
                try:
                    def ffquote(value):
                        return str(Path(value).resolve()).replace("\\", "/").replace("'", "'\\''")
                    concat_list.write_text("ffconcat version 1.0\n" +
                                           f"file '{ffquote(out)}'\nfile '{ffquote(chunk)}'\n",
                                           encoding="utf-8")
                    r = common.run([common.tool("ffmpeg"), "-y", "-v", "error", "-f", "concat",
                                    "-safe", "0", "-i", str(concat_list), "-c", "copy",
                                    "-movflags", "+faststart", str(combined)])
                    if r.returncode:
                        raise RuntimeError(r.stderr.decode(errors="ignore")[-700:])
                    os.replace(combined, out)
                finally:
                    concat_list.unlink(missing_ok=True)
                    Path(chunk).unlink(missing_ok=True)
                    combined.unlink(missing_ok=True)
            else:
                render.render(p, song, out, cfg, w.progress.emit, w.log.emit, lambda: w.stop)
            return {"out": out, "last_end": p["segments"][-1]["end"], "song": song, "cfg": cfg,
                    "unused": p["unused"]}

        def done(result):
            metadata = {"song": result["song"], "last_end": result["last_end"], "cfg": result["cfg"]}
            sidecar = Path(result["out"] + ".fragforge.json")
            if result["cfg"].get("extension_metadata", True):
                sidecar.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
            else:
                sidecar.unlink(missing_ok=True)
            self.extend_state = None
            self.extend_target = None
            self.say(f"Done: {result['out']}")
            if result["unused"]:
                self.say(f"The song ended before these {len(result['unused'])} video(s) were used at all:")
                for p in result["unused"]:
                    self.say("  " + Path(p).name)

        self.launch(job, done)

    def closeEvent(self, e):
        if self.worker and self.worker.isRunning():
            self.worker.stop = True
            self.worker.wait(15000)
        e.accept()

if __name__ == "__main__":
    app = QApplication(sys.argv)
    app.setStyle("Fusion")
    app.setStyleSheet(STYLE)
    icon = Path(getattr(sys, "_MEIPASS", Path(__file__).parent)) / "icon.ico"
    app.setWindowIcon(QIcon(str(icon)))
    win = Main()
    win.show()
    sys.exit(app.exec())
