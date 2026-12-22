"""Advanced style settings: tick effects and transitions, each with a live preview from the real shader."""
import subprocess, time
from pathlib import Path
import cv2
import numpy as np
from PySide6.QtCore import Qt, QTimer
from PySide6.QtGui import QImage, QPixmap
from PySide6.QtWidgets import (QCheckBox, QComboBox, QDialog, QDialogButtonBox, QDoubleSpinBox, QFrame,
                               QGridLayout, QGroupBox, QHBoxLayout, QLabel, QPushButton, QScrollArea,
                               QSlider, QVBoxLayout, QWidget)
from . import demo, render, styles
from .common import popen, tool

PREVIEW = (192, 108)
COLUMNS = 4

def _grab(clip, at):
    p = popen([tool("ffmpeg"), "-v", "error", "-ss", at, "-i", str(clip), "-frames:v", "1",
               "-vf", "scale=640:360", "-f", "image2pipe", "-vcodec", "png", "-"],
              stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
    data, _ = p.communicate(timeout=30)
    return cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR) if data else None

def sample_images(clips=()):
    """Two frames (before and after a cut) from the first of these clips that can be read, else a made-up scene."""
    for clip in clips:
        for times in (("3", "14.8"),) if Path(clip) == demo.CLIP else (("20", "35"), ("1", "4")):
            try:
                a, b = (_grab(clip, at) for at in times)
            except Exception:
                break
            if a is not None and b is not None:
                return a, b
    h, w = 360, 640
    y, x = np.mgrid[0:h, 0:w]
    img = np.zeros((h, w, 3), np.uint8)
    sky = (y / h)[..., None]
    img[:] = (np.array([200, 140, 60]) * (1 - sky) + np.array([90, 50, 30]) * sky).astype(np.uint8)
    img[h * 2 // 3:] = (60, 90, 70)
    cv2.rectangle(img, (400, 150), (460, 300), (50, 60, 190), -1)
    cv2.circle(img, (430, 125), 26, (150, 180, 220), -1)
    cv2.line(img, (w // 2 - 14, h // 2), (w // 2 + 14, h // 2), (255, 255, 255), 2)
    cv2.line(img, (w // 2, h // 2 - 14), (w // 2, h // 2 + 14), (255, 255, 255), 2)
    return img, img[:, :, ::-1].copy()

class Card(QFrame):
    """One effect: animated preview above its checkbox."""
    def __init__(self, ident, label, tip, checked):
        super().__init__()
        self.ident, self.frames, self.fps = ident, [], 10
        self.setObjectName("card")
        lay = QVBoxLayout(self)
        lay.setContentsMargins(6, 6, 6, 6)
        self.view = QLabel("...")
        self.view.setFixedSize(*PREVIEW)
        self.view.setAlignment(Qt.AlignCenter)
        self.view.setStyleSheet("background:#0b0b0e; border:1px solid #2a2c34; border-radius:6px;")
        self.box = QCheckBox(label.replace("&", "&&"))
        self.box.setChecked(checked)
        self.box.setToolTip(tip)
        self.view.setToolTip(tip)
        lay.addWidget(self.view)
        lay.addWidget(self.box)

    def show_frame(self, now):
        if not self.frames:
            return
        n = len(self.frames)
        i = int(now * self.fps) % (n + max(3, n // 3))    # a short rest before it loops
        a = self.frames[min(i, n - 1)]
        img = QImage(a.data, a.shape[1], a.shape[0], a.shape[1] * 3, QImage.Format_RGB888)
        self.view.setPixmap(QPixmap.fromImage(img))

class Advanced(QDialog):
    def __init__(self, parent, fx, intensity, clips=()):
        super().__init__(parent)
        self.setWindowTitle("Advanced style settings")
        self.resize(1000, 780)
        self.fx = styles.normalize(fx)
        self.intensity = intensity
        self.cards = {}                # (kind, id) -> Card
        self.queue = []
        self.pv = None
        self.samples = sample_images(clips)

        outer = QVBoxLayout(self)
        top = QHBoxLayout()
        top.addWidget(QLabel("Start from preset:"))
        self.preset = QComboBox()
        self.preset.addItems(list(styles.PRESETS))
        name = styles.matching_preset(intensity, self.fx)
        self.preset.setCurrentText(name if name in styles.PRESETS else styles.DEFAULT_STYLE)
        load = QPushButton("Load preset")
        load.clicked.connect(self.load_preset)
        top.addWidget(self.preset)
        top.addWidget(load)
        top.addStretch(1)
        top.addWidget(QLabel("Previews show each effect on its own at full strength, slowed down."))
        outer.addLayout(top)

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        body = QWidget()
        col = QVBoxLayout(body)
        scroll.setWidget(body)
        outer.addWidget(scroll, 1)

        col.addWidget(self.section("Every kill", "kill", styles.KILL_FX, self.fx["kill"]))
        acc = self.section("Accent looks (each kill gets one, or all of them)", "accent", styles.ACCENT_FX,
                           self.fx["accents"])
        row = QHBoxLayout()
        row.addWidget(QLabel("Several accents checked:"))
        self.mode = QComboBox()
        self.mode.addItem("Take turns, one per kill", "rotate")
        self.mode.addItem("Stack all on every kill", "stack")
        self.mode.setCurrentIndex(0 if self.fx["accent_mode"] == "rotate" else 1)
        row.addWidget(self.mode)
        row.addStretch(1)
        acc.layout().addLayout(row)
        col.addWidget(acc)
        col.addWidget(self.section("Transitions (cycled in order; none checked = hard cuts)", "transition",
                                   styles.TRANSITIONS, self.fx["transitions"]))

        look = QGroupBox("Look")
        grid = QGridLayout(look)
        for c, (kind, ident, label, tip, on) in enumerate((
                ("look", "pushin", "Slow push-in", "Camera drifts closer after each kill", self.fx["pushin"]),
                ("look", "grade", "Colour grade", "Contrast, saturation and a soft vignette", self.fx["grade"]))):
            card = Card(ident, label, tip, on)
            self.cards[(kind, ident)] = card
            self.queue.append((kind, ident))
            grid.addWidget(card, 0, c)
        grid.setColumnStretch(2, 1)
        col.addWidget(look)

        timing = QGroupBox("Slow-mo and timing")
        form = QGridLayout(timing)
        self.slowmo = QCheckBox("Slow-mo around kills")
        self.slowmo.setChecked(self.fx["slowmo"])
        self.amount = QSlider(Qt.Horizontal)
        self.amount.setRange(0, 200)
        self.amount.setValue(self.fx["slow_amount"])
        self.amount_lbl = QLabel()
        self.amount.valueChanged.connect(lambda v: self.amount_lbl.setText(f"{v}%"))
        self.amount.valueChanged.emit(self.amount.value())
        self.amount.setToolTip("100% is the classic look; higher is slower")
        self.tail = QCheckBox("Keep slow-mo from the last kill to the cut")
        self.tail.setChecked(self.fx["tail_slow"])
        self.lead = QCheckBox("Speed up the run-in before each kill")
        self.lead.setChecked(self.fx["fast_lead"])
        self.drop = QCheckBox("Hit harder on drops")
        self.drop.setChecked(self.fx["drop_boost"])
        self.offset = QDoubleSpinBox()
        self.offset.setRange(-0.5, 1.0)
        self.offset.setSingleStep(0.05)
        self.offset.setDecimals(2)
        self.offset.setSuffix(" s")
        self.offset.setValue(self.fx["kill_offset"])
        self.offset.setToolTip("Moves the whole kill moment later than the detected time: the slow-mo, the "
                               "effects and the gunshot sound. 0.25 means the edit treats the kill as having "
                               "happened 0.25 s after it was detected. Negative values move it earlier.")
        self.tlen = QDoubleSpinBox()
        self.tlen.setRange(0.04, 0.40)
        self.tlen.setSingleStep(0.01)
        self.tlen.setDecimals(2)
        self.tlen.setSuffix(" s")
        self.tlen.setValue(self.fx["trans_len"])
        self.tlen.setToolTip("How long each side of a cut is animated")
        form.addWidget(self.slowmo, 0, 0)
        form.addWidget(QLabel("Slow-mo strength"), 0, 1)
        form.addWidget(self.amount, 0, 2)
        form.addWidget(self.amount_lbl, 0, 3)
        form.addWidget(self.tail, 1, 0, 1, 2)
        form.addWidget(self.lead, 2, 0, 1, 2)
        form.addWidget(self.drop, 3, 0, 1, 2)
        form.addWidget(QLabel("Delay kill moment by"), 1, 2, Qt.AlignRight)
        form.addWidget(self.offset, 1, 3)
        form.addWidget(QLabel("Transition length"), 2, 2, Qt.AlignRight)
        form.addWidget(self.tlen, 2, 3)
        form.setColumnStretch(2, 1)
        col.addWidget(timing)
        if self.fx["mode"] == "reverse":       # its timing comes from the rewind sliders in the Demo tab
            for w in (self.slowmo, self.amount, self.tail, self.lead, self.cards[("look", "pushin")]):
                w.setEnabled(False)
                w.setToolTip("Not used by the reverse edit")
        col.addStretch(1)

        buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        outer.addWidget(buttons)

        self.clock = time.time()
        self.timer = QTimer(self)
        self.timer.timeout.connect(self.tick)
        self.timer.start(50)
        QTimer.singleShot(50, self.start_previews)

    def section(self, title, kind, items, active):
        box = QGroupBox(title)
        v = QVBoxLayout(box)
        grid = QGridLayout()
        v.addLayout(grid)
        for n, (ident, label, tip) in enumerate(items):
            card = Card(ident, label, tip, ident in active)
            self.cards[(kind, ident)] = card
            if not (kind == "accent" and ident == "plain"):
                self.queue.append((kind, ident))
            else:
                card.view.setText("(no extra look)")
            grid.addWidget(card, n // COLUMNS, n % COLUMNS)
        return box

    # ---- previews are drawn one at a time so the window opens at once
    def start_previews(self):
        try:
            self.pv = render.Previewer(*self.samples, PREVIEW)
        except Exception as e:
            for c in self.cards.values():
                c.view.setText("preview unavailable")
            self.setWindowTitle(f"Advanced style settings (previews unavailable: {type(e).__name__})")
            return
        self.next_preview()

    def next_preview(self):
        if not self.queue or not self.pv:
            return
        kind, ident = self.queue.pop(0)
        try:
            self.cards[(kind, ident)].frames, self.cards[(kind, ident)].fps = self.pv.frames(kind, ident)
        except Exception:
            self.cards[(kind, ident)].view.setText("preview unavailable")
        QTimer.singleShot(0, self.next_preview)

    def tick(self):
        now = time.time() - self.clock
        for c in self.cards.values():
            c.show_frame(now)

    # ---- values
    def checked(self, kind):
        return [i for (k, i), c in self.cards.items() if k == kind and c.box.isChecked()]

    def values(self):
        return styles.normalize({
            "kill": self.checked("kill"), "accents": self.checked("accent"),
            "accent_mode": self.mode.currentData(), "transitions": self.checked("transition"),
            "pushin": self.cards[("look", "pushin")].box.isChecked(),
            "grade": self.cards[("look", "grade")].box.isChecked(),
            "drop_boost": self.drop.isChecked(), "slowmo": self.slowmo.isChecked(),
            "slow_amount": self.amount.value(), "tail_slow": self.tail.isChecked(),
            "fast_lead": self.lead.isChecked(), "kill_offset": self.offset.value(),
            "trans_len": self.tlen.value()})

    def load_preset(self):
        p = styles.PRESETS[self.preset.currentText()]
        fx = styles.normalize(p["fx"])
        self.intensity = p["intensity"]
        for (kind, ident), c in self.cards.items():
            if kind == "kill":
                c.box.setChecked(ident in fx["kill"])
            elif kind == "accent":
                c.box.setChecked(ident in fx["accents"])
            elif kind == "transition":
                c.box.setChecked(ident in fx["transitions"])
        self.cards[("look", "pushin")].box.setChecked(fx["pushin"])
        self.cards[("look", "grade")].box.setChecked(fx["grade"])
        self.mode.setCurrentIndex(0 if fx["accent_mode"] == "rotate" else 1)
        self.drop.setChecked(fx["drop_boost"])
        self.slowmo.setChecked(fx["slowmo"])
        self.amount.setValue(fx["slow_amount"])
        self.tail.setChecked(fx["tail_slow"])
        self.lead.setChecked(fx["fast_lead"])
        self.offset.setValue(fx["kill_offset"])
        self.tlen.setValue(fx["trans_len"])

    def done(self, r):
        self.timer.stop()
        self.queue.clear()
        if self.pv:
            self.pv.close()
            self.pv = None
        super().done(r)
