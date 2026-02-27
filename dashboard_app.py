# Copyright (c) 2026 Khalil ElAjmi
# Licensed under the MIT License.
# See LICENSE file in the project root for full license information.

from __future__ import annotations

import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Optional

import cv2
import numpy as np
from matplotlib.backends.backend_qt5agg import FigureCanvasQTAgg as FigureCanvas
from matplotlib.figure import Figure
from PyQt5.QtCore import QMutex, QObject, Qt, QThread, QTimer, pyqtSignal
from PyQt5.QtGui import QImage, QKeySequence, QPixmap
from PyQt5.QtWidgets import (
    QApplication,
    QComboBox,
    QHBoxLayout,
    QInputDialog,
    QLabel,
    QMainWindow,
    QMessageBox,
    QPushButton,
    QShortcut,
    QSlider,
    QVBoxLayout,
    QWidget,
)

from face_expression import EMOTION_COLORS, EMOTIONS, FaceExpressionEngine


@dataclass
class WorkerPacket:
    frame_bgr: np.ndarray
    emotion_probs: Dict[str, float]
    embedding: Optional[np.ndarray]
    fps: float
    name: str
    emotion: str
    landmarks: Optional[np.ndarray]


class VideoWorker(QThread):
    packet_ready = pyqtSignal(object)
    status_update = pyqtSignal(str)

    def __init__(self, engine: FaceExpressionEngine, camera_index: int = 0, parent: Optional[QObject] = None) -> None:
        super().__init__(parent)
        self.engine = engine
        self.camera_index = camera_index
        self._running = True
        self._mutex = QMutex()
        self._capture: Optional[cv2.VideoCapture] = None

    def stop(self) -> None:
        self._mutex.lock()
        self._running = False
        self._mutex.unlock()

    def _is_running(self) -> bool:
        self._mutex.lock()
        val = self._running
        self._mutex.unlock()
        return val

    def run(self) -> None:
        self._capture = cv2.VideoCapture(self.camera_index, cv2.CAP_DSHOW)
        if not self._capture.isOpened():
            self.status_update.emit("Unable to open webcam.")
            return

        self._capture.set(cv2.CAP_PROP_FRAME_WIDTH, 960)
        self._capture.set(cv2.CAP_PROP_FRAME_HEIGHT, 540)

        while self._is_running():
            ok, frame = self._capture.read()
            if not ok:
                self.msleep(10)
                continue

            frame = cv2.flip(frame, 1)

            result = self.engine.process_frame(frame)
            packet = WorkerPacket(
                frame_bgr=result.frame,
                emotion_probs=result.emotion_probs,
                embedding=result.embedding,
                fps=result.fps,
                name=result.name,
                emotion=result.emotion,
                landmarks=result.landmarks,
            )
            self.packet_ready.emit(packet)
            self.msleep(5)

        if self._capture is not None:
            self._capture.release()
            self._capture = None


class MplCanvas(FigureCanvas):
    def __init__(self, width: float = 4.2, height: float = 3.2, dpi: int = 100) -> None:
        self.figure = Figure(figsize=(width, height), dpi=dpi)
        self.ax = self.figure.add_subplot(111)
        super().__init__(self.figure)


class DashboardWindow(QMainWindow):
    def __init__(self) -> None:
        super().__init__()
        self.setWindowTitle("Face Recognition + Emotion Dashboard")
        self.resize(1280, 760)

        base_dir = Path(__file__).resolve().parent
        self.engine = FaceExpressionEngine(
            db_path=base_dir / "face_db.json",
            emotion_model_path=base_dir / "emotion_model.json",
            custom_emotion_path=base_dir / "emotion_samples.json",
        )

        self.latest_packet: Optional[WorkerPacket] = None
        self.last_render_time = time.perf_counter()

        self._build_ui()
        self._setup_shortcuts()
        self._start_worker()

    def _build_ui(self) -> None:
        central = QWidget(self)
        central.setStyleSheet("background-color: #0b0f16;")
        self.setCentralWidget(central)

        root = QVBoxLayout(central)
        root.setContentsMargins(10, 10, 10, 10)
        root.setSpacing(8)

        top_layout = QHBoxLayout()
        root.addLayout(top_layout, 1)

        self.video_label = QLabel("Starting camera...")
        self.video_label.setAlignment(Qt.AlignCenter)
        self.video_label.setMinimumSize(860, 560)
        self.video_label.setStyleSheet("background-color: #060912; color: #cfd8ff; border: 1px solid #1f2b3f;")

        right_panel_widget = QWidget(self)
        right_panel = QVBoxLayout(right_panel_widget)
        right_panel_widget.setFixedWidth(380)

        self.mesh_label = QLabel("3D Face Mesh")
        self.mesh_label.setAlignment(Qt.AlignCenter)
        self.mesh_label.setMinimumSize(340, 200)
        self.mesh_label.setStyleSheet("background-color: #060912; color: #cfd8ff; border: 1px solid #1f2b3f;")

        self.chart_canvas = MplCanvas(width=4.0, height=2.7)
        self._init_emotion_chart()

        right_panel.addWidget(self.chart_canvas)
        right_panel.addWidget(self.mesh_label)

        top_layout.addWidget(self.video_label, 2)
        top_layout.addWidget(right_panel_widget, 0)

        controls = QHBoxLayout()
        root.addLayout(controls)

        btn_style = (
            "QPushButton {"
            "background-color: #151c2a;"
            "color: #d6ddff;"
            "border: 1px solid #2a3550;"
            "padding: 6px 12px;"
            "border-radius: 6px;"
            "}"
            "QPushButton:hover { background-color: #1d2740; }"
            "QPushButton:pressed { background-color: #242f4a; }"
        )

        self.capture_btn = QPushButton("Capture (C)")
        self.register_btn = QPushButton("Register (R)")
        self.record_btn = QPushButton("Record Emotion")
        self.test_btn = QPushButton("FaceNet Test")
        self.quit_btn = QPushButton("Quit (Q)")

        for btn in (self.capture_btn, self.register_btn, self.record_btn, self.test_btn, self.quit_btn):
            btn.setStyleSheet(btn_style)

        self.emotion_combo = QComboBox()
        self.emotion_combo.addItems(EMOTIONS)
        self.emotion_combo.setStyleSheet(
            "QComboBox { background-color: #151c2a; color: #d6ddff; border: 1px solid #2a3550; padding: 4px 8px; }"
            "QComboBox QAbstractItemView { background-color: #0b0f16; color: #d6ddff; }"
        )

        controls.addWidget(self.capture_btn)
        controls.addWidget(self.register_btn)
        controls.addWidget(self.emotion_combo)
        controls.addWidget(self.record_btn)
        controls.addWidget(self.test_btn)
        controls.addWidget(self.quit_btn)

        self.threshold_slider = QSlider(Qt.Horizontal)
        self.threshold_slider.setMinimum(40)
        self.threshold_slider.setMaximum(80)
        self.threshold_slider.setValue(55)

        controls.addWidget(self.threshold_slider, 1)

        self.capture_btn.clicked.connect(self.on_capture)
        self.register_btn.clicked.connect(self.on_register)
        self.record_btn.clicked.connect(self.on_record_emotion)
        self.test_btn.clicked.connect(self.on_facenet_test)
        self.quit_btn.clicked.connect(self.close)
        self.threshold_slider.valueChanged.connect(self.on_threshold_changed)

        self.ui_timer = QTimer(self)
        self.ui_timer.setInterval(33)
        self.ui_timer.timeout.connect(self.on_ui_tick)
        self.ui_timer.start()

    def _setup_shortcuts(self) -> None:
        QShortcut(QKeySequence("C"), self, activated=self.on_capture)
        QShortcut(QKeySequence("R"), self, activated=self.on_register)
        QShortcut(QKeySequence("Q"), self, activated=self.close)

    def _start_worker(self) -> None:
        self.worker = VideoWorker(self.engine)
        self.worker.packet_ready.connect(self.on_packet)
        self.worker.status_update.connect(lambda msg: QMessageBox.warning(self, "Camera", msg))
        self.worker.start()

    def _init_emotion_chart(self) -> None:
        self.chart_canvas.ax.clear()
        bar_colors = [self._color_for_emotion(label) for label in EMOTIONS]
        self.bar_rects = self.chart_canvas.ax.bar(EMOTIONS, [0.0] * len(EMOTIONS), color=bar_colors)
        self.chart_canvas.ax.set_ylim(0.0, 1.0)
        self.chart_canvas.ax.set_title("Emotion Probabilities")
        self.chart_canvas.ax.set_ylabel("Probability")
        self.chart_canvas.ax.set_facecolor("#0b0f16")
        self.chart_canvas.figure.patch.set_facecolor("#0b0f16")
        self.chart_canvas.ax.tick_params(colors="#cfd8ff")
        self.chart_canvas.ax.title.set_color("#cfd8ff")
        self.chart_canvas.ax.yaxis.label.set_color("#cfd8ff")
        self.chart_canvas.figure.tight_layout()
        self.chart_canvas.draw_idle()

    def on_packet(self, packet: WorkerPacket) -> None:
        self.latest_packet = packet

    def on_ui_tick(self) -> None:
        if self.latest_packet is None:
            return

        packet = self.latest_packet
        rgb = cv2.cvtColor(packet.frame_bgr, cv2.COLOR_BGR2RGB)
        h, w, ch = rgb.shape
        bytes_per_line = ch * w
        qimg = QImage(rgb.data, w, h, bytes_per_line, QImage.Format_RGB888)

        target = self.video_label.size()
        pix = QPixmap.fromImage(qimg).scaled(target, Qt.KeepAspectRatio, Qt.SmoothTransformation)
        self.video_label.setPixmap(pix)

        self._update_emotion_chart(packet.emotion_probs)
        self._update_mesh_view(packet.landmarks)

    def _update_emotion_chart(self, probs: Dict[str, float]) -> None:
        values = [float(probs.get(label, 0.0)) for label in EMOTIONS]
        for rect, value in zip(self.bar_rects, values):
            rect.set_height(value)
        self.chart_canvas.draw_idle()

    def _update_mesh_view(self, landmarks: Optional[np.ndarray]) -> None:
        if landmarks is None:
            return
        width = max(1, self.mesh_label.width())
        height = max(1, self.mesh_label.height())
        canvas = np.zeros((height, width, 3), dtype=np.uint8)
        xs = (landmarks[:, 0] * (width - 1)).astype(np.int32)
        ys = (landmarks[:, 1] * (height - 1)).astype(np.int32)
        for x, y in zip(xs, ys):
            cv2.circle(canvas, (int(x), int(y)), 1, (255, 130, 200), -1)
        rgb = cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB)
        qimg = QImage(rgb.data, width, height, width * 3, QImage.Format_RGB888)
        self.mesh_label.setPixmap(QPixmap.fromImage(qimg))

    def on_threshold_changed(self, value: int) -> None:
        threshold = value / 100.0
        self.engine.set_threshold(threshold)

    def on_capture(self) -> None:
        ts = int(time.time())
        output = Path(__file__).resolve().parent / "captures" / f"capture_{ts}.jpg"
        ok = self.engine.save_last_capture(output)
        if not ok:
            QMessageBox.warning(self, "Capture", "No face available to capture.")

    def on_register(self) -> None:
        name, ok = QInputDialog.getText(self, "Register Face", "Enter person name:")
        if not ok:
            return
        registered = self.engine.register_last_face(name)
        if not registered:
            QMessageBox.warning(self, "Register", "No embedding available. Face must be visible first.")

    def on_facenet_test(self) -> None:
        report = self.engine.facenet_test_report()
        QMessageBox.information(self, "FaceNet Test", report)

    def on_record_emotion(self) -> None:
        label = self.emotion_combo.currentText()
        ok = self.engine.record_emotion_sample(label)
        if not ok:
            QMessageBox.warning(self, "Record Emotion", "No face landmarks available. Face must be visible first.")

    @staticmethod
    def _color_for_emotion(label: str) -> str:
        bgr = EMOTION_COLORS.get(label, (180, 120, 255))
        rgb = (bgr[2], bgr[1], bgr[0])
        return "#{:02x}{:02x}{:02x}".format(*rgb)

    def closeEvent(self, event) -> None:  # type: ignore[override]
        if hasattr(self, "ui_timer"):
            self.ui_timer.stop()
        if hasattr(self, "worker") and self.worker is not None:
            self.worker.stop()
            self.worker.wait(2000)
        event.accept()


def main() -> None:
    app = QApplication(sys.argv)
    window = DashboardWindow()
    window.show()
    sys.exit(app.exec_())


if __name__ == "__main__":
    main()
