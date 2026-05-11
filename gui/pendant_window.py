"""
gui.pendant_window
==================

Pendant-drop main window.
"""

import cv2
import time
import os
import csv
from pathlib import Path
import numpy as np
import pyqtgraph as pg
from pypylon import pylon
from PyQt6.QtWidgets import (QWidget, QVBoxLayout, QHBoxLayout, QPushButton,
                             QLabel, QFileDialog, QMessageBox, QComboBox,
                             QGroupBox, QRadioButton, QGraphicsView,
                             QGraphicsScene, QGraphicsPixmapItem,
                             QGraphicsRectItem, QGraphicsLineItem,
                             QGraphicsEllipseItem, QGraphicsPathItem,
                             QInputDialog, QFrame, QScrollArea, QListWidget,
                             QProgressDialog)
from PyQt6.QtCore import Qt, QTimer, pyqtSignal, QThread, QRectF
from PyQt6.QtGui import (QImage, QPixmap, QPainter, QWheelEvent, QMouseEvent,
                         QPen, QBrush, QColor, QPainterPath,
                         QShortcut, QKeySequence)

from core.image_processing import attempt_auto_calibration, attempt_auto_baseline
from core.pendant_calcs import extract_pendant_edges, draw_pendant_results
from core.physics_calcs import (calculate_physics, compute_worthington,
                                yl_profile)
from core.camera_handler import CameraHandler
from core.capture_session import CaptureSession
from gui.settings_dialog import SettingsDialog
from gui.threshold_dialog import ThresholdDialog
from gui.captured_strip import CapturedThumbnailStrip
from gui.styles import (DARK_STYLESHEET, BTN_PRIMARY, BTN_SUCCESS, BTN_DANGER,
                        BTN_ICON, make_cosmetic_pen, make_pixel_pen)

# Overlay colors
_COL_CONTOUR  = QColor(100, 200, 255)
_COL_BASELINE = QColor(  0, 220,  80)
_COL_FITCURVE = QColor(255, 110, 220)
_COL_AXIS     = QColor( 90, 255, 140)
_COL_APEX     = QColor(255, 235,  80)
_COL_R0CIRC   = QColor(255, 200,  80)


# =============================================================================
# Sequential Analysis worker (time series)
# =============================================================================
class AnalysisWorker(QThread):
    result_ready = pyqtSignal(float, dict, int, str)
    log_message = pyqtSignal(str)
    finished_processing = pyqtSignal()

    def __init__(self, extract_dir, process_dir, csv_path, pixel_to_m, baseline_y,
                 density_inner, density_outer, needle_tol_rel, rho_in_tol_rel, rho_out_tol_rel,
                 needle_diameter_m):
        super().__init__()
        self.extract_dir = extract_dir
        self.process_dir = process_dir
        self.csv_path = csv_path

        self.pixel_to_m  = pixel_to_m
        self.baseline_y  = baseline_y
        self.rho_in      = density_inner
        self.rho_out     = density_outer
        self.needle_tol  = needle_tol_rel
        self.rho_in_tol  = rho_in_tol_rel
        self.rho_out_tol = rho_out_tol_rel
        self.d_needle_m  = needle_diameter_m

        self.frame_queue = []
        self.running     = True
        self.video_ended = False

    def run(self):
        with open(self.csv_path, 'w', newline='') as f:
            writer = csv.writer(f)
            writer.writerow(['Frame', 'Time_s', 'IFT_mNm', 'Volume_uL', 'Beta', 'R0_mm', 'QC_Pass'])

            while self.running:
                if self.frame_queue:
                    frame_idx, timestamp, frame = self.frame_queue.pop(0)

                    if self.extract_dir is not None:
                        raw_filename = f"raw_{frame_idx:06d}.png"
                        raw_path = os.path.join(self.extract_dir, raw_filename)
                        cv2.imwrite(raw_path, frame)

                    edges_df = extract_pendant_edges(frame)
                    drawn_img = frame.copy()
                    results = {}

                    if edges_df is not None:
                        try:
                            results = calculate_physics(
                                edges_df, self.baseline_y, self.pixel_to_m,
                                density_inner=self.rho_in,
                                density_outer=self.rho_out,
                                needle_tol_rel=self.needle_tol,
                                density_inner_tol_rel=self.rho_in_tol,
                                density_outer_tol_rel=self.rho_out_tol,
                            )
                            if results.get('fit_success'):
                                results = compute_worthington(results, self.d_needle_m)

                                drawn_img, _, _, _ = draw_pendant_results(frame, edges_df, self.baseline_y, results)

                                writer.writerow([
                                    frame_idx,
                                    f"{timestamp:.3f}",
                                    f"{results.get('ift_mNm', 0):.3f}",
                                    f"{results.get('volume_ul', 0):.3f}",
                                    f"{results.get('beta', 0):.4f}",
                                    f"{results.get('R0_mm', 0):.4f}",
                                    results.get('qc_pass', False)
                                ])
                                f.flush()
                        except Exception as e:
                            self.log_message.emit(f"Physics error on frame {frame_idx}: {str(e)}")

                    proc_filename = f"processed_{frame_idx:06d}.png"
                    proc_path = os.path.join(self.process_dir, proc_filename)
                    cv2.imwrite(proc_path, drawn_img)

                    self.result_ready.emit(timestamp, results, frame_idx, proc_path)

                else:
                    if self.video_ended:
                        break
                    time.sleep(0.02)

        self.finished_processing.emit()

    def stop(self):
        self.running = False


# =============================================================================
# Graphics view
# =============================================================================
class ZoomableGraphicsView(QGraphicsView):
    image_clicked   = pyqtSignal(int, int)
    mouse_moved     = pyqtSignal(int, int)
    calib_box_ready = pyqtSignal(int, int, int, int)

    def __init__(self):
        super().__init__()
        self.scene = QGraphicsScene(self)
        self.setScene(self.scene)
        self.image_item = QGraphicsPixmapItem()
        self.scene.addItem(self.image_item)

        self.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        self.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, False)
        self.setTransformationAnchor(QGraphicsView.ViewportAnchor.AnchorUnderMouse)
        self.setResizeAnchor(QGraphicsView.ViewportAnchor.AnchorUnderMouse)
        self.setBackgroundBrush(QColor("#0f1018"))
        self.setMouseTracking(True)

        self.interaction_mode = 'idle'
        self.waiting_for_click = False
        self.crop_start = None
        self.crop_rect_item = None
        self.dynamic_items = []
        self._is_panning = False
        self._pan_start = None

    def set_image(self, cv_img, auto_fit=False):
        rgb = cv2.cvtColor(cv_img, cv2.COLOR_BGR2RGB)
        h, w, ch = rgb.shape
        qt_img = QImage(rgb.data, w, h, ch * w, QImage.Format.Format_RGB888)
        pixmap = QPixmap.fromImage(qt_img)
        first_load = self.image_item.pixmap().isNull()
        self.image_item.setPixmap(pixmap)
        if first_load or auto_fit:
            self.scene.setSceneRect(self.image_item.boundingRect())
            self.fitInView(self.scene.itemsBoundingRect(),
                           Qt.AspectRatioMode.KeepAspectRatio)

    def clear_dynamic_drawings(self):
        for item in self.dynamic_items:
            if item.scene() == self.scene:
                self.scene.removeItem(item)
        self.dynamic_items.clear()
        self.crop_rect_item = None

    def set_mode(self, mode):
        self.interaction_mode = mode
        self.clear_dynamic_drawings()

    def get_crop_rect(self):
        if self.crop_rect_item:
            r = self.crop_rect_item.rect()
            return int(r.x()), int(r.y()), int(r.width()), int(r.height())
        return None

    def wheelEvent(self, event: QWheelEvent):
        if self.image_item.pixmap().isNull():
            return
        factor = 1.15 if event.angleDelta().y() > 0 else 1 / 1.15
        self.scale(factor, factor)

    def mousePressEvent(self, event: QMouseEvent):
        if event.button() == Qt.MouseButton.RightButton:
            self._is_panning = True
            self._pan_start = event.pos()
            self.setCursor(Qt.CursorShape.ClosedHandCursor)
            event.accept()
        elif event.button() == Qt.MouseButton.LeftButton:
            if not self.image_item.pixmap().isNull():
                pos = self.mapToScene(event.pos())
                x, y = int(pos.x()), int(pos.y())
                if self.interaction_mode in ('crop', 'calib_box'):
                    self.crop_start = (x, y)
                    self.crop_rect_item = QGraphicsRectItem()
                    color = (Qt.GlobalColor.cyan if self.interaction_mode == 'crop'
                             else Qt.GlobalColor.yellow)
                    self.crop_rect_item.setPen(make_pixel_pen(color))
                    self.scene.addItem(self.crop_rect_item)
                    self.dynamic_items.append(self.crop_rect_item)
                elif self.waiting_for_click and self.image_item.contains(pos):
                    self.image_clicked.emit(x, y)
            super().mousePressEvent(event)

    def mouseMoveEvent(self, event: QMouseEvent):
        if self._is_panning:
            dx = event.pos().x() - self._pan_start.x()
            dy = event.pos().y() - self._pan_start.y()
            self.horizontalScrollBar().setValue(
                self.horizontalScrollBar().value() - dx)
            self.verticalScrollBar().setValue(
                self.verticalScrollBar().value() - dy)
            self._pan_start = event.pos()
            event.accept()
        else:
            if not self.image_item.pixmap().isNull():
                pos = self.mapToScene(event.pos())
                x, y = int(pos.x()), int(pos.y())
                if self.interaction_mode in ('crop', 'calib_box') and self.crop_start is not None:
                    sx, sy = self.crop_start
                    rect = QRectF(min(sx, x) + 0.5, min(sy, y) + 0.5,
                                  abs(x - sx), abs(y - sy))
                    self.crop_rect_item.setRect(rect)
                elif self.waiting_for_click and self.image_item.contains(pos):
                    self.mouse_moved.emit(x, y)
            super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event: QMouseEvent):
        if event.button() == Qt.MouseButton.LeftButton:
            if self.interaction_mode == 'crop':
                self.crop_start = None
            elif self.interaction_mode == 'calib_box':
                if self.crop_rect_item:
                    r = self.crop_rect_item.rect()
                    self.calib_box_ready.emit(int(r.x()), int(r.y()),
                                              int(r.width()), int(r.height()))
                self.crop_start = None
                self.set_mode('idle')
        if event.button() == Qt.MouseButton.RightButton:
            self._is_panning = False
            self.setCursor(Qt.CursorShape.ArrowCursor)
            event.accept()
        else:
            super().mouseReleaseEvent(event)


# =============================================================================
# Pendant window
# =============================================================================
class PendantWindow(QWidget):
    def __init__(self, camera_type="Basler"):
        super().__init__()
        self.setWindowTitle("Pendant Drop Analysis")
        self.resize(1380, 880)
        self.setStyleSheet(DARK_STYLESHEET)

        # --- state ----------------------------------------------------
        self.capture = None
        self.video_filepath = None
        self.live_camera = CameraHandler(camera_type)
        self.timer = QTimer(); self.timer.timeout.connect(self.update_frame)
        self.current_raw_image = None
        self.is_video_file = False

        self.needle_mm        = 0.7176
        self.density_inner    = 998.2
        self.density_outer    = 1.204

        self.ts_interval_type = "Time (seconds)"
        self.ts_interval      = 1.0

        self.needle_tol_rel   = 0.010
        self.rho_in_tol_rel   = 0.0005
        self.rho_out_tol_rel  = 0.020

        self.edges_df = None
        self.pixel_to_m = None
        self.width_px = None
        self.baseline_y = None
        self.click_mode = None
        self.calib_pts = []
        self.guide_item = None
        self.last_results = None

        self._result_overlays = []
        self._baseline_overlay = None

        self.worker = None
        self.time_data, self.ift_data, self.ift_err, self.qc_flags, self.vol_data = [], [], [], [], []
        self.processed_images_map = {}
        self.last_grab_time = -999.0
        self.ts_start_wall_time = 0
        self.live_frame_counter = 0

        # Live-capture session: created lazily on first capture, owns the
        # run_<timestamp> folder and thumbnails for one camera-on cycle.
        self.capture_session = CaptureSession()

        # --- root layout ----------------------------------------------
        main_layout = QHBoxLayout(self)
        main_layout.setContentsMargins(10, 10, 10, 10)
        main_layout.setSpacing(10)

        self.image_label = ZoomableGraphicsView()
        self.image_label.setStyleSheet(
            "QGraphicsView{background-color:#0f1018;border:1px solid #343852;"
            "border-radius:6px;}")
        self.image_label.setMinimumSize(640, 480)
        self.image_label.image_clicked.connect(self.handle_image_click)
        self.image_label.mouse_moved.connect(self.handle_mouse_move)
        self.image_label.calib_box_ready.connect(self.handle_calib_box)

        # --- Wrap image view + capture-thumbnail strip in a vertical column ---
        left_container = QWidget()
        left_layout = QVBoxLayout(left_container)
        left_layout.setContentsMargins(0, 0, 0, 0)
        left_layout.setSpacing(6)
        left_layout.addWidget(self.image_label, stretch=1)

        self.thumbnail_strip = CapturedThumbnailStrip()
        self.thumbnail_strip.thumbnail_clicked.connect(self.load_captured_image)
        self.thumbnail_strip.batch_compute_clicked.connect(self.batch_compute_captured)
        self.thumbnail_strip.hide()
        left_layout.addWidget(self.thumbnail_strip)

        main_layout.addWidget(left_container, stretch=3)

        # --- scrollable right panel -----------------------------------
        right_scroll = QScrollArea()
        right_scroll.setWidgetResizable(True)
        right_scroll.setFrameShape(QFrame.Shape.NoFrame)
        right_scroll.setMinimumWidth(420)
        right_scroll.setMaximumWidth(520)
        right_host = QWidget()
        right_scroll.setWidget(right_host)
        main_layout.addWidget(right_scroll, stretch=2)
        right_panel = QVBoxLayout(right_host)
        right_panel.setContentsMargins(4, 4, 8, 4)
        right_panel.setSpacing(8)

        # Mode + settings icon
        mode_row = QHBoxLayout()
        self.radio_static = QRadioButton("Static")
        self.radio_ts     = QRadioButton("Time series")
        self.radio_static.setChecked(True)
        mode_row.addWidget(self.radio_static)
        mode_row.addWidget(self.radio_ts)
        mode_row.addStretch(1)
        self.btn_settings = QPushButton("⚙")
        self.btn_settings.setFixedWidth(40)
        self.btn_settings.setToolTip(
            "Physical parameters and measurement tolerances")
        self.btn_settings.setStyleSheet(BTN_ICON)
        mode_row.addWidget(self.btn_settings)
        mode_box = QGroupBox("Analysis mode")
        mode_box.setLayout(mode_row)
        right_panel.addWidget(mode_box)

        # Source & prep
        box_source = QGroupBox("Source input and preparation")
        l_source = QVBoxLayout()
        h_source1 = QHBoxLayout()
        self.btn_upload_img    = QPushButton("Upload image")
        self.btn_upload_folder = QPushButton("Upload folder")
        self.btn_upload_folder.setToolTip(
            "Pick a folder of images; they will populate the strip below in "
            "filename order. Use 'Compute for all captured frames' to batch "
            "process them into a CSV.")
        self.btn_upload_vid    = QPushButton("Upload video")
        h_source1.addWidget(self.btn_upload_img)
        h_source1.addWidget(self.btn_upload_folder)
        h_source1.addWidget(self.btn_upload_vid)
        self.btn_camera  = QPushButton("Start live camera")
        self.btn_capture = QPushButton("📸  Capture frame  (Space)")
        self.btn_capture.setToolTip(
            "Press the Space bar to capture a frame while the camera is live.\n"
            "Each frame is saved into the run_<timestamp> folder, and a "
            "thumbnail is added below the live view.")
        self.btn_capture.hide()
        h_prep = QHBoxLayout()
        self.btn_crop       = QPushButton("✂  Crop")
        self.btn_apply_crop = QPushButton("✓  Apply crop")
        self.btn_apply_crop.setStyleSheet(BTN_SUCCESS)
        self.btn_thresh     = QPushButton("🎛  Threshold…")
        self.btn_crop.setEnabled(False)
        self.btn_thresh.setEnabled(False)
        self.btn_apply_crop.hide()
        h_prep.addWidget(self.btn_crop)
        h_prep.addWidget(self.btn_apply_crop)
        h_prep.addWidget(self.btn_thresh)
        l_source.addLayout(h_source1)
        l_source.addWidget(self.btn_camera)
        l_source.addWidget(self.btn_capture)
        l_source.addLayout(h_prep)
        box_source.setLayout(l_source)
        right_panel.addWidget(box_source)

        # Step 1 | Step 2 side-by-side
        calib_base_row = QHBoxLayout()
        calib_base_row.setSpacing(8)

        self.box_calib = QGroupBox("Step 1 · Calibration")
        l_calib = QVBoxLayout()
        self.combo_calib = QComboBox()
        self.combo_calib.addItems(
            ["Vertical Needle", "Sphere", "Misc", "Direct Input"])
        h_calib_btns = QHBoxLayout()
        self.btn_calib_auto   = QPushButton("Auto")
        self.btn_calib_manual = QPushButton("Manual")
        h_calib_btns.addWidget(self.btn_calib_auto)
        h_calib_btns.addWidget(self.btn_calib_manual)
        self.lbl_calib_res = QLabel("Awaiting input…")
        self.lbl_calib_res.setWordWrap(True)
        l_calib.addWidget(self.combo_calib)
        l_calib.addLayout(h_calib_btns)
        l_calib.addWidget(self.lbl_calib_res)
        self.box_calib.setLayout(l_calib)
        self.box_calib.setEnabled(False)

        self.box_base = QGroupBox("Step 2 · Baseline")
        l_base = QVBoxLayout()
        self.combo_base = QComboBox()
        self.combo_base.addItems(["Auto", "Manual"])
        self.btn_run_base = QPushButton("Run baseline")
        self.lbl_base_res = QLabel("Awaiting calibration…")
        self.lbl_base_res.setWordWrap(True)
        l_base.addWidget(self.combo_base)
        l_base.addWidget(self.btn_run_base)
        l_base.addWidget(self.lbl_base_res)
        self.box_base.setLayout(l_base)
        self.box_base.setEnabled(False)

        calib_base_row.addWidget(self.box_calib, 1)
        calib_base_row.addWidget(self.box_base, 1)
        right_panel.addLayout(calib_base_row)

        # Step 3 · Analyze + results
        self.box_analyze = QGroupBox("Step 3 · Analyze")
        l_analyze = QVBoxLayout(); l_analyze.setSpacing(6)

        h_analyze_btns = QHBoxLayout()
        self.btn_analyze_static = QPushButton("Calculate IFT")
        self.btn_analyze_static.setStyleSheet(BTN_PRIMARY)
        self.btn_analyze_time = QPushButton("▶  Start time series")
        self.btn_analyze_time.setStyleSheet(BTN_SUCCESS)
        h_analyze_btns.addWidget(self.btn_analyze_static)
        h_analyze_btns.addWidget(self.btn_analyze_time)
        l_analyze.addLayout(h_analyze_btns)

        # NEW: Processing Log List
        self.log_list = QListWidget()
        self.log_list.setStyleSheet("background-color: #0f1018; color: #8e95ae; font-size: 9pt; border: 1px solid #343852;")
        self.log_list.setMaximumHeight(90)
        self.log_list.hide()
        l_analyze.addWidget(self.log_list)

        # Results card
        self.results_card = QFrame(objectName="card")
        rc = QVBoxLayout(self.results_card)
        rc.setContentsMargins(12, 10, 12, 10); rc.setSpacing(3)

        self.lbl_sigma_big = QLabel("—")
        self.lbl_sigma_big.setStyleSheet(
            "font-size:22pt; font-weight:700; color:#ffffff;")
        self.lbl_sigma_unc = QLabel("")
        self.lbl_sigma_unc.setStyleSheet("color:#aab4d0;")
        self.lbl_qc_badge = QLabel("")
        self.lbl_qc_badge.setStyleSheet("color:#9aa3b8; font-weight:600;")
        self.lbl_meta = QLabel("")
        self.lbl_meta.setStyleSheet("color:#c3c8dc;")
        self.lbl_meta.setWordWrap(True)
        self.lbl_dsde = QLabel("")
        self.lbl_dsde.setStyleSheet("color:#9aa3b8; font-style:italic;")
        self.lbl_unc_breakdown = QLabel("")
        self.lbl_unc_breakdown.setStyleSheet(
            "color:#8e95ae; font-family:'Consolas','Menlo',monospace; "
            "font-size:9pt;")

        rc.addWidget(self.lbl_sigma_big)
        rc.addWidget(self.lbl_sigma_unc)
        rc.addWidget(self.lbl_qc_badge)
        rc.addWidget(self.lbl_meta)
        rc.addWidget(self.lbl_dsde)
        rc.addWidget(self.lbl_unc_breakdown)

        l_analyze.addWidget(self.results_card)
        self.box_analyze.setLayout(l_analyze)
        self.box_analyze.setEnabled(False)
        right_panel.addWidget(self.box_analyze)

        # Plot with fully visible padded axes
        pg.setConfigOption('background', '#0f1018')
        pg.setConfigOption('foreground', '#c3c8dc')
        self.graph_widget = pg.PlotWidget(title="IFT vs time")

        bottom_axis = self.graph_widget.getPlotItem().getAxis('bottom')
        bottom_axis.setHeight(40)
        self.graph_widget.getPlotItem().layout.setContentsMargins(10, 10, 10, 20)

        self.graph_widget.setLabel('left',   'IFT (mN/m)')
        self.graph_widget.setLabel('bottom', 'Time (s)')
        self.graph_widget.showGrid(x=True, y=True, alpha=0.25)

        self.plot_line = self.graph_widget.plot(
            [], [], pen=pg.mkPen(color='#8ab4ff', width=2))

        # Make points hoverable and clickable
        self.plot_pts_pass = pg.ScatterPlotItem(
            size=9, pen=pg.mkPen(None), brush=pg.mkBrush('#4fd07b'), hoverable=True, hoverBrush=pg.mkBrush('#ffffff'))
        self.plot_pts_fail = pg.ScatterPlotItem(
            size=9, pen=pg.mkPen(None), brush=pg.mkBrush('#ff6a4d'), hoverable=True, hoverBrush=pg.mkBrush('#ffffff'))

        self.plot_pts_pass.sigClicked.connect(self.on_plot_point_clicked)
        self.plot_pts_fail.sigClicked.connect(self.on_plot_point_clicked)
        self.plot_pts_pass.sigHovered.connect(self.on_plot_point_hovered)
        self.plot_pts_fail.sigHovered.connect(self.on_plot_point_hovered)

        self.graph_widget.addItem(self.plot_pts_pass)
        self.graph_widget.addItem(self.plot_pts_fail)

        self.err_item = pg.ErrorBarItem(
            x=np.array([]), y=np.array([]),
            top=np.array([]), bottom=np.array([]),
            pen=pg.mkPen('#5a85e2', width=1.2))
        self.graph_widget.addItem(self.err_item)

        # Hover text item
        self.hover_text = pg.TextItem(text="", color=(255, 255, 255), fill=pg.mkBrush(20, 20, 30, 220), border=pg.mkPen('#343852'))
        self.hover_text.setAnchor((0.5, 1.5))
        self.hover_text.hide()
        self.graph_widget.addItem(self.hover_text)

        self.graph_widget.setMinimumHeight(240)
        right_panel.addWidget(self.graph_widget)
        right_panel.addStretch(1)

        # wiring
        self.radio_static.toggled.connect(self.switch_mode)
        self.radio_ts.toggled.connect(self.switch_mode)
        self.btn_settings.clicked.connect(self.open_settings)
        self.btn_upload_img.clicked.connect(self.upload_picture)
        self.btn_upload_folder.clicked.connect(self.upload_folder)
        self.btn_upload_vid.clicked.connect(self.upload_video)
        self.btn_camera.clicked.connect(self.start_camera)
        self.btn_capture.clicked.connect(self.capture_frame)
        self.btn_crop.clicked.connect(self.start_crop)
        self.btn_apply_crop.clicked.connect(self.apply_crop)
        self.btn_thresh.clicked.connect(self.open_threshold_dialog)
        self.btn_calib_auto.clicked.connect(self.start_auto_calib)
        self.btn_calib_manual.clicked.connect(self.start_manual_calib)
        self.combo_calib.currentTextChanged.connect(self.update_calib_buttons)
        self.btn_run_base.clicked.connect(self.run_baseline)
        self.btn_analyze_static.clicked.connect(self.run_static_analysis)
        self.btn_analyze_time.clicked.connect(self.toggle_time_series)

        self.switch_mode()

        # Space-bar shortcut for live capture. WindowShortcut context means
        # it fires whenever this window is active, and any modal dialog
        # (input prompts, settings, threshold tuner) naturally suppresses it
        # because they steal focus.
        self.capture_shortcut = QShortcut(QKeySequence(Qt.Key.Key_Space), self)
        self.capture_shortcut.activated.connect(self.capture_frame)

    # =========================================================================
    # Interactive Graph
    # =========================================================================
    def on_plot_point_clicked(self, plot, points):
        """Loads the processed frame when a user clicks on the graph point."""
        if not points: return
        pt = points[0]
        x_val = pt.pos().x()

        if not self.processed_images_map: return
        closest_ts = min(self.processed_images_map.keys(), key=lambda k: abs(k - x_val))

        img_path = self.processed_images_map[closest_ts]
        if os.path.exists(img_path):
            img = cv2.imread(img_path)
            self._clear_result_overlays()
            self._clear_baseline_overlay()
            self.image_label.set_image(img, auto_fit=True)
            self.log_message(f"Loaded processed frame at {closest_ts:.2f}s")

    def on_plot_point_hovered(self, plot, points):
        """Displays a tooltip with IFT and Volume data on hover."""
        if points:
            pt = points[0]
            data = pt.data()
            if data:
                text = f"Time: {data['t']:.2f}s\nIFT: {data['ift']:.2f} mN/m\nVol: {data['vol']:.2f} µL"
                self.hover_text.setText(text)
                self.hover_text.setPos(pt.pos())
                self.hover_text.show()
        else:
            self.hover_text.hide()

    def log_message(self, msg):
        self.log_list.addItem(msg)
        self.log_list.scrollToBottom()

    # =========================================================================
    # Overlay management
    # =========================================================================
    def _clear_result_overlays(self):
        for item in self._result_overlays:
            if item.scene() is self.image_label.scene:
                self.image_label.scene.removeItem(item)
        self._result_overlays.clear()

    def _clear_baseline_overlay(self):
        if self._baseline_overlay is not None and \
                self._baseline_overlay.scene() is self.image_label.scene:
            self.image_label.scene.removeItem(self._baseline_overlay)
        self._baseline_overlay = None

    def _add_overlay_polyline(self, xs, ys, color, dashed=False):
        path = QPainterPath()
        path.moveTo(float(xs[0]) + 0.5, float(ys[0]) + 0.5)
        for i in range(1, len(xs)):
            path.lineTo(float(xs[i]) + 0.5, float(ys[i]) + 0.5)
        item = QGraphicsPathItem(path)
        item.setPen(make_cosmetic_pen(color, dashed=dashed))
        item.setBrush(QBrush(Qt.BrushStyle.NoBrush))
        self.image_label.scene.addItem(item)
        self._result_overlays.append(item)

    def _paint_baseline(self, y):
        self._clear_baseline_overlay()
        if self.current_raw_image is None:
            return
        w = self.current_raw_image.shape[1]
        line = QGraphicsLineItem(0.0, float(y) + 0.5, float(w), float(y) + 0.5)
        line.setPen(make_cosmetic_pen(_COL_BASELINE))
        self.image_label.scene.addItem(line)
        self._baseline_overlay = line

    def _draw_pendant_overlays(self, results):
        self._clear_result_overlays()
        scene = self.image_label.scene

        ys  = results.get('ys_use', [])
        lxs = results.get('lxs', [])
        rxs = results.get('rxs', [])

        if len(ys) == 0: return

        self._add_overlay_polyline(lxs, ys, _COL_CONTOUR)
        self._add_overlay_polyline(rxs, ys, _COL_CONTOUR)

        beta = results.get('beta', 0)
        ax = results.get('x_axis_fit', 0)
        ay = results.get('y_apex_fit', 0)
        R0 = results.get('R0_px', 0)

        _, xn, zn, _ = yl_profile(beta, n=700)
        xr = ax + xn * R0
        xl = ax - xn * R0
        yt = ay - zn * R0
        mask = (yt >= self.baseline_y - 2) & (yt <= ay + 2)
        if mask.sum() > 2:
            self._add_overlay_polyline(xr[mask], yt[mask], _COL_FITCURVE)
            self._add_overlay_polyline(xl[mask], yt[mask], _COL_FITCURVE)

        cy_circle = ay - R0
        ellipse = QGraphicsEllipseItem(ax - R0 + 0.5,
                                       cy_circle - R0 + 0.5,
                                       2 * R0, 2 * R0)
        ellipse.setPen(make_cosmetic_pen(_COL_R0CIRC, dashed=True))
        ellipse.setBrush(QBrush(Qt.BrushStyle.NoBrush))
        scene.addItem(ellipse)
        self._result_overlays.append(ellipse)

        axis = QGraphicsLineItem(ax + 0.5, float(self.baseline_y),
                                 ax + 0.5, ay + 10)
        axis.setPen(make_cosmetic_pen(_COL_AXIS, dashed=True))
        scene.addItem(axis)
        self._result_overlays.append(axis)

        ch_len = 7
        h = QGraphicsLineItem(ax - ch_len + 0.5, ay + 0.5,
                              ax + ch_len + 0.5, ay + 0.5)
        h.setPen(make_cosmetic_pen(_COL_APEX))
        scene.addItem(h); self._result_overlays.append(h)
        v = QGraphicsLineItem(ax + 0.5, ay - ch_len + 0.5,
                              ax + 0.5, ay + ch_len + 0.5)
        v.setPen(make_cosmetic_pen(_COL_APEX))
        scene.addItem(v); self._result_overlays.append(v)

    # =========================================================================
    # UI helpers
    # =========================================================================
    def switch_mode(self):
        self.stop_camera()
        self.clear_guide()
        if self.radio_static.isChecked():
            self.btn_upload_img.show()
            self.btn_upload_folder.show()
            self.btn_upload_vid.hide()
            self.btn_analyze_static.show(); self.btn_analyze_time.hide()
            self.graph_widget.hide()
            self.log_list.hide()
            self.results_card.show()
        else:
            self.btn_upload_img.hide()
            self.btn_upload_folder.hide()
            self.btn_upload_vid.show()
            self.btn_analyze_static.hide(); self.btn_analyze_time.show()
            self.graph_widget.show()
            self.log_list.show()
            self.results_card.hide()

    def open_settings(self):
        dialog = SettingsDialog(
            self.needle_mm, self.density_inner, self.density_outer,
            self.ts_interval,
            self.needle_tol_rel, self.rho_in_tol_rel, self.rho_out_tol_rel,
            self.ts_interval_type,
            self)
        dialog.setStyleSheet(DARK_STYLESHEET)
        if dialog.exec():
            (self.needle_mm, self.density_inner, self.density_outer,
             self.ts_interval, self.needle_tol_rel,
             self.rho_in_tol_rel, self.rho_out_tol_rel) = dialog.get_values()

            self.ts_interval_type = dialog.get_ts_interval_type()

            if self.width_px is not None:
                self.pixel_to_m = (self.needle_mm / 1000.0) / self.width_px

    def start_crop(self):
        self.image_label.set_mode('crop')
        self.btn_apply_crop.show(); self.btn_crop.hide()

    def apply_crop(self):
        rect = self.image_label.get_crop_rect()
        if rect:
            x, y, w, h = rect
            if w > 10 and h > 10 and self.current_raw_image is not None:
                H, W = self.current_raw_image.shape[:2]
                y1, y2 = max(0, y), min(H, y + h)
                x1, x2 = max(0, x), min(W, x + w)
                cropped = self.current_raw_image[y1:y2, x1:x2]
                self.setup_image_for_analysis(cropped)
        self.btn_apply_crop.hide(); self.btn_crop.show()
        self.image_label.set_mode('idle')

    def open_threshold_dialog(self):
        if self.current_raw_image is not None:
            dialog = ThresholdDialog(self.current_raw_image, self)
            dialog.setStyleSheet(DARK_STYLESHEET)
            if dialog.exec():
                self.setup_image_for_analysis(dialog.get_processed_image())

    # --- calibration ---------------------------------------------------
    def update_calib_buttons(self, text):
        self.btn_calib_auto.setEnabled(text not in ("Misc", "Direct Input"))
        self.btn_calib_manual.setText(
            "Enter value" if text == "Direct Input" else "Manual")

    def start_manual_calib(self):
        if self.current_raw_image is None:
            return
        mode = self.combo_calib.currentText()
        if mode == "Direct Input":
            val, ok = QInputDialog.getDouble(
                self, "Pixel scale", "Enter scale (mm/px):", 0.01, decimals=6)
            if ok and val > 0:
                self.pixel_to_m = val / 1000.0
                self._set_calib_label(f"Scale: {val:.5f} mm/px", success=True)
                self.box_base.setEnabled(True)
        else:
            self.click_mode = 'calib'
            self.calib_pts = []
            self.image_label.waiting_for_click = True
            self.image_label.set_image(self.current_raw_image, auto_fit=False)
            self.lbl_calib_res.setText("Click TWO points.")

    def start_auto_calib(self):
        if self.current_raw_image is None:
            return
        self.image_label.set_image(self.current_raw_image, auto_fit=False)
        self.image_label.set_mode('calib_box')
        self.lbl_calib_res.setText("Draw a tight box around the reference object.")

    def handle_calib_box(self, x, y, w, h):
        if w < 5 or h < 5:
            self._set_calib_label("Box too small. Try again.", success=False)
            return
        mode = self.combo_calib.currentText()
        H, W = self.current_raw_image.shape[:2]
        y1, y2 = max(0, y), min(H, y + h)
        x1, x2 = max(0, x), min(W, x + w)
        roi = self.current_raw_image[y1:y2, x1:x2]
        pixel_dist, draw_info = self.auto_measure_roi(roi, mode)
        if pixel_dist is None or pixel_dist == 0:
            self._set_calib_label("Auto failed. Shape not found.", success=False)
            self.image_label.set_mode('idle')
            return

        preview = self.current_raw_image.copy()
        cv2.rectangle(preview, (x1, y1), (x2, y2), (255, 255, 0), 1)
        if draw_info[0] == 'line':
            pt1, pt2 = draw_info[1]
            cv2.line(preview,
                     (pt1[0] + x1, pt1[1] + y1),
                     (pt2[0] + x1, pt2[1] + y1),
                     (0, 255, 255), 1)
        elif draw_info[0] == 'circle':
            c_global = (draw_info[1][0] + x1, draw_info[1][1] + y1)
            cv2.circle(preview, c_global, draw_info[2], (0, 255, 255), 1)
        self.image_label.set_image(preview, auto_fit=False)
        self.image_label.set_mode('idle')

        val, ok = QInputDialog.getDouble(
            self, "Verify auto calibration",
            f"Auto detected: {pixel_dist:.1f} px.\n"
            "Verify the cyan marker on the image.\n"
            "Enter real physical size (mm):",
            self.needle_mm, decimals=4)
        if ok and val > 0:
            self.pixel_to_m = (val / 1000.0) / pixel_dist
            self.width_px = pixel_dist
            self.needle_mm = val
            self._set_calib_label(f"Auto: {pixel_dist:.1f} px ≡ {val} mm",
                                  success=True)
            self.box_base.setEnabled(True)
        else:
            self.image_label.set_image(self.current_raw_image, auto_fit=False)

    def auto_measure_roi(self, img_roi, mode):
        gray = cv2.cvtColor(img_roi, cv2.COLOR_BGR2GRAY)
        blurred = cv2.GaussianBlur(gray, (5, 5), 0)
        _, thresh = cv2.threshold(blurred, 0, 255,
                                  cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
        corners = (float(thresh[0, 0]) + thresh[-1, -1]
                   + thresh[0, -1] + thresh[-1, 0]) / 4
        if corners > 127:
            thresh = cv2.bitwise_not(thresh)
        contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL,
                                       cv2.CHAIN_APPROX_SIMPLE)
        if not contours:
            return None, None
        largest = max(contours, key=cv2.contourArea)

        if mode == "Vertical Needle":
            mask = np.zeros_like(thresh)
            cv2.drawContours(mask, [largest], -1, 255, thickness=cv2.FILLED)
            widths, best_line = [], None
            mid_y = mask.shape[0] // 2
            for row in range(mask.shape[0]):
                cols = np.where(mask[row] > 0)[0]
                if len(cols):
                    widths.append(cols[-1] - cols[0])
                    if row == mid_y:
                        best_line = ((cols[0], row), (cols[-1], row))
            if not best_line and widths:
                r = np.where(mask > 0)[0][0]
                c = np.where(mask[r] > 0)[0]
                best_line = ((c[0], r), (c[-1], r))
            return ((np.median(widths), ('line', best_line))
                    if widths else (None, None))
        elif mode == "Sphere":
            (cx, cy), radius = cv2.minEnclosingCircle(largest)
            return (radius * 2, ('circle', (int(cx), int(cy)), int(radius)))
        return None, None

    # --- source loading ------------------------------------------------
    def upload_picture(self):
        self.stop_camera()
        self.is_video_file = False
        fp, _ = QFileDialog.getOpenFileName(
            self, "Open Image", "", "Image Files (*.png *.jpg *.jpeg *.bmp *.tif)")
        if fp:
            img = cv2.imread(fp, cv2.IMREAD_COLOR)
            if img is not None:
                self.setup_image_for_analysis(img)

    def upload_folder(self):
        """Pick a folder of images and populate the strip in filename order.

        Repurposes the CaptureSession so the existing 'Compute for all
        captured frames' batch button works exactly as it would for a
        live capture run.
        """
        self.stop_camera()
        self.is_video_file = False

        folder = QFileDialog.getExistingDirectory(self, "Choose image folder")
        if not folder:
            return

        loaded = self.capture_session.load_from_folder(folder)
        if not loaded:
            QMessageBox.warning(
                self, "No images",
                "No supported image files (.png/.jpg/.jpeg/.bmp/.tif) "
                "were found in that folder.")
            return

        self.thumbnail_strip.clear_thumbnails()
        for i, (path, stamp) in enumerate(loaded, start=1):
            img = cv2.imread(path)
            if img is None:
                continue
            self.thumbnail_strip.add_thumbnail(img, path, i, stamp)
        self.thumbnail_strip.set_header(
            f"Folder loaded ({len(loaded)} images) — {folder} — "
            f"click any thumbnail to load it for analysis")
        self.thumbnail_strip.show()

        first_path, _ = loaded[0]
        img = cv2.imread(first_path)
        if img is not None:
            self.setup_image_for_analysis(img)

    def upload_video(self):
        self.stop_camera()
        self.is_video_file = True
        fp, _ = QFileDialog.getOpenFileName(
            self, "Open Video", "", "Video Files (*.mp4 *.avi *.mkv *.mov)")
        if fp:
            self.video_filepath = fp
            self.capture = cv2.VideoCapture(fp)
            ret, frame = self.capture.read()
            if ret:
                self.setup_image_for_analysis(frame)
                QMessageBox.information(
                    self, "Video loaded",
                    "Video paused on first frame.\n"
                    "Complete calibration and baseline, then press "
                    "'Start time series' to process.")

    def start_camera(self):
        self.is_video_file = False
        try:
            self.live_camera.start()
            if self.radio_static.isChecked():
                self.btn_capture.show()
            self.btn_camera.setText("Stop camera")
            self.btn_camera.clicked.disconnect()
            self.btn_camera.clicked.connect(self.stop_camera)
            self.timer.start(30)

            # Begin a fresh capture session: previous thumbnails are cleared,
            # the run_<timestamp> folder will be created on the first capture.
            self.capture_session.reset()
            self.thumbnail_strip.clear_thumbnails()
            self.thumbnail_strip.set_header(
                "Captured frames — press Space to capture, click a thumbnail to load")
            self.thumbnail_strip.show()
        except Exception as e:
            QMessageBox.critical(self, "Camera Error",
                                 f"Failed to connect:\n{str(e)}")

    def stop_camera(self):
        self.timer.stop()
        if self.worker is not None and self.worker.running:
            self.worker.stop()
            self.worker.wait()
            self.worker = None

        if self.capture is not None:
            self.capture.release()
            self.capture = None

        self.live_camera.stop()

        self.btn_capture.hide()
        self.btn_camera.setText("Start live camera")
        try:
            self.btn_camera.clicked.disconnect()
        except TypeError:
            pass
        self.btn_camera.clicked.connect(self.start_camera)

        # Keep the strip visible if frames were captured this session — the
        # user might still want to pick one. Hide only when truly empty.
        if not self.capture_session.has_frames:
            self.thumbnail_strip.hide()
        else:
            run_dir = self.capture_session.run_dir_str or ""
            self.thumbnail_strip.set_header(
                f"Captured frames ({self.capture_session.counter}) — "
                f"saved to {run_dir} — click one to analyze")

    def capture_frame(self):
        """Save the latest live-camera frame to the run folder and add a
        thumbnail. Does NOT stop the camera, so the user can keep capturing.
        Bound to the Space-bar shortcut and the Capture button."""

        # Guard: only act when the live camera is actually running. Reject
        # video playback, idle state, or active time-series collection.
        if self.is_video_file or not self.timer.isActive():
            return
        if self.worker is not None and self.worker.running:
            return
        if self.current_raw_image is None:
            return
        if not self.radio_static.isChecked():
            return

        try:
            path, stamp, idx = self.capture_session.save_frame(
                self.current_raw_image)
        except Exception as e:
            QMessageBox.warning(self, "Capture failed",
                                f"Could not save frame:\n{e}")
            return

        self.thumbnail_strip.add_thumbnail(
            self.current_raw_image, path, idx, stamp)
        self.thumbnail_strip.set_header(
            f"Captured frames ({idx}) — press Space for more, "
            f"click a thumbnail to load it for analysis")

    def load_captured_image(self, path):
        """Called when the user clicks a thumbnail. Stops the live camera
        (since analysis needs a fixed image) and pipes the saved frame into
        the standard analysis setup."""
        if not os.path.exists(path):
            QMessageBox.warning(self, "Missing file",
                                f"Captured image no longer exists:\n{path}")
            return
        img = cv2.imread(path, cv2.IMREAD_COLOR)
        if img is None:
            QMessageBox.warning(self, "Read error",
                                f"Could not read image:\n{path}")
            return

        # Camera off, but DO NOT clear the strip — user may want to pick
        # a different thumbnail next.
        if self.timer.isActive():
            self.timer.stop()
            if self.capture is not None:
                self.capture.release()
                self.capture = None
            self.live_camera.stop()
            self.btn_capture.hide()
            self.btn_camera.setText("Start live camera")
            try:
                self.btn_camera.clicked.disconnect()
            except TypeError:
                pass
            self.btn_camera.clicked.connect(self.start_camera)

        self.is_video_file = False
        self.setup_image_for_analysis(img)

    def update_frame(self):
        # 1. VIDEO PLAYBACK (Native Framerate)
        if self.is_video_file and self.capture is not None:
            ret, frame = self.capture.read()
            if not ret:
                self.timer.stop()
                if self.worker is not None:
                    self.worker.video_ended = True
                self.log_message("✓ Video playback finished. Finishing background processing...")
                return

            self.current_raw_image = frame
            self.display_image(frame)

            if self.worker is not None and self.worker.running:
                current_time = self.capture.get(cv2.CAP_PROP_POS_MSEC) / 1000.0
                frame_idx = int(self.capture.get(cv2.CAP_PROP_POS_FRAMES))

                if self.ts_interval_type == "Time (seconds)":
                    should_grab = (current_time - self.last_grab_time) >= self.ts_interval
                else:
                    should_grab = (frame_idx % max(1, int(self.ts_interval)) == 0)

                if should_grab:
                    self.worker.frame_queue.append((frame_idx, current_time, frame.copy()))
                    self.last_grab_time = current_time
                    self.log_message(f"► Extracted frame {frame_idx} at {current_time:.2f}s")

        # 2. LIVE CAMERA
        elif not self.is_video_file:
            ret, frame = self.live_camera.get_frame()
            if ret and frame is not None:
                self.current_raw_image = frame
                self.display_image(frame)

                if self.worker is not None and self.worker.running:
                    current_time = time.time() - self.ts_start_wall_time

                    if self.ts_interval_type == "Time (seconds)":
                        should_grab = (current_time - self.last_grab_time) >= self.ts_interval
                    else:
                        self.live_frame_counter += 1
                        should_grab = (self.live_frame_counter % max(1, int(self.ts_interval)) == 0)

                    if should_grab:
                        if len(self.worker.frame_queue) < 5:
                            self.worker.frame_queue.append((self.live_frame_counter, current_time, frame.copy()))
                            self.log_message(f"► Extracted live frame at {current_time:.2f}s")
                        self.last_grab_time = current_time

    # --- analysis hand-off --------------------------------------------
    def setup_image_for_analysis(self, img):
        self.clear_guide()
        self._clear_result_overlays()
        self._clear_baseline_overlay()
        self.current_raw_image = img
        self.image_label.set_image(img, auto_fit=True)

        self.btn_crop.setEnabled(True)
        self.btn_thresh.setEnabled(True)
        self.edges_df = extract_pendant_edges(img)
        if self.edges_df is None:
            return
        self.box_calib.setEnabled(True)
        self.lbl_calib_res.setText("Ready to calibrate.")
        self.box_base.setEnabled(False)
        self.box_analyze.setEnabled(False)
        self._clear_results_card()

    def clear_guide(self):
        if self.guide_item is not None:
            if self.guide_item.scene() == self.image_label.scene:
                self.image_label.scene.removeItem(self.guide_item)
            self.guide_item = None

    def run_baseline(self):
        self.clear_guide()
        mode = self.combo_base.currentText()
        if mode == "Auto":
            bly = attempt_auto_baseline(self.edges_df, self.width_px)
            if bly:
                self.baseline_y = bly
                self._set_base_label(f"Auto ✓   y = {bly}", success=True)
                self._paint_baseline(bly)
                self.box_analyze.setEnabled(True)
            else:
                self._set_base_label("Auto failed. Try manual.", success=False)
        else:
            self.click_mode = 'baseline'
            self.image_label.waiting_for_click = True
            self.lbl_base_res.setText("Click ONCE on the shoulder.")

    # --- mouse dispatch ------------------------------------------------
    def handle_mouse_move(self, x, y):
        if self.click_mode == 'calib' and len(self.calib_pts) == 1:
            if self.guide_item is None:
                self.guide_item = QGraphicsLineItem()
                self.guide_item.setPen(make_pixel_pen(Qt.GlobalColor.cyan))
                self.image_label.scene.addItem(self.guide_item)
            x1, y1 = self.calib_pts[0]
            self.guide_item.setLine(x1 + 0.5, y1 + 0.5, x + 0.5, y + 0.5)
        elif self.click_mode == 'baseline':
            if self.guide_item is None:
                self.guide_item = QGraphicsLineItem()
                self.guide_item.setPen(make_pixel_pen(Qt.GlobalColor.green))
                self.image_label.scene.addItem(self.guide_item)
            w = self.current_raw_image.shape[1]
            self.guide_item.setLine(0, y + 0.5, w, y + 0.5)

    def handle_image_click(self, x, y):
        if self.click_mode == 'calib':
            self.calib_pts.append((x, y))
            dot = QGraphicsRectItem(x, y, 1, 1)
            dot.setBrush(QBrush(Qt.GlobalColor.red))
            dot.setPen(QPen(Qt.GlobalColor.transparent))
            self.image_label.scene.addItem(dot)
            self.image_label.dynamic_items.append(dot)

            if len(self.calib_pts) == 2:
                self.image_label.clear_dynamic_drawings()
                self.image_label.waiting_for_click = False
                self.click_mode = None
                pixel_dist = np.hypot(self.calib_pts[0][0] - self.calib_pts[1][0],
                                      self.calib_pts[0][1] - self.calib_pts[1][1])
                if pixel_dist < 5:
                    self._set_calib_label("Line too short. Try again.",
                                          success=False)
                    return
                val, ok = QInputDialog.getDouble(
                    self, "Reference size",
                    f"Distance: {pixel_dist:.1f} px.\nEnter physical size (mm):",
                    self.needle_mm, decimals=4)
                if ok and val > 0:
                    self.pixel_to_m = (val / 1000.0) / pixel_dist
                    self.width_px = pixel_dist
                    self.needle_mm = val
                    self._set_calib_label(
                        f"Manual: {pixel_dist:.1f} px ≡ {val} mm",
                        success=True)
                    self.box_base.setEnabled(True)
                self.display_image(self.current_raw_image)

        elif self.click_mode == 'baseline':
            self.image_label.clear_dynamic_drawings()
            self.image_label.waiting_for_click = False
            self.click_mode = None
            self.baseline_y = y
            self._set_base_label(f"Manual ✓   y = {y}", success=True)
            self._paint_baseline(y)
            self.box_analyze.setEnabled(True)

    # =========================================================================
    # Analysis
    # =========================================================================
    def run_static_analysis(self):
        self.lbl_sigma_big.setText("…")
        self.lbl_sigma_unc.setText("Calculating…")
        self.lbl_qc_badge.setText("")
        self.lbl_meta.setText("")
        self.lbl_dsde.setText("")
        self.lbl_unc_breakdown.setText("")
        try:
            results = calculate_physics(
                self.edges_df, self.baseline_y, self.pixel_to_m,
                density_inner=self.density_inner,
                density_outer=self.density_outer,
                needle_tol_rel=self.needle_tol_rel,
                density_inner_tol_rel=self.rho_in_tol_rel,
                density_outer_tol_rel=self.rho_out_tol_rel)
            if not results.get('fit_success'):
                self.lbl_sigma_big.setText("—")
                self.lbl_sigma_unc.setText(
                    f"Analysis failed: {results.get('error', 'unknown')}")
                self.lbl_sigma_unc.setStyleSheet("color:#ff6a4d;")
                return
            results = compute_worthington(results, self.needle_mm / 1000.0)
            self.last_results = results

            self.display_image(self.current_raw_image)
            self._paint_baseline(self.baseline_y)
            self._draw_pendant_overlays(results)
            self._populate_results_card(results)
        except Exception as e:
            QMessageBox.critical(self, "Error", str(e))

    def toggle_time_series(self):
        if self.worker is None or not self.worker.running:
            if self.capture is None and self.live_camera.camera_type == "Unknown":
                QMessageBox.warning(self, "Warning",
                                    "Please start the camera or load a video first.")
                return

            self.time_data, self.ift_data, self.ift_err, self.qc_flags, self.vol_data = [], [], [], [], []
            self.processed_images_map = {}
            self.plot_line.setData([], [])
            self.plot_pts_pass.setData([], [])
            self.plot_pts_fail.setData([], [])
            self.err_item.setData(x=np.array([]), y=np.array([]),
                                  top=np.array([]), bottom=np.array([]))

            # Create Directories
            if self.is_video_file:
                v_path = Path(self.video_filepath)
                base_dir = v_path.parent / f"{v_path.stem}_timeseries"
                suffix = f"{self.ts_interval}_{'s' if self.ts_interval_type.startswith('Time') else 'f'}"
            else:
                base_dir = Path.cwd() / "live_timeseries"
                suffix = f"{self.ts_interval}_{'s' if self.ts_interval_type.startswith('Time') else 'f'}"

            extract_dir = base_dir / f"{suffix}_raw"
            process_dir = base_dir / f"{suffix}_processed"
            os.makedirs(extract_dir, exist_ok=True)
            os.makedirs(process_dir, exist_ok=True)
            csv_path = base_dir / f"{suffix}_results.csv"

            self.log_list.clear()
            self.log_message(f"Project initialized at: {base_dir.name}")

            self.worker = AnalysisWorker(
                str(extract_dir), str(process_dir), str(csv_path),
                self.pixel_to_m, self.baseline_y,
                self.density_inner, self.density_outer,
                self.needle_tol_rel, self.rho_in_tol_rel, self.rho_out_tol_rel,
                self.needle_mm / 1000.0)

            self.worker.result_ready.connect(self.update_graph)
            self.worker.log_message.connect(self.log_message)
            self.worker.finished_processing.connect(self.timeseries_finished)
            self.worker.start()

            if self.is_video_file:
                self.capture.set(cv2.CAP_PROP_POS_FRAMES, 0)
                fps = self.capture.get(cv2.CAP_PROP_FPS)
                delay = int(1000 / fps) if fps > 0 else 30
                self.timer.start(delay)
            else:
                self.last_grab_time = -999.0
                self.ts_start_wall_time = time.time()
                self.live_frame_counter = 0

            self.btn_analyze_time.setText("■  Stop time series")
            self.btn_analyze_time.setStyleSheet(BTN_DANGER)
            self.box_calib.setEnabled(False)
            self.box_base.setEnabled(False)
        else:
            self.worker.stop()
            self.timer.stop()

    def update_graph(self, timestamp, results, frame_idx, proc_path):
        self.processed_images_map[timestamp] = proc_path

        ift = results.get('ift_mNm', -1)
        vol = results.get('volume_ul', 0.0)

        if ift > 0:
            dift = results.get('ift_uncertainty_mNm', 0.0)
            qc = results.get('qc_pass', True)

            self.time_data.append(timestamp)
            self.ift_data.append(ift)
            self.ift_err.append(dift)
            self.qc_flags.append(qc)
            self.vol_data.append(vol)

            x = np.array(self.time_data); y = np.array(self.ift_data)
            e = np.array(self.ift_err)
            flags = np.array(self.qc_flags, dtype=bool)

            # Attach custom dict data to each point so hover tooltip can read it
            pass_data = [{'t': t, 'ift': i, 'vol': v} for t, i, v, f in zip(self.time_data, self.ift_data, self.vol_data, self.qc_flags) if f]
            fail_data = [{'t': t, 'ift': i, 'vol': v} for t, i, v, f in zip(self.time_data, self.ift_data, self.vol_data, self.qc_flags) if not f]

            self.plot_line.setData(x, y)
            self.plot_pts_pass.setData(x[flags], y[flags], data=pass_data)
            self.plot_pts_fail.setData(x[~flags], y[~flags], data=fail_data)
            self.err_item.setData(x=x, y=y, top=e, bottom=e)

        self.log_message(f"★ Processed frame {frame_idx} | IFT: {ift:.2f} mN/m")

    def timeseries_finished(self):
        if self.worker is not None:
            self.worker.stop()
            self.worker.wait()
            self.worker = None

        self.btn_analyze_time.setText("▶  Start time series")
        self.btn_analyze_time.setStyleSheet(BTN_SUCCESS)
        self.box_calib.setEnabled(True)
        self.box_base.setEnabled(True)
        self.log_message("✓ Batch processing fully complete. Click graph to review.")
        QMessageBox.information(self, "Done", "Video batch processing complete.\nResults & images saved to project folder.")

    # ------------------------------------------------------------------
    # Batch processing of spacebar captures
    # ------------------------------------------------------------------
    def batch_compute_captured(self):
        """Run the standard pendant analysis on every captured frame and
        write a CSV in the run_<timestamp> folder."""
        if not self.capture_session.has_frames:
            return
        if self.pixel_to_m is None or self.baseline_y is None:
            QMessageBox.warning(
                self, "Setup incomplete",
                "Set calibration (Step 1) and baseline (Step 2) before "
                "running batch analysis.")
            return
        if self.worker is not None and self.worker.running:
            QMessageBox.information(
                self, "Busy", "A time-series run is already in progress.")
            return

        run_dir = Path(self.capture_session.run_dir_str)
        process_dir = run_dir / "batch_processed"
        process_dir.mkdir(parents=True, exist_ok=True)
        csv_path = run_dir / "batch_results.csv"

        d_needle_m = (self.needle_mm / 1000.0) if self.needle_mm else 0.0

        self.worker = AnalysisWorker(
            None,                             # no extract_dir → don't re-save raws
            str(process_dir), str(csv_path),
            self.pixel_to_m, self.baseline_y,
            self.density_inner, self.density_outer,
            self.needle_tol_rel, self.rho_in_tol_rel, self.rho_out_tol_rel,
            d_needle_m)

        for idx, (path, _ts_str) in enumerate(self.capture_session.frames):
            img = cv2.imread(path)
            if img is None:
                continue
            self.worker.frame_queue.append((idx, float(idx), img))
        self.worker.video_ended = True

        total = len(self.capture_session.frames)
        progress = QProgressDialog(
            "Analyzing captured frames…", "Cancel", 0, total, self)
        progress.setWindowTitle("Batch analysis")
        progress.setMinimumDuration(0)
        progress.setValue(0)

        self.log_list.show()
        self.log_message(f"Batch analysis → {csv_path}")

        def _on_result(t, r, idx, p):
            progress.setValue(progress.value() + 1)
            sigma = r.get('ift_mNm', float('nan'))
            vol = r.get('volume_uL', float('nan'))
            self.log_message(
                f"★ frame {idx:04d} | σ = {sigma:.2f} mN/m  V = {vol:.3f} µL")

        def _on_done():
            progress.setValue(total)
            self.worker = None
            QMessageBox.information(
                self, "Batch done",
                f"Processed {total} frame(s).\nCSV: {csv_path}\n"
                f"Processed images: {process_dir}")

        self.worker.result_ready.connect(_on_result)
        self.worker.log_message.connect(self.log_message)
        self.worker.finished_processing.connect(_on_done)
        progress.canceled.connect(self.worker.stop)
        self.worker.start()


    # =========================================================================
    # Results card plumbing
    # =========================================================================
    def _populate_results_card(self, r):
        sigma = r.get('ift_mNm', 0)
        dsig  = r.get('ift_uncertainty_mNm')
        self.lbl_sigma_big.setText(f"σ  =  {sigma:0.2f}  mN/m")
        if dsig is not None:
            rel = r.get('ift_rel_uncertainty', 0) * 100
            self.lbl_sigma_unc.setText(f"±  {dsig:0.2f}  mN/m   ({rel:+.2f} %)")
            self.lbl_sigma_unc.setStyleSheet("color:#aab4d0;")

        qc_pass = r.get('qc_pass', True)
        if qc_pass:
            self.lbl_qc_badge.setText("✓  QC  PASS")
            self.lbl_qc_badge.setStyleSheet(
                "color:#4fd07b; font-weight:700;")
        else:
            fails = [name for name, ok, _ in r.get('qc_checks', []) if not ok]
            self.lbl_qc_badge.setText("⚠  QC  ISSUES — "
                                      + ", ".join(fails[:3])
                                      + ("…" if len(fails) > 3 else ""))
            self.lbl_qc_badge.setStyleSheet(
                "color:#ff9f5a; font-weight:700;")

        Wo = r.get('Wo')
        meta = (f"β   =  {r.get('beta',0):.4f}\n"
                f"R₀  =  {r.get('R0_mm',0):.4f} mm\n"
                f"V    =  {r.get('volume_ul',0):.2f} µL\n"
                f"RMSE =  {r.get('rmse_px', 0):.2f} px")
        if Wo is not None:
            meta += f"\nWo   =  {Wo:.3f}"
        self.lbl_meta.setText(meta)

        sigma_dsde = r.get('ift_dsde_mNm')
        if sigma_dsde is not None:
            delta = sigma_dsde - sigma
            self.lbl_dsde.setText(
                f"DS/DE cross-check:  "
                f"{sigma_dsde:0.2f} mN/m  (Δ = {delta:+.2f})")

        u = r.get('uncertainty')
        if u is not None:
            self.lbl_unc_breakdown.setText(
                "Uncertainty budget  (mN/m)\n"
                f"  R₀ fit statistic      ±{u.get('c_R0_fit',0):7.3f}\n"
                f"  Needle OD tolerance   ±{u.get('c_R0_calib',0):7.3f}\n"
                f"  β  fit statistic      ±{u.get('c_beta',0):7.3f}\n"
                f"  Density tolerance     ±{u.get('c_rho',0):7.3f}")

    def _clear_results_card(self):
        self.lbl_sigma_big.setText("—")
        self.lbl_sigma_unc.setText("")
        self.lbl_qc_badge.setText("")
        self.lbl_meta.setText("")
        self.lbl_dsde.setText("")
        self.lbl_unc_breakdown.setText("")

    def _set_calib_label(self, text, success=True):
        self.lbl_calib_res.setText(text)
        self.lbl_calib_res.setStyleSheet(
            "color:#4fd07b; font-weight:600;" if success
            else "color:#ff6a4d; font-weight:600;")

    def _set_base_label(self, text, success=True):
        self.lbl_base_res.setText(text)
        self.lbl_base_res.setStyleSheet(
            "color:#4fd07b; font-weight:600;" if success
            else "color:#ff6a4d; font-weight:600;")

    def display_image(self, img):
        self.image_label.set_image(img, auto_fit=False)

    def closeEvent(self, event):
        self.stop_camera()
        if self.worker is not None:
            self.worker.stop(); self.worker.wait()
        event.accept()