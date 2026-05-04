"""
gui.captured_strip
==================

Horizontal scrollable strip of captured-frame thumbnails. Each thumbnail
emits the on-disk path of its source frame when clicked, so the host
window can load it for analysis.
"""

import cv2
from PyQt6.QtCore import Qt, pyqtSignal
from PyQt6.QtGui import QImage, QPixmap, QIcon
from PyQt6.QtWidgets import (QScrollArea, QWidget, QHBoxLayout, QPushButton,
                             QFrame, QLabel, QVBoxLayout, QSizePolicy)


_THUMB_HEIGHT = 84  # px


_STRIP_STYLE = """
QScrollArea#capStrip {
    background-color: #161826;
    border: 1px solid #343852;
    border-radius: 6px;
}
QPushButton#capThumb {
    background-color: #1b1d2a;
    border: 1px solid #343852;
    border-radius: 4px;
    padding: 2px;
}
QPushButton#capThumb:hover {
    border: 1px solid #5a85e2;
}
QPushButton#capThumb:checked {
    border: 2px solid #4fd07b;
}
QLabel#capPlaceholder {
    color: #6a7090;
    font-style: italic;
    padding: 6px;
}
QLabel#capHeader {
    color: #9ec4ff;
    font-weight: 600;
    font-size: 9pt;
}
"""


class CapturedThumbnailStrip(QWidget):
    """A header line + horizontal strip of clickable thumbnails."""

    thumbnail_clicked = pyqtSignal(str)   # emits absolute image path

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setStyleSheet(_STRIP_STYLE)
        self.setFixedHeight(_THUMB_HEIGHT + 38)

        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(2)

        self.header = QLabel("Captured frames — click one to load for analysis")
        self.header.setObjectName("capHeader")
        outer.addWidget(self.header)

        self.scroll = QScrollArea()
        self.scroll.setObjectName("capStrip")
        self.scroll.setWidgetResizable(True)
        self.scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAsNeeded)
        self.scroll.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.scroll.setFrameShape(QFrame.Shape.NoFrame)

        self.host = QWidget()
        self.host.setStyleSheet("background-color: #161826;")
        self.row = QHBoxLayout(self.host)
        self.row.setContentsMargins(6, 4, 6, 4)
        self.row.setSpacing(6)

        self.placeholder = QLabel("(no frames captured yet — press Space while live)")
        self.placeholder.setObjectName("capPlaceholder")
        self.row.addWidget(self.placeholder)
        self.row.addStretch(1)

        self.scroll.setWidget(self.host)
        outer.addWidget(self.scroll)

        self._buttons = []   # list of QPushButton

    # ------------------------------------------------------------------
    def add_thumbnail(self, frame_bgr, path, index, timestamp_str):
        """Append one thumbnail tile."""
        if self.placeholder is not None:
            self.placeholder.setParent(None)
            self.placeholder.deleteLater()
            self.placeholder = None

        h, w = frame_bgr.shape[:2]
        thumb_h = _THUMB_HEIGHT
        thumb_w = max(40, int(round(w * thumb_h / max(1, h))))
        thumb = cv2.resize(frame_bgr, (thumb_w, thumb_h),
                           interpolation=cv2.INTER_AREA)
        rgb = cv2.cvtColor(thumb, cv2.COLOR_BGR2RGB)
        qimg = QImage(rgb.data, thumb_w, thumb_h, thumb_w * 3,
                      QImage.Format.Format_RGB888).copy()
        pixmap = QPixmap.fromImage(qimg)

        btn = QPushButton()
        btn.setObjectName("capThumb")
        btn.setIcon(QIcon(pixmap))
        btn.setIconSize(pixmap.size())
        btn.setFixedSize(thumb_w + 8, thumb_h + 22)
        btn.setCheckable(True)
        btn.setText(f"#{index:04d}")
        btn.setStyleSheet(
            btn.styleSheet() +
            "QPushButton#capThumb{text-align:bottom; color:#aab4d0; "
            "font-size:8pt;}")
        btn.setToolTip(f"Frame #{index:04d}\nCaptured: {timestamp_str}\n{path}")
        btn.clicked.connect(lambda _checked=False, p=path, b=btn: self._emit(p, b))

        # insert just before the trailing stretch
        self.row.insertWidget(self.row.count() - 1, btn)
        self._buttons.append(btn)

        # auto-scroll to the newest
        bar = self.scroll.horizontalScrollBar()
        bar.setValue(bar.maximum())

    def _emit(self, path, btn):
        for b in self._buttons:
            b.setChecked(b is btn)
        self.thumbnail_clicked.emit(path)

    # ------------------------------------------------------------------
    def clear_thumbnails(self):
        for b in self._buttons:
            b.setParent(None)
            b.deleteLater()
        self._buttons.clear()
        if self.placeholder is None:
            self.placeholder = QLabel(
                "(no frames captured yet — press Space while live)")
            self.placeholder.setObjectName("capPlaceholder")
            self.row.insertWidget(0, self.placeholder)

    def set_header(self, text):
        self.header.setText(text)

    @property
    def count(self):
        return len(self._buttons)
