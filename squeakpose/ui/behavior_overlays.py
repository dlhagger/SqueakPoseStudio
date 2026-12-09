"""Read-only inference graphics for the behavior-labeling video scene."""

import math

from PyQt6.QtCore import Qt
from PyQt6.QtGui import QBrush, QColor, QPainterPath, QPen


def draw_overlays(scene, overlays, layer):
    items = []
    for overlay in overlays:
        color = QColor("#43d9b0" if layer == "segmentation" else "#ffcf66")
        pen = QPen(color, 2)
        pen.setCosmetic(True)
        if len(overlay.mask_polygon) >= 3:
            path = QPainterPath()
            path.moveTo(*overlay.mask_polygon[0])
            for point in overlay.mask_polygon[1:]:
                path.lineTo(*point)
            path.closeSubpath()
            fill = QColor(color)
            fill.setAlpha(55)
            item = scene.addPath(path, pen, QBrush(fill))
            item.setZValue(2)
            items.append(item)
        if len(overlay.bbox) == 4:
            x1, y1, x2, y2 = overlay.bbox
            if x2 > x1 and y2 > y1:
                item = scene.addRect(x1, y1, x2 - x1, y2 - y1, pen)
                item.setZValue(3)
                items.append(item)
                track = overlay.animal_id.removeprefix("animal_")
                label = scene.addSimpleText(
                    f"{'Pose' if layer == 'keypoints' else 'Seg'} track {track}"
                )
                label.setBrush(QBrush(color))
                label.setFlag(label.GraphicsItemFlag.ItemIgnoresTransformations)
                label.setPos(x1, y1 if layer == "keypoints" else y2)
                label.setZValue(5)
                items.append(label)
        for name, x, y, confidence in overlay.keypoints:
            if not math.isfinite(confidence) or confidence <= 0 or (x == 0 and y == 0):
                continue
            dot_color = QColor("#ff667d" if confidence >= 0.5 else "#ffcf66")
            dot_pen = QPen(dot_color, 1)
            dot_pen.setCosmetic(True)
            dot = scene.addEllipse(-3, -3, 6, 6, dot_pen, QBrush(dot_color))
            dot.setFlag(dot.GraphicsItemFlag.ItemIgnoresTransformations)
            dot.setPos(x, y)
            dot.setZValue(6)
            label = scene.addSimpleText(name)
            label.setBrush(QBrush(dot_color))
            label.setFlag(label.GraphicsItemFlag.ItemIgnoresTransformations)
            label.setPos(x, y)
            label.setZValue(7)
            items.extend((dot, label))
    for item in items:
        item.setAcceptedMouseButtons(Qt.MouseButton.NoButton)
    return items
