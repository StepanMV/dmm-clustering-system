from io import BytesIO
import numpy as np
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from PySide6.QtGui import QPixmap

PREVIEW_SAMPLE_LIMIT = 2000
# Fixed categorical order, also useful when a subset of integer labels is shown.
PALETTE = ('#257de0', '#f47230', '#00b894', '#a43db8', '#bf4d65',
           '#69891e', '#a65d16', '#397c83', '#7957ba', '#ba6b86')
OTHER_COLOR = '#666666'


def render_generation_preview(result, figure=None, *, thumbnail=False):
    points = result.points
    if not len(points) or points.shape[1] < 1 or not np.isfinite(points).all():
        raise ValueError('Для предпросмотра нужен непустой набор точек с конечными координатами')
    if any(not np.isfinite(guide).all() for guide in result.guides):
        raise ValueError('Для предпросмотра нужны направляющие с конечными координатами')
    figure = figure or Figure(figsize=(5, 5), dpi=110)
    figure.clear()
    is_3d = points.shape[1] >= 3
    axes = figure.add_subplot(111, projection='3d' if is_3d else None)
    labels = result.labels
    groups = [None] if labels is None else np.unique(labels).tolist()
    for index, label in enumerate(groups):
        mask = np.ones(len(points), dtype=bool) if label is None else labels == label
        color_index = int(label) if isinstance(label, (int, np.integer)) and label >= 0 else index
        color = (OTHER_COLOR if label == -1 else
                 PALETTE[color_index] if color_index < len(PALETTE) else OTHER_COLOR)
        coords = points[mask]
        args = (coords[:, 0], coords[:, 1], coords[:, 2]) if is_3d else (coords[:, 0], coords[:, 1] if points.shape[1] > 1 else np.zeros(len(coords)))
        axes.scatter(*args, s=8 if not thumbnail else 12, alpha=.75, color=color, marker='x' if label == -1 else 'o', linewidths=.6 if label == -1 else 0, **({'depthshade': False} if is_3d else {}))
    for index, guide in enumerate(result.guides):
        guide_labels = getattr(result, 'guide_labels', ())
        index = guide_labels[index] if index < len(guide_labels) else index
        if is_3d:
            axes.plot(guide[:, 0], guide[:, 1], guide[:, 2], color=(PALETTE[index] if index < len(PALETTE) else OTHER_COLOR), linewidth=1.1, alpha=.8)
        else:
            axes.plot(guide[:, 0], guide[:, 1] if guide.shape[1] > 1 else np.zeros(len(guide)), color=(PALETTE[index] if index < len(PALETTE) else OTHER_COLOR), linewidth=1.1)
    if is_3d:
        axes.view_init(elev=22, azim=-58)
        ranges = np.ptp(points[:, :3], axis=0)
        axes.set_box_aspect(np.maximum(ranges, 1e-6), zoom=1.0 if thumbnail else 0.8)
    else:
        axes.set_aspect('equal', adjustable='box')
    if thumbnail:
        axes.set_axis_off()
        figure.subplots_adjust(left=0, right=1, top=1, bottom=0)
    else:
        axes.set_xlabel('X')
        axes.set_ylabel('Y')
        if is_3d:
            axes.set_zlabel('Z')
            figure.subplots_adjust(left=.02, right=.94, bottom=.02, top=.98)
        else:
            figure.subplots_adjust(left=.17, right=.83, bottom=.17, top=.83)
    return axes


def render_thumbnail(result):
    figure = Figure(figsize=(3, 3), dpi=100)
    FigureCanvasAgg(figure)
    render_generation_preview(result, figure, thumbnail=True)
    data = BytesIO()
    figure.savefig(data, format='png', dpi=100)
    pixmap = QPixmap()
    if not pixmap.loadFromData(data.getvalue(), 'PNG'):
        raise ValueError('Не удалось отобразить предпросмотр')
    return pixmap
