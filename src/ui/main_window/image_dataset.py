"""Bounded, self-contained image dataset encoding and decoding."""
import base64
import binascii
from pathlib import Path
from PySide6.QtCore import QByteArray, QBuffer, QIODevice
from PySide6.QtGui import QImageReader, QPixmap

IMAGE_ID = 'image'
MAX_BYTES = 4 * 1024 * 1024
MAX_DIMENSION = 2048
MAX_PIXELS = 4 * 1024 * 1024


def decode_image(data):
    if not isinstance(data, str) or len(data) > 4 * ((MAX_BYTES + 2) // 3):
        raise ValueError('Image data is missing or too large')
    try:
        raw = base64.b64decode(data, validate=True)
    except (ValueError, binascii.Error) as error:
        raise ValueError('Invalid image data') from error
    if not raw or len(raw) > MAX_BYTES:
        raise ValueError('Image must be no larger than 4 MiB')
    buffer = QBuffer()
    buffer.setData(QByteArray(raw))
    buffer.open(QIODevice.OpenModeFlag.ReadOnly)
    reader = QImageReader(buffer)
    size = reader.size()
    if (not size.isValid() or size.width() > MAX_DIMENSION or size.height() > MAX_DIMENSION
            or size.width() * size.height() > MAX_PIXELS):
        raise ValueError('Invalid image or image dimensions exceed the limit')
    image = reader.read()
    if image.isNull():
        raise ValueError('The image could not be decoded')
    return image


def load_image(path):
    path = Path(path)
    if path.stat().st_size > MAX_BYTES:
        raise ValueError('Image must be no larger than 4 MiB')
    data = base64.b64encode(path.read_bytes()).decode('ascii')
    image = decode_image(data)
    return {'data': data, 'width': image.width(), 'height': image.height()}


def image_pixmap(parameters):
    return QPixmap.fromImage(decode_image(parameters.get('data')))
