"""Whole-note appearance check using labeled photos and catalog views."""
from pathlib import Path

import cv2
import numpy as np

GALLERY = Path(__file__).resolve().parents[1] / 'data/public_banknotes/appearance.npz'
SIZE = (96, 48)
# A nine-bin gradient histogram for each 8 by 8 cell.
_Y, _X = np.indices(SIZE[::-1])
CELL_OFFSETS = ((_Y // 8) * (SIZE[0] // 8) + _X // 8) * 9


def _unit(x):
    return x / max(float(np.linalg.norm(x)), 1e-5)


def features(image):
    if image.shape[0] > image.shape[1]:
        image = cv2.rotate(image, cv2.ROTATE_90_CLOCKWISE)
    small = cv2.resize(image, SIZE, interpolation=cv2.INTER_AREA)
    lab = cv2.cvtColor(small, cv2.COLOR_BGR2LAB)
    light = lab[:, :, 0]
    dx = cv2.Sobel(light, cv2.CV_32F, 1, 0, ksize=3)
    dy = cv2.Sobel(light, cv2.CV_32F, 0, 1, ksize=3)
    mag, angle = cv2.cartToPolar(dx, dy, angleInDegrees=True)
    bins = (angle % 180 / 20).astype(np.int32) % 9
    hist = np.bincount((CELL_OFFSETS + bins).ravel(), weights=mag.ravel(),
                       minlength=12*6*9).reshape(-1, 9)
    shape = (hist / np.maximum(1, np.linalg.norm(hist, axis=1, keepdims=True))).ravel()
    cells = cv2.resize(lab, (12, 6), interpolation=cv2.INTER_AREA).astype(np.float32)
    cells -= cells.mean(axis=(0, 1))
    return np.concatenate((_unit(shape - shape.mean()) * np.sqrt(.55),
                           _unit(cells[:, :, 0].ravel()) * np.sqrt(.35),
                           _unit(cells[:, :, 1:].ravel()) * np.sqrt(.10))).astype(np.float32)


class AppearanceGallery:
    def __init__(self, path=GALLERY):
        self.names = set()
        if path.is_file():
            with np.load(path, allow_pickle=False) as data:
                self.vectors = data['features'].astype(np.float32)
                self.labels = data['classes']
            self.names = set(self.labels.tolist())

    def identify(self, image):
        if not self.names or image.size == 0:
            return None
        scores = np.einsum('ij,j->i', self.vectors, features(image))
        best_index = int(scores.argmax())
        name = str(self.labels[best_index])
        best = scores[best_index]
        runner_up = scores[self.labels != name].max(initial=-1)
        margin = .025 if best >= .86 else .065
        return name if best >= .60 and best > runner_up + margin else None

    def identify_outline(self, frame, hit):
        corners = np.float32(hit['reference_corners'])
        w, h = SIZE
        dst = np.float32([[0, 0], [w-1, 0], [w-1, h-1], [0, h-1]])
        matrix = cv2.getPerspectiveTransform(corners, dst)
        patch = cv2.warpPerspective(frame, matrix, SIZE, borderMode=cv2.BORDER_REPLICATE)
        return self.identify(patch)
