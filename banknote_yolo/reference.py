"""Locate Iranian note designs by matching printed detail to full-note scans."""
import json
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
CATALOG = ROOT / 'data/public_banknotes/references'


@dataclass
class Reference:
    name: str
    points: np.ndarray
    corners: np.ndarray


def _features(sift, gray):
    keys, descriptors = sift.detectAndCompute(gray, None)
    if descriptors is None:
        return None, None
    # RootSIFT reduces the influence of a few high-contrast gradients.
    descriptors /= np.maximum(descriptors.sum(axis=1, keepdims=True), 1e-8)
    return np.float32([k.pt for k in keys]), np.sqrt(descriptors)


def resize_gray(gray, limit):
    scale = min(1, limit / max(gray.shape))
    if scale == 1:
        return gray
    size = tuple(max(1, round(d * scale)) for d in gray.shape[::-1])
    return cv2.resize(gray, size, interpolation=cv2.INTER_AREA)


def _corners(width, height):
    return np.float32([[0, 0], [width, 0], [width, height], [0, height]])


def _project(ref, source, target, frame_shape):
    # Allow a few pixels of local deviation on creased or worn notes.
    tolerance = max(3.0, .007 * max(frame_shape))
    transform, mask = cv2.findHomography(source, target, cv2.USAC_MAGSAC, tolerance)
    if transform is None or mask is None:
        return None
    inliers = mask.ravel().astype(bool)
    points = source[inliers]
    count = len(np.unique(points.round(), axis=0))
    if count < 12:
        return None
    # A shared portrait or emblem alone cannot establish the denomination.
    fraction = points / ref.corners[2]
    coverage = cv2.contourArea(cv2.convexHull(fraction))
    if coverage < .09 or (np.ptp(fraction, axis=0) < [.38, .30]).any():
        return None
    poly = cv2.perspectiveTransform(ref.corners[None], transform)[0]
    if not np.isfinite(poly).all() or not cv2.isContourConvex(poly):
        return None
    lengths = np.linalg.norm(poly - np.roll(poly, 1, axis=0), axis=1)
    if min(lengths) < 15 or max(lengths / np.roll(lengths, 2)) > 3:
        return None
    h, w = frame_shape
    area = cv2.contourArea(poly, oriented=True)
    if not 350 < area < 6 * w * h:
        return None
    visible_area, visible = cv2.intersectConvexConvex(poly, _corners(w, h))
    if visible is None or visible_area < max(350, .18 * area):
        return None
    # Report a match strength for the UI threshold. It is not a probability.
    strength = min(.99, .5 + .28 * min(count / 45, 1) + .21 * min(coverage / .45, 1))
    return visible.reshape(-1, 2), poly, count, strength


def polygon_overlap(a, b):
    """Intersection over union of two convex visible note outlines."""
    a, b = np.float32(a), np.float32(b)
    common, _ = cv2.intersectConvexConvex(a, b)
    union = cv2.contourArea(a) + cv2.contourArea(b) - common
    return common / union if union > 0 else 0


def outline(item):
    if 'polygon' in item:
        return item['polygon']
    x1, y1, x2, y2 = item['xyxy']
    return [[x1, y1], [x2, y1], [x2, y2], [x1, y2]]


def box_iou(a, b):
    left, top = max(a[0], b[0]), max(a[1], b[1])
    right, bottom = min(a[2], b[2]), min(a[3], b[3])
    common = max(0, right - left) * max(0, bottom - top)
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - common
    return common / union if union > 0 else 0


def select_matches(candidates, model_boxes):
    """Resolve multiple fits to the same physical note, including shared portraits."""
    def rank(entry):
        count, item = entry
        return item.get('appearance') == item['class_name'], count

    remaining = sorted(candidates, key=rank, reverse=True)
    kept = []
    while remaining:
        count, best = remaining[0]
        distinct = []
        contenders = {best['class_name']: best}
        for other_count, other in remaining[1:]:
            best_verified = best.get('appearance') == best['class_name']
            other_verified = other.get('appearance') == other['class_name']
            overlap = polygon_overlap(best['polygon'], other['polygon'])
            if overlap < (.45 if best_verified and not other_verified else .60):
                distinct.append((other_count, other))
            elif best_verified == other_verified and count < 1.3 * other_count:
                contenders.setdefault(other['class_name'], other)
        if len(contenders) == 1:
            kept.append(best)
        else:
            # Require an independent model vote at the same location when two
            # designs fit nearly equally well. Conflicting votes stay unknown.
            votes = {d['class_name'] for d in model_boxes if box_iou(best['xyxy'], d['xyxy']) >= .5}
            if len(votes) == 1 and votes <= contenders.keys():
                kept.append(contenders[votes.pop()])
        remaining = distinct
    return kept


class ReferenceMatcher:
    def __init__(self, names):
        self.sift = cv2.SIFT_create(nfeatures=3200)
        self.indices = []
        self.names = set()
        self.class_ids = {name: idx for idx, name in names.items()}
        if not names:
            return
        paths = []
        for path in sorted((ROOT / 'data/banknotes/source/train').glob('[0-9]*_*.jpg')):
            amount = path.stem.split('_')[0]
            if not amount.isdecimal():
                continue
            value = int(amount)
            name = f'iran_cheque_{value}' if value == 500000 else f'rial_{value}'
            paths.append((name, path))
        paths.extend(('iran_cheque_1000000', path) for path in
                     sorted((ROOT / 'data/multicurrency/source/iran_million').glob('*.jpg')))
        self._add_index(paths, self.sift)
        manifest = CATALOG / 'manifest.json'
        if manifest.is_file():
            records = json.loads(manifest.read_text())['references']
            extra_names = sorted({r['class'] for r in records} - self.class_ids.keys())
            for idx, name in enumerate(extra_names, start=max(names) + 1):
                self.class_ids[name] = idx
            # Keep the existing scans in their own index. Nearly identical prints
            # from another collection would otherwise defeat the two-neighbor test.
            self._add_index([(r['class'], CATALOG / r['file']) for r in records
                             if (CATALOG / r['file']).is_file()],
                            cv2.SIFT_create(nfeatures=1300))

    def _add_index(self, paths, sift):
        matcher = cv2.FlannBasedMatcher(dict(algorithm=1, trees=4), dict(checks=48))
        refs = []
        for name, path in paths:
            if name not in self.class_ids:
                continue
            gray = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
            if gray is None:
                continue
            gray = resize_gray(gray, 600)
            points, descriptors = _features(sift, gray)
            if points is not None and len(points) >= 12:
                refs.append(Reference(name, points, _corners(*gray.shape[::-1])))
                matcher.add([descriptors])
        if refs:
            matcher.train()
            self.indices.append((matcher, refs))
            self.names.update(ref.name for ref in refs)

    def detect(self, frame, model_boxes=(), appearance=None):
        if not self.indices:
            return []
        gray = resize_gray(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), 960)
        points, descriptors = _features(self.sift, gray)
        if points is None or len(points) < 12:
            return []
        candidates = []
        for matcher, refs in self.indices:
            groups = [[] for _ in refs]
            for pair in matcher.knnMatch(descriptors, k=2):
                if len(pair) == 2 and pair[0].distance < .82 * pair[1].distance:
                    match = pair[0]
                    groups[match.imgIdx].append((match.trainIdx, match.queryIdx))
            candidates.extend(self._locate(refs, groups, points, gray, frame))
        if appearance is not None:
            for _, item in candidates:
                item['appearance'] = appearance.identify_outline(frame, item)
        return select_matches(candidates, model_boxes)

    def _locate(self, refs, groups, points, gray, frame):
        scale = np.float32(frame.shape[1::-1]) / gray.shape[::-1]
        candidates = []
        for ref, group in zip(refs, groups):
            if len(group) < 12:
                continue
            train, query = np.asarray(group).T
            source, target = ref.points[train], points[query]
            # Each scene keypoint votes for a reference, so distinct copies
            # can be recovered by removing matches inside each located note.
            while len(source) >= 12:
                hit = _project(ref, source, target, gray.shape)
                if hit is None:
                    break
                polygon, corners, count, strength = hit
                vertices = (polygon * scale).round(2)
                candidates.append((count, {
                    'class_id': self.class_ids[ref.name], 'class_name': ref.name,
                    'confidence': round(strength, 4), 'method': 'reference',
                    'polygon': vertices.tolist(), 'reference_corners': (corners * scale).round(2).tolist(),
                    'xyxy': np.concatenate((vertices.min(0), vertices.max(0))).tolist(),
                }))
                outside = np.array([cv2.pointPolygonTest(polygon, tuple(pt), False) < 0 for pt in target])
                if outside.all():
                    break
                source, target = source[outside], target[outside]
        return candidates
