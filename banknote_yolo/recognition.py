"""Combine model detections and geometrically verified banknote designs."""
import cv2
import numpy as np

from .appearance import AppearanceGallery
from .cheque_verify import ChequeVerifier
from .reference import ReferenceMatcher, box_iou, outline, polygon_overlap, resize_gray
from .reliability import filter_detections


def _edge_outline(frame, item):
    """Find a note-sized four-sided contour close to a model box, if visible."""
    h, w = frame.shape[:2]
    x1, y1, x2, y2 = item['xyxy']
    dx, dy = (x2 - x1) * .15, (y2 - y1) * .15
    left, top = max(0, int(x1 - dx)), max(0, int(y1 - dy))
    crop = frame[top:min(h, int(y2 + dy) + 1), left:min(w, int(x2 + dx) + 1)]
    if min(crop.shape[:2]) < 12:
        return
    gray = resize_gray(cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY), 600)
    scale = np.float32(crop.shape[1::-1]) / gray.shape[::-1]
    edges = cv2.Canny(cv2.GaussianBlur(gray, (5, 5), 0), 28, 85)
    edges = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    contours, _ = cv2.findContours(edges, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    best_score = .65
    best = None
    for contour in contours:
        if cv2.contourArea(contour) < .18 * gray.size:
            continue
        quad = cv2.approxPolyDP(contour, .022 * cv2.arcLength(contour, True), True)
        if len(quad) != 4 or not cv2.isContourConvex(quad):
            continue
        polygon = (quad.reshape(4, 2) * scale + [left, top]).astype(np.float32)
        sides = np.linalg.norm(polygon - np.roll(polygon, 1, axis=0), axis=1)
        short, long = sorted((sides[0] + sides[2], sides[1] + sides[3]))
        if short < 1 or not 1.15 < long / short < 3.7:
            continue
        box = [*polygon.min(0), *polygon.max(0)]
        score = box_iou(box, item['xyxy'])
        if score > best_score:
            best_score, best = score, polygon
    if best is not None:
        item['polygon'] = best.round(2).tolist()
        item['xyxy'] = np.concatenate((best.min(0), best.max(0))).round(2).tolist()


class BanknoteRecognition:
    def __init__(self, names, assessment):
        self.assessment = assessment
        self.references = ReferenceMatcher(names if assessment['ready'] else {})
        self.cheques = ChequeVerifier()
        self.appearance = AppearanceGallery()
        self.class_names = dict(names)
        self.class_names.update({idx: name for name, idx in self.references.class_ids.items()})
        self.reference_classes = sorted(n for n in self.references.names
                                        if n.startswith('rial_') or n in self.appearance.names)
        self.supported_classes = sorted(set(assessment['accepted_classes']) | set(self.reference_classes))

    def recognize(self, result, conf):
        if not self.assessment['ready']:
            return [], 'model_unvalidated'
        frame = result.orig_img
        raw = []
        for box in result.boxes:
            idx = int(box.cls.item())
            raw.append({'class_id': idx, 'class_name': result.names[idx],
                        'confidence': round(float(box.conf.item()), 4),
                        'xyxy': [round(float(v), 2) for v in box.xyxy[0].tolist()]})

        matches = self.references.detect(frame, raw, self.appearance)
        detections = []
        for hit in matches:
            name = hit['class_name']
            if hit['confidence'] < conf:
                continue
            if name.startswith('rial_') and hit['appearance'] in (None, name):
                detections.append(hit)
            elif hit['appearance'] == name:
                hit['method'] = 'reference+appearance'
                detections.append(hit)
        for item in filter_detections(raw, self.assessment):
            name = item['class_name']
            candidates = [(m, box_iou(item['xyxy'], m['xyxy'])) for m in matches]
            match, overlap = max(candidates, key=lambda pair: pair[1], default=(None, 0))
            if overlap >= .35:
                if match['class_name'] != name or match['appearance'] not in (None, name):
                    continue
                if any(d is match for d in detections):
                    continue  # Already counted from the reference.
                item.update(polygon=match['polygon'], xyxy=match['xyxy'], method='model+reference')
            elif name.startswith('iran_cheque_'):
                # Keep the crop verifier for folded cheques without a full outline.
                x1, y1, x2, y2 = np.int32(item['xyxy'])
                crop = frame[max(0, y1):max(0, y2), max(0, x1):max(0, x2)]
                if self.cheques.identify(crop) != int(name.rsplit('_', 1)[1]):
                    continue
            if 'polygon' not in item:
                _edge_outline(frame, item)
            if all(polygon_overlap(outline(item), outline(d)) < .5 for d in detections):
                detections.append(item)
        for item in detections:
            item.pop('reference_corners', None)
            item.pop('appearance', None)
        if detections:
            return detections, 'detected'
        return [], 'uncertain' if raw or matches else 'no_detection'
