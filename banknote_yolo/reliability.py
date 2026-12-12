"""Fail closed for unvalidated checkpoints; confidence alone is not validation."""
import hashlib
import json
from pathlib import Path

MIN_EPOCHS = 15
MIN_PRECISION = .90
MIN_RECALL = .70
MIN_AP50 = .80


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def assess(weights, names):
    """Only accept per-class evidence tied to these exact checkpoint bytes.

    Thresholds are product gates, not a guarantee about unseen currencies.
    Overall mAP or a training epoch count cannot qualify an individual class.
    """
    card_path = Path(weights).resolve().parent.parent / 'model_card.json'
    try:
        card = json.loads(card_path.read_text())
    except (OSError, ValueError):
        return {'ready': False, 'accepted_classes': [], 'reason': 'missing_evaluation'}
    if card.get('weights_sha256') != sha256(weights):
        return {'ready': False, 'accepted_classes': [], 'reason': 'checkpoint_mismatch'}
    if card.get('epochs_completed', 0) < MIN_EPOCHS:
        return {'ready': False, 'accepted_classes': [], 'reason': 'incomplete_training'}
    qualified = []
    for row in card.get('validation_per_class', []):
        if (row.get('class') in names.values()
                and row.get('images', 0) >= 5
                and row.get('precision', 0) >= (.80 if row.get('class') == 'iran_cheque_500000' else MIN_PRECISION)
                and row.get('recall', 0) >= MIN_RECALL
                and row.get('ap50', 0) >= MIN_AP50):
            qualified.append(row['class'])
    return {'ready': bool(qualified), 'accepted_classes': sorted(set(qualified)),
            'reason': 'evaluated' if qualified else 'insufficient_class_evidence'}


def filter_detections(detections, assessment):
    allowed = set(assessment['accepted_classes']) if assessment['ready'] else set()
    return [d for d in detections if d['class_name'] in allowed]
