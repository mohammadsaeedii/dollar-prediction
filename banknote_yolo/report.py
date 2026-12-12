from __future__ import annotations
import re
from collections import Counter
AMOUNT_PATTERN = re.compile(r'^(rial|iran_cheque|usd)_(\d+)$')


def summarize(detections: list[dict]) -> dict:
    """Per-frame totals. Different currencies are never added or converted."""
    counts = Counter(item['class_name'] for item in detections)
    totals = {'IRR': 0, 'USD': 0}
    for name, count in counts.items():
        match = AMOUNT_PATTERN.fullmatch(name)
        if match:
            totals['USD' if match[1] == 'usd' else 'IRR'] += int(match[2]) * count
    return {'counts': dict(sorted(counts.items())), 'totals': totals,
            'total_rial': totals['IRR'], 'total_toman': totals['IRR'] // 10,
            'total_usd': totals['USD']}
