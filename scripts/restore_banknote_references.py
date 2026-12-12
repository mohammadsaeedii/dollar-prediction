"""Restore the reviewed catalog views using the URLs and digests from the manifest."""
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json

from import_banknote_photos import ROOT, fetch

CATALOG = ROOT / 'data/public_banknotes/references'


def restore(row):
    path = CATALOG / row['file']
    if path.is_file() and hashlib.sha256(path.read_bytes()).hexdigest() == row['sha256']:
        return
    data = fetch(row['url'])
    if hashlib.sha256(data).hexdigest() != row['sha256']:
        raise ValueError('Publisher image has changed: ' + row['page'])
    partial = path.with_suffix('.part')
    partial.write_bytes(data)
    partial.replace(path)


if __name__ == '__main__':
    rows = json.loads((CATALOG / 'manifest.json').read_text())['references']
    with ThreadPoolExecutor(max_workers=6) as pool:
        list(pool.map(restore, rows))
    print(len(rows), 'catalog views verified')
