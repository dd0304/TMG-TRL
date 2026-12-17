"""Read-only provenance helpers shared by the temporal follow-up tools."""
import csv
import hashlib
import json
from decimal import Decimal, InvalidOperation
from pathlib import Path

NAME = 'downstream_ablation_v1_20261122'


def canonical_id(value):
    """Match the native hook's integer IDs without float precision loss."""
    value = str(value).strip()
    try:
        number = Decimal(value)
    except InvalidOperation:
        return value
    if number.is_finite() and number == number.to_integral_value():
        return str(int(number))
    return value


def pair_identity(row):
    return frozenset(canonical_id(row[k]) for k in ('source_row_a', 'source_row_b'))


def compare_pair_ids(reconstructed, historical):
    rebuilt = {frozenset(canonical_id(x) for x in pair) for pair in reconstructed}
    expected = {pair_identity(row) for row in historical}
    missing = expected - rebuilt
    extra = rebuilt - expected
    by_pair = {pair_identity(row): row for row in historical}
    return dict(matches=rebuilt == expected, reconstructed_pairs=len(rebuilt), historical_pairs=len(expected),
                missing_count=len(missing), extra_count=len(extra),
                missing=[dict(ids=sorted(pair), case_id=by_pair[pair].get('case_id')) for pair in sorted(missing, key=lambda p: sorted(p))],
                extra=[dict(ids=sorted(pair)) for pair in sorted(extra, key=lambda p: sorted(p))])


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def dump(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    tmp.replace(path)


def receipt(root, city, arm='gt', seed=20261119):
    path = root / f'cache2/{NAME}/{city}/{arm}/s{seed}/formal/upstream/completed.json'
    r = read(path)
    if not r['complete'] or r['selected_epoch'] != 46 or r['test_access']:
        raise ValueError(f'Not a complete frozen epoch46 run: {path}')
    if (r['contract']['city'], r['contract']['arm'], r['contract']['seed']) != (city, arm, seed):
        raise ValueError('Receipt identity mismatch')
    return r, path


def source(root, r, city, split):
    path = root / f'raw_data/{city}/{city}_{split}.csv'
    if sha(path) != r['contract']['source_sha256'][split]:
        raise ValueError(f'Raw source changed: {path}')
    return path


def labels(root, r, city, split):
    p = Path(r['contract']['config'][f'local_alignment_time_{split}'])
    if not p.exists():
        # Support a relocated START tree without guessing a different label set.
        parts = p.as_posix().split('/START/')
        if len(parts) == 2:
            p = root / parts[1]
    expected = r['contract']['supervision_hashes'][f'time_{split}.jsonl']
    if sha(p) != expected:
        raise ValueError(f'Temporal supervision hash mismatch: {p}')
    with p.open(encoding='utf-8-sig') as f:
        rows = [x for line in f if line.strip() for x in [json.loads(line)] if x.get('city') == city]
    if not rows or len({x['case_id'] for x in rows}) != len(rows):
        raise ValueError('Missing/duplicate temporal cases')
    return rows, p


def csv_write(path, rows):
    if not rows:
        return
    with Path(path).open('w', encoding='utf-8-sig', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
