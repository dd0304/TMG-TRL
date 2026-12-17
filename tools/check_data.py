"""Check expected filenames and supervision hashes; do not open raw test contents."""
import argparse
import hashlib
import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--city', choices=['bj', 'porto'], required=True)
    a = p.parse_args()
    config = json.loads((ROOT / f'config/local_alignment_scratch_v1/{a.city}.json').read_text(encoding='utf8'))
    needed = [ROOT / f'raw_data/{a.city}/{a.city}_{s}.csv' for s in ('train', 'eval', 'test')]
    needed += [ROOT / f'raw_data/{a.city}/{a.city}_{s}_text_clean.csv' for s in ('train', 'eval')]
    if a.city == 'bj':
        needed += [ROOT / f'raw_data/BJ/BJ_data/BJ_{s}.csv' for s in ('train', 'eval', 'test')]
    label = Path(os.environ.get('TMG_SUPERVISION_ROOT', ROOT / 'data/supervision')) / a.city
    needed += [label / name for name in ('spatial_train.jsonl', 'spatial_eval.jsonl', 'time_train.jsonl', 'time_eval.jsonl', 'data_manifest.json')]
    road = ROOT / 'raw_data' / config['roadnetwork']
    needed += [road / (config[key] + ext) for key, ext in [('geo_file', '.geo'), ('rel_file', '.rel')]]
    missing = [str(x.relative_to(ROOT)) if x.is_relative_to(ROOT) else str(x) for x in needed if not x.is_file()]
    for path in missing:
        print('MISSING', path)
    if missing:
        raise SystemExit(f'{len(missing)} required files missing; see docs/DATA.md')
    manifest = json.loads((label / 'data_manifest.json').read_text(encoding='utf-8-sig'))
    for name in ('spatial_train.jsonl', 'spatial_eval.jsonl', 'time_train.jsonl', 'time_eval.jsonl'):
        if hashlib.sha256((label / name).read_bytes()).hexdigest() != manifest['output_hashes'][name]:
            raise ValueError('Supervision hash mismatch: ' + name)
    print('PASS source filenames and label hashes. Graph/vocabulary compatibility is verified by the experiment runner.')
    print('No test contents opened. No training performed.')


if __name__ == '__main__':
    main()
