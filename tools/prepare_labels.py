"""Explicit-path wrappers for historical train/eval-only label preparation."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))


def output_path(value):
    p = (ROOT / value).resolve()
    if not p.is_relative_to(ROOT / 'cache2') and not p.is_relative_to(ROOT / 'data/supervision'):
        raise ValueError('Output must be under cache2/ or data/supervision/')
    if p.exists():
        raise FileExistsError('Preserve existing output: ' + str(p))
    return p


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='action', required=True)
    spatial = sub.add_parser('spatial-audit', help='Original train/eval spatial audit, output relocated')
    spatial.add_argument('--out', default='cache2/label_preparation/spatial')
    pack = sub.add_parser('package', help='Package existing spatial audit and temporal train/dev CSVs')
    pack.add_argument('--spatial', required=True, type=Path)
    pack.add_argument('--train-pairs', required=True, type=Path)
    pack.add_argument('--dev-pairs', required=True, type=Path)
    pack.add_argument('--out', default='cache2/label_preparation/combined')
    split = sub.add_parser('split', help='Split a verified combined pack into per-city folders')
    split.add_argument('--combined', required=True, type=Path)
    split.add_argument('--out', default='data/supervision')
    a = parser.parse_args()
    out = output_path(a.out)
    if a.action == 'spatial-audit':
        import audit_spatial_interval_candidates_v1 as impl
        impl.CACHE = out
        impl.LOG = ROOT / 'log2/label_preparation/spatial'
        impl.main()
    elif a.action == 'package':
        import prepare_local_alignment_joint_v1 as impl
        impl.OUT = out
        impl.SPATIAL = a.spatial.resolve()
        impl.TRAIN_TIME = a.train_pairs.resolve()
        impl.DEV_TIME = a.dev_pairs.resolve()
        for path in (impl.SPATIAL, impl.TRAIN_TIME, impl.DEV_TIME):
            if not path.is_relative_to(ROOT):
                raise ValueError('Place preparation inputs under repository root for relative manifests')
        for city in ('bj', 'porto'):
            if not (impl.DEV_TIME / city / 'pairs.csv').is_file():
                raise FileNotFoundError(impl.DEV_TIME / city / 'pairs.csv')
        impl.main()
    else:
        source = a.combined.resolve()
        manifest = json.loads((source / 'data_manifest.json').read_text(encoding='utf8'))
        names = ('spatial_train.jsonl', 'spatial_eval.jsonl', 'time_train.jsonl', 'time_eval.jsonl')
        parsed = {}
        for name in names:
            content = (source / name).read_bytes()
            if hashlib.sha256(content).hexdigest() != manifest['output_hashes'][name]:
                raise ValueError('Combined labels differ from manifest')
            parsed[name] = [json.loads(line) for line in content.decode('utf-8-sig').splitlines() if line.strip()]
        for city in ('bj', 'porto'):
            folder = out / city
            folder.mkdir(parents=True)
            for name, rows in parsed.items():
                selected = [r for r in rows if r['city'] == city]
                (folder / name).write_text(''.join(json.dumps(r, ensure_ascii=False) + '\n' for r in selected), encoding='utf8')
            data = dict(source='combined supervision split; no new labels', test_access=False,
                output_hashes={name: hashlib.sha256((folder / name).read_bytes()).hexdigest() for name in names})
            (folder / 'data_manifest.json').write_text(json.dumps(data, indent=2) + '\n', encoding='utf8')
        print('WROTE', out)


if __name__ == '__main__':
    main()
