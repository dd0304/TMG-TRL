"""Synthetic export regression only; no checkpoints, CUDA or test data used."""
import contextlib
import io
from pathlib import Path
import tempfile
from types import SimpleNamespace
import evaluate as e


def main():
    with tempfile.TemporaryDirectory(prefix='st_matrix_selftest_') as temporary:
        original = e.ROOT
        e.ROOT = Path(temporary)
        try:
            source = e.ROOT / 'source'
            out = e.ROOT / 'output'
            e.dump(source / 'frozen_manifest.json', dict(models=[]))
            for city in ('bj', 'porto'):
                raw = e.ROOT / f'raw_data/{city}/{city}_test.csv'
                raw.parent.mkdir(parents=True)
                raw.write_text('synthetic only', encoding='utf8')
                case = source / 'cases'
                case.mkdir(parents=True, exist_ok=True)
                e.old.write_jsonl(case / f'{city}_spatial.jsonl', [dict(case_id='s')])
                e.old.write_jsonl(case / f'{city}_temporal.jsonl', [dict(case_id=x, subset=x) for x in ('strict', 'equal_text_total')])
                for arm in e.ARMS:
                    for seed in e.SEEDS:
                        spatial = [dict(case_id='s', route_sha256='r', label_state='multiple',
                            metrics=e.old.ranked_metrics([3., 1., 2.], [0, 2]))]
                        temporal = []
                        for subset in ('strict', 'equal_text_total'):
                            for control in e.PROTOCOL['interventions']:
                                m = [[0., 2.], [2., 0.]] if control == 'swapped_time' else [[2., 0.], [0., 2.]]
                                metrics = e.old.time_metrics(m, swapped=control == 'swapped_time')
                                if control in ('unified_time', 'identical_input'):
                                    metrics = e.old.time_metrics([[1., 0.], [1., 0.]])
                                    for name in ('trip_to_text_acc', 'text_to_trip_acc', 'assignment_acc'):
                                        metrics.pop(name)
                                temporal.append(dict(case_id=subset, route_sha256=subset, subset=subset, control=control, metrics=metrics))
                        folder = out / 'formal' / city / arm / str(seed)
                        folder.mkdir(parents=True)
                        e.old.write_jsonl(folder / 'spatial_scores.jsonl', spatial)
                        e.old.write_jsonl(folder / 'temporal_scores.jsonl', temporal)
                        e.dump(folder / 'completed.json', dict(complete=True,
                            signature=dict(protocol=e.contract(source, city)),
                            scores_sha256={n: e.sha(folder / n) for n in ('spatial_scores.jsonl', 'temporal_scores.jsonl')}))
            with contextlib.redirect_stdout(io.StringIO()):
                e.export(SimpleNamespace(source='source', out='output'))
            table = (out / '结果表.md').read_text(encoding='utf8')
            assert 'NA' not in table, table
            assert table.count('|GT|') == 4
            assert '100.00 ± 0.00%' in table
            import csv
            with (out / 'paired_contrasts.csv').open(encoding='utf-8-sig') as f:
                contrasts = list(csv.DictReader(f))
            for task, names in [('spatial', {'GS-G', 'GST-GT', 'GT-G', 'GST-GS'}), ('temporal', {'GT-G', 'GST-GS', 'GS-G', 'GST-GT'})]:
                assert {r['comparison'] for r in contrasts if r['task'] == task} == names
            assert all(float(r['mean_pp']) == 0 for r in contrasts)
            # Mutated result files must not be silently accepted on resume/export.
            changed = out / 'formal/bj/gt/20261119/spatial_scores.jsonl'
            changed.write_text('[]\n', encoding='utf8')
            try:
                with contextlib.redirect_stdout(io.StringIO()):
                    e.export(SimpleNamespace(source='source', out='output'))
            except ValueError:
                pass
            else:
                raise AssertionError('Changed score file was accepted')
            assert e.old.time_metrics([[1, 1], [1, 1]])['assignment_acc'] == .5
            assert e.old.time_metrics([[0, 2], [2, 0]], swapped=True)['assignment_acc'] == 1
            print('PASS synthetic 24-model full matrix, GT spatial inclusion, eight contrasts, controls, resume integrity and export.')
            print('This is not real checkpoint inference; CUDA scoring must run on the server.')
        finally:
            e.ROOT = original


if __name__ == '__main__':
    main()
