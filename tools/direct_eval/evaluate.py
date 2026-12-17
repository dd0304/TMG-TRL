"""Forward-only symmetric S/T evaluation of existing epoch46 checkpoints."""
import argparse
from collections import defaultdict
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import statistics
import sys
import tarfile

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
ROOT = Path.cwd().resolve()
sys.path[:0] = [str(HERE / 'vendor'), str(ROOT / 'scripts'), str(ROOT)]
os.environ.setdefault('USE_TF', '0')
os.environ.setdefault('HF_HUB_OFFLINE', '1')
os.environ.setdefault('TRANSFORMERS_OFFLINE', '1')
import direct_test as old
import legacy_time
from common import read, dump, sha, receipt, canonical_id, csv_write
from protocol import ARMS, SEEDS, PROTOCOL, aggregate

DEFAULT_OUT = 'log2/st_direct_eval'


def jsonl(path):
    return old.read_jsonl(path)


def inputs(source, city):
    questions = jsonl(source / 'cases' / f'{city}_spatial.jsonl')
    pairs = jsonl(source / 'cases' / f'{city}_temporal.jsonl')
    if not questions or not pairs:
        raise ValueError('Expected nonempty existing test cases; do not rebuild or relax thresholds')
    for values in (questions, pairs):
        if len({x['case_id'] for x in values}) != len(values):
            raise ValueError('Duplicate case ID')
    ids = {canonical_id(q['row_id']) for q in questions}
    ids |= {canonical_id(p['source_row_' + k]) for p in pairs for k in 'ab'}
    # Reconstruct only the observations referenced by the fixed case files.
    # This reads test CSV, never generates new cases or selects by scores.
    raw = legacy_time.selected_rows(ROOT / f'raw_data/{city}/{city}_test.csv', ids, canonical_id)
    for p in pairs:
        if raw[canonical_id(p['source_row_a'])]['roads'] != raw[canonical_id(p['source_row_b'])]['roads']:
            raise ValueError('Temporal exact-route constraint failed')
    return questions, pairs, raw


def spatial_inputs(rows, vocab, seq_len, device, shared, torch):
    # Same native UNK mapping as the previous OOV recovery; no case removal.
    items, _ = shared.features(rows, vocab, seq_len)
    x = torch.full((len(items), seq_len, 5), vocab.pad_index, dtype=torch.long, device=device)
    mask = torch.zeros((len(items), seq_len), dtype=torch.bool, device=device)
    for i, item in enumerate(items):
        x[i, :len(item)] = item.to(device)
        mask[i, :len(item)] = True
    temporal = (x[:, :, 1, None] - x[:, None, :, 1]).abs()
    temporal.masked_fill_(~(mask[:, :, None] & mask[:, None, :]), 0)
    return x, mask, temporal


def resolve_checkpoint(value):
    p = Path(value)
    if p.is_file():
        return p
    relative = str(value).replace('\\', '/').split('/START/')
    if len(relative) == 2 and (ROOT / relative[1]).is_file():
        return ROOT / relative[1]
    raise FileNotFoundError(value)


def contract(source, city):
    return dict(version='st_symmetric_v1', epoch=46, inference_only=True,
        frozen_model_manifest_sha256=sha(source / 'frozen_manifest.json'),
        cases={k: sha(source / 'cases' / f'{city}_{k}.jsonl') for k in ('spatial', 'temporal')},
        raw_test_sha256=sha(ROOT / f'raw_data/{city}/{city}_test.csv'),
        scorer='native local_phrase_interval_head, own checkpoint weights, identical for all arms',
        spatial_oov='native UNK mapping; no filtering', temporal_oov='unchanged native strict guard',
        controls=PROTOCOL['interventions'], seeds=list(SEEDS), arms=list(ARMS),
        code={p.relative_to(HERE).as_posix(): sha(p) for p in HERE.rglob('*.py')})


def summaries(spatial, temporal):
    result = []
    for subset in ('all', 'unique', 'multiple'):
        rows = [r for r in spatial if subset == 'all' or r['label_state'] == subset]
        result.append(dict(task='spatial', subset=subset, control='original', **aggregate(rows)))
    for subset in ('strict', 'equal_text_total'):
        for control in PROTOCOL['interventions']:
            rows = [r for r in temporal if r['subset'] == subset and r['control'] == control]
            result.append(dict(task='temporal', subset=subset, control=control, **aggregate(rows)))
    return result


def check_done(folder, signature, expected):
    done = read(folder / 'completed.json')
    if not done['complete'] or done['signature'] != signature:
        raise ValueError('Existing incompatible run: ' + str(folder))
    for name, digest in done['scores_sha256'].items():
        if sha(folder / name) != digest:
            raise ValueError('Saved score file changed: ' + str(folder / name))
    if (len(jsonl(folder / 'spatial_scores.jsonl')), len(jsonl(folder / 'temporal_scores.jsonl'))) != expected:
        raise ValueError('Saved case coverage mismatch')
    return done


def run(args):
    import torch
    import eval_upstream_final_v1 as shared
    import run_downstream_ablation_v1 as ab
    if not torch.cuda.is_available():
        raise RuntimeError('Run inference in the original CUDA environment')
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    device = torch.device('cuda:' + str(args.gpu_id))
    source, out = ROOT / args.source, ROOT / args.out
    if source.resolve() == out.resolve():
        raise ValueError('Output must be separate from historical results')
    questions, pairs, raw = inputs(source, args.city)
    frozen_contract = contract(source, args.city)
    if args.stage == 'smoke':
        questions = questions[:2]
        pairs = [p for subset in ('strict', 'equal_text_total')
                 for p in [r for r in pairs if r['subset'] == subset][:1]]
    expected = (len(questions), len(pairs) * len(PROTOCOL['interventions']))
    lock = out / ('.' + args.city + '.lock')
    out.mkdir(parents=True, exist_ok=True)
    lock.mkdir()  # Never launch two workers writing the same city.
    try:
        dump(out / (args.city + '_protocol.json'), frozen_contract)
        for arm in ARMS:
            for seed in SEEDS:
                r, rp = receipt(ROOT, args.city, arm, seed)
                frozen = [x for x in read(source / 'frozen_manifest.json')['models']
                          if (x['city'], x['arm'], x['seed']) == (args.city, arm, seed)]
                if len(frozen) != 1 or frozen[0]['checkpoint_sha256'] != r['checkpoint_sha256']:
                    raise ValueError('Receipt is not one of the original 24 frozen models')
                ck = resolve_checkpoint(r['checkpoint'])
                if sha(ck) != r['checkpoint_sha256']:
                    raise ValueError('Checkpoint does not match its receipt')
                signature = dict(protocol=frozen_contract, checkpoint_sha256=r['checkpoint_sha256'],
                                 receipt_sha256=sha(rp), city=args.city, arm=arm, seed=seed,
                                 stage=args.stage, expected_rows=list(expected))
                folder = out / args.stage / args.city / arm / str(seed)
                if (folder / 'completed.json').exists():
                    check_done(folder, signature, expected)
                    print('SKIP complete', args.city, arm, seed, args.stage, flush=True)
                    continue
                if args.stage == 'formal':
                    smoke = out / 'smoke' / args.city / arm / str(seed)
                    sd = read(smoke / 'completed.json')
                    target = dict(signature, stage='smoke', expected_rows=sd['signature']['expected_rows'])
                    check_done(smoke, target, tuple(target['expected_rows']))
                shared.EXPERIMENT = f'write/{out.name}/context/{args.stage}/{args.city}/{arm}/{seed}'
                ds, graph, factory, identity = shared.load_context(r['contract']['config'], device)
                if ab.feature_sha(ds.get_data_feature()) != r['initial']['features_sha256']:
                    raise ValueError('Graph/vocabulary mismatch')
                ab.seed_all(seed)
                model = factory()
                if ab.state_sha(model) != r['initial']['state_sha256']:
                    raise ValueError('Initial architecture/state mismatch')
                prefix = 'local_phrase_interval_head.'
                initial_head = {k: v.detach().cpu().clone() for k, v in model.state_dict().items() if k.startswith(prefix)}
                if not initial_head:
                    raise ValueError('No common local scoring head; do not add a random replacement')
                compatibility = shared.load_weights(model, dict(name='scratch_joint', checkpoint=str(ck), sha256=r['checkpoint_sha256']))
                state = model.state_dict()
                head_changed = any(not torch.equal(v, state[k].detach().cpu()) for k, v in initial_head.items())
                model.eval()
                model.requires_grad_(False)
                with torch.inference_mode():
                    native = legacy_time.make_inputs
                    try:
                        legacy_time.make_inputs = spatial_inputs
                        spatial = old.spatial_eval(model, graph, ds.vocab, int(r['contract']['config']['seq_len']),
                                                   raw, questions, shared, torch, device)
                    finally:
                        legacy_time.make_inputs = native
                    # Same original/unified/swapped/identical controls for every arm.
                    temporal = old.temporal_eval(model, graph, ds.vocab, int(r['contract']['config']['seq_len']),
                                                raw, pairs, shared, torch, device)
                if (len(spatial), len(temporal)) != expected:
                    raise ValueError('Inference coverage mismatch')
                if sha(ck) != r['checkpoint_sha256']:
                    raise ValueError('Checkpoint modified during inference')
                folder.mkdir(parents=True, exist_ok=True)
                old.write_jsonl(folder / 'spatial_scores.jsonl', spatial)
                old.write_jsonl(folder / 'temporal_scores.jsonl', temporal)
                dump(folder / 'completed.json', dict(complete=True, inference_only=True, epoch=46,
                    signature=signature, context=identity, compatibility=compatibility,
                    local_head_changed_from_initialization=head_changed,
                    spatial_training_weight=r['contract']['config'].get('local_alignment_spatial_weight'),
                    temporal_training_weight=r['contract']['config'].get('local_alignment_temporal_weight'),
                    summaries=summaries(spatial, temporal),
                    scores_sha256={name: sha(folder / name) for name in ('spatial_scores.jsonl', 'temporal_scores.jsonl')}))
                print('DONE', args.stage, args.city, arm, seed, 'spatial=', len(spatial), 'temporal=', len(temporal), flush=True)
                del model, ds, graph, state, initial_head
                torch.cuda.empty_cache()
    finally:
        lock.rmdir()


def export(args):
    out = ROOT / args.out
    if any(out.glob('.*.lock')):
        raise RuntimeError('Inference worker active; export after both cities complete')
    rows = []
    for city in ('bj', 'porto'):
        protocol = contract(ROOT / args.source, city)
        q = jsonl(ROOT / args.source / 'cases' / f'{city}_spatial.jsonl')
        p = jsonl(ROOT / args.source / 'cases' / f'{city}_temporal.jsonl')
        for arm in ARMS:
            for seed in SEEDS:
                folder = out / 'formal' / city / arm / str(seed)
                done = read(folder / 'completed.json')
                if done['signature']['protocol'] != protocol:
                    raise ValueError('Protocol differs between inference and export')
                check_done(folder, done['signature'], (len(q), 4 * len(p)))
                spatial = jsonl(folder / 'spatial_scores.jsonl')
                temporal = jsonl(folder / 'temporal_scores.jsonl')
                if {x['case_id'] for x in spatial} != {x['case_id'] for x in q}:
                    raise ValueError('Spatial cases differ across models')
                if {(x['case_id'], x['control']) for x in temporal} != {(x['case_id'], c) for x in p for c in PROTOCOL['interventions']}:
                    raise ValueError('Temporal cases/controls differ across models')
                for s in summaries(spatial, temporal):
                    for metric, value in (s['route_macro'] or {}).items():
                        if value is not None:
                            rows.append(dict(city=city, arm=arm, seed=seed, task=s['task'], subset=s['subset'],
                                             control=s['control'], metric=metric, value=value,
                                             cases=s['cases'], routes=s['routes']))
    csv_write(out / 'per_seed.csv', rows)
    groups = defaultdict(list)
    for r in rows:
        groups[tuple(r[k] for k in ('city', 'arm', 'task', 'subset', 'control', 'metric'))].append(r['value'])
    means = []
    for key, values in sorted(groups.items()):
        if len(values) != 3:
            raise ValueError('Incomplete three-seed summary')
        means.append(dict(zip(('city', 'arm', 'task', 'subset', 'control', 'metric'), key),
                          mean=statistics.mean(values), sample_sd=statistics.stdev(values), seeds=3))
    csv_write(out / 'mean_sd.csv', means)
    comparisons = [('spatial', 'GS-G', 'gs', 'g'), ('spatial', 'GST-GT', 'gst', 'gt'),
        ('spatial', 'GT-G', 'gt', 'g'), ('spatial', 'GST-GS', 'gst', 'gs'),
        ('temporal', 'GT-G', 'gt', 'g'), ('temporal', 'GST-GS', 'gst', 'gs'),
        ('temporal', 'GS-G', 'gs', 'g'), ('temporal', 'GST-GT', 'gst', 'gt')]
    lookup = {(r['city'], r['arm'], r['seed'], r['task'], r['subset'], r['control'], r['metric']): r['value'] for r in rows}
    differences = []
    for task, name, a, b in comparisons:
        for city in ('bj', 'porto'):
            for subset in (('all', 'unique', 'multiple') if task == 'spatial' else ('strict', 'equal_text_total')):
                metrics = sorted({r['metric'] for r in rows if r['task'] == task and r['subset'] == subset and r['control'] == 'original' and ('hit_at_' in r['metric'] or 'recall_at_' in r['metric'] or 'acc' in r['metric'])})
                for metric in metrics:
                    vals = [100 * (lookup[(city, a, seed, task, subset, 'original', metric)] - lookup[(city, b, seed, task, subset, 'original', metric)]) for seed in SEEDS]
                    differences.append(dict(city=city, task=task, subset=subset, comparison=name, metric=metric,
                        mean_pp=statistics.mean(vals), sample_sd_pp=statistics.stdev(vals),
                        **{'seed_' + str(s) + '_pp': v for s, v in zip(SEEDS, vals)}))
    csv_write(out / 'paired_contrasts.csv', differences)
    lines = ['# 对称 S/T 评估', '', '所有四组模型均使用自身冻结评分头；不训练、不替换评分头。数值为路线宏平均的三个种子均值±样本标准差。', '']
    for city in ('bj', 'porto'):
        for subset in ('strict', 'equal_text_total'):
            lines += [f'## {city} / {subset}', '', '|模型|空间Hit@1|空间Hit@3|空间正例Recall@5|行程→描述Acc|描述→行程Acc|时间配对Acc|', '|---|---:|---:|---:|---:|---:|---:|']
            for arm in ARMS:
                cells = []
                for task, sub, metric in [('spatial', 'all', 'hit_at_1'), ('spatial', 'all', 'hit_at_3'), ('spatial', 'all', 'positive_recall_at_5'), ('temporal', subset, 'trip_to_text_acc'), ('temporal', subset, 'text_to_trip_acc'), ('temporal', subset, 'assignment_acc')]:
                    key = (city, arm, task, sub, 'original', metric)
                    vals = groups.get(key)
                    cells.append(f'{100*statistics.mean(vals):.2f} ± {100*statistics.stdev(vals):.2f}%' if vals else 'NA')
                lines.append('|' + '|'.join([arm.upper()] + cells) + '|')
            lines.append('')
    lines += ['分组样本数及所有干预指标见per_seed.csv；八类同种子对比见paired_contrasts.csv。', '',
        'G的局部评分头可能保持初始化；GS、GT的局部评分头受不同局部目标训练。因此这是完整预训练模型的直接任务消融，不是只比较编码器的公共探针实验。',
        '测试样本沿用已有案例，不能因本次重新评估而称为新的未见独立测试。时间交换仅表示完整时间输入响应。']
    (out / '结果表.md').write_text('\n'.join(lines) + '\n', encoding='utf8')
    for city in ('bj', 'porto'):
        for name in ('spatial', 'temporal'):
            target = out / 'cases' / f'{city}_{name}.jsonl'
            target.parent.mkdir(exist_ok=True)
            target.write_bytes((ROOT / args.source / 'cases' / target.name).read_bytes())
    archive = out.parent / ('st_symmetric_export_' + datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ') + '.tar.gz')
    with tarfile.open(archive, 'w:gz') as tar:
        for p in out.rglob('*'):
            if p.is_file():
                tar.add(p, arcname=out.name + '/' + p.relative_to(out).as_posix())
    Path(str(archive) + '.sha256').write_text(sha(archive) + '  ' + archive.name + '\n', encoding='ascii')
    print('DOWNLOAD', archive, flush=True)
    print('DOWNLOAD', str(archive) + '.sha256', flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('action', choices=['run', 'export'])
    p.add_argument('--source', default='data/direct_test')
    p.add_argument('--out', default=DEFAULT_OUT)
    p.add_argument('--city', choices=['bj', 'porto'])
    p.add_argument('--gpu-id', type=int, default=0)
    p.add_argument('--stage', choices=['smoke', 'formal'], default='smoke')
    args = p.parse_args()
    if args.action == 'run':
        if not args.city:
            p.error('--city required')
        run(args)
    else:
        export(args)


if __name__ == '__main__':
    main()
