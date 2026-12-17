"""Collect every available seed, without selecting winners on test."""
import json
import statistics
from run_downstream_ablation_v1 import ROOT, NAME, ARMS, SEEDS, sha, read, write


def main():
    records={}; lines=['# 下游消融 test 汇总', '',
        '全部已完成种子均保留。三种子齐全才构成正式完整结果；不从 test 挑选种子或混合模型指标。', '',
        '|城市|变体|任务|种子数/3|指标|均值|样本标准差|', '|---|---|---|---:|---|---:|---:|']
    for city in ('bj','porto'):
        for arm in ARMS:
            for task in ('cla','tte','dp'):
                found=[]
                for seed in SEEDS:
                    p=ROOT/f'log2/{NAME}/{city}/{arm}/s{seed}/test/{task}.json'
                    if not p.exists(): continue
                    result=read(p)
                    cache=ROOT/f'cache2/{NAME}/{city}/{arm}/s{seed}/formal/downstream/{task}/test'
                    if (not result['complete'] or result['split']!='test' or
                            sha(cache/'predictions.json')!=result['predictions_sha256']):
                        raise ValueError(f'Invalid completed test {p}')
                    found.append(result)
                if not found: continue
                metrics = ('MAE','MAPE','RMSE','global_RMSE') if task=='tte' else (
                    ('Accuracy','F1','AUC') if city=='bj' and task=='cla' else ('microF1','macroF1','Recall@5'))
                rows={}
                for k in metrics:
                    values=[r['metrics']['RMSE'] if k=='global_RMSE' else (
                        r['metrics']['author_style_batch_mean'][k] if task=='tte' else r['metrics'][k]) for r in found]
                    if any(v is None for v in values): raise ValueError('Undefined full-test metric')
                    rows[k]=dict(mean=statistics.mean(values),std=statistics.stdev(values) if len(values)>1 else None)
                    std='—' if len(values)<2 else f"{rows[k]['std']:.6f}"
                    lines.append(f"|{city}|{arm}|{task}|{len(found)}/3|{k}|{rows[k]['mean']:.6f}|{std}|")
                records[f'{city}/{arm}/{task}']=dict(seeds=[r['seed'] for r in found],metrics=rows,results=found)
    lines += ['', '## 配对差值（完整模型−消融组）', '',
        '分类/DP正值更好，TTE负值更好。仅使用两组共同完成的种子；未完成结果不补零。', '',
        '|城市|对照|任务|配对种子数|指标|差值均值|差值标准差|', '|---|---|---|---:|---|---:|---:|']
    paired={}
    for city in ('bj','porto'):
        for task in ('cla','tte','dp'):
            full=records.get(f'{city}/gst/{task}')
            if not full: continue
            for arm in ('random','g','gs','gt'):
                control=records.get(f'{city}/{arm}/{task}')
                if not control: continue
                a={r['seed']:r['metrics'] for r in full['results']}
                b={r['seed']:r['metrics'] for r in control['results']}
                common=sorted(a.keys() & b.keys())
                if not common: continue
                for k in full['metrics']:
                    def value(m):
                        return m['RMSE'] if k=='global_RMSE' else (m['author_style_batch_mean'][k] if task=='tte' else m[k])
                    delta=[value(a[s])-value(b[s]) for s in common]
                    mean=statistics.mean(delta); std=statistics.stdev(delta) if len(delta)>1 else None
                    paired[f'{city}/gst-{arm}/{task}/{k}']=dict(seeds=common,mean=mean,std=std)
                    spread='—' if std is None else f'{std:.6f}'
                    lines.append(f'|{city}|gst−{arm}|{task}|{len(common)}|{k}|{mean:+.6f}|{spread}|')
    write(ROOT/f'cache2/{NAME}/summary.json',dict(groups=records,paired_deltas=paired,
        all_90_runs_complete=len(records)==30 and all(len(r['seeds'])==3 for r in records.values())))
    out=ROOT/f'log2/{NAME}/README.md'
    out.parent.mkdir(parents=True,exist_ok=True); out.write_text('\n'.join(lines)+'\n',encoding='utf8')
    print(out)


if __name__=='__main__': main()
