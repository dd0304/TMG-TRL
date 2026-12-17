"""Unified dev scoring for one new saved prediction file, without a snapshot."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
from score_downstream_unified_v1 import PROTOCOL, binary_auc, classification_metrics, regression_metrics

ROOT=Path(__file__).resolve().parents[1]

def score_saved(saved,city,task,classes=None):
    rows=np.asarray(saved['row_indices'])
    if rows.ndim!=1 or not len(rows) or not np.array_equal(rows,np.arange(len(rows))):
        raise ValueError('Expected complete original CSV-order dev rows, without shuffle/filtering')
    y,pred=np.asarray(saved['targets']),np.asarray(saved['predictions'])
    if y.shape!=pred.shape or y.ndim!=1 or len(y)!=len(rows)*(4 if task=='dp' else 1):
        raise ValueError('Prediction/target/row count mismatch')
    if task=='tte': return regression_metrics(y,pred)
    if classes is None or classes<2: raise ValueError('Explicit fixed output class count required')
    result=classification_metrics(y,pred,classes)
    if city=='bj' and task=='cla':
        if classes!=2: raise ValueError('BJ vflag classification requires two classes')
        tp=((y==1)&(pred==1)).sum()
        denom=(y==1).sum()+(pred==1).sum()
        probabilities=np.asarray(saved['positive_probabilities'],dtype=np.float64)
        if (probabilities.shape!=y.shape or not np.isfinite(probabilities).all() or
                ((probabilities<0)|(probabilities>1)).any()):
            raise ValueError('Invalid positive-class probabilities')
        # A small smoke prefix can contain only one class. AUC is undefined,
        # rather than zero or 0.5; full formal data checks remain in the runner.
        auc=binary_auc(y,probabilities) if len(np.unique(y))==2 else None
        result.update(Accuracy=float((y==pred).mean()),F1=float(2*tp/denom) if denom else 0., AUC=auc)
        if auc is None:
            result['AUC_undefined_reason']='only_one_target_class'
    else:
        hits=np.asarray(saved['top5_hits'])
        if hits.shape!=y.shape or not np.isin(hits,[False,True]).all():
            raise ValueError('Matching top5_hits required; do not fabricate Recall@5')
        result['Recall@5']=float(hits.mean())
        result['recall5_source']='recomputed_saved_top5_hits'
    if task=='dp':
        correct=(y==pred).reshape(-1,4)
        result.update(position_accuracy=correct.mean(0).tolist(),four_roads_all_correct=float(correct.all(1).mean()))
    return result

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--predictions',type=Path,required=True)
    p.add_argument('--city',choices=['bj','porto'],required=True)
    p.add_argument('--task',choices=['tte','cla','dp'],required=True)
    p.add_argument('--classes',type=int)
    p.add_argument('--output',type=Path,required=True)
    a=p.parse_args()
    if not any(a.output.resolve().is_relative_to((ROOT/folder).resolve()) for folder in ('log2','cache2')):
        p.error('New output must be under START/log2 or START/cache2')
    if a.output.exists(): raise FileExistsError(a.output)
    raw=a.predictions.read_bytes()
    result=dict(protocol=PROTOCOL,city=a.city,task=a.task,split='dev',test_access=False,
        inference_rerun=False,predictions=str(a.predictions.resolve()),
        prediction_sha256=hashlib.sha256(raw).hexdigest(),
        metrics=score_saved(json.loads(raw),a.city,a.task,a.classes))
    a.output.parent.mkdir(parents=True,exist_ok=True)
    a.output.write_text(json.dumps(result,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf8')
    print(a.output)

if __name__=='__main__': main()
