"""CPU fixtures: disabled supervision, RNG isolation, own-arm adaptation and full test."""
import csv
from pathlib import Path
import tempfile
from types import SimpleNamespace
from unittest.mock import patch
import random
import sys
import numpy as np
import torch
import run_downstream_ablation_v1 as run
from score_downstream_predictions_v1 import score_saved


class Encoder(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.bert=torch.nn.Linear(4,4)
        self.pooler=torch.nn.Sequential(torch.nn.Linear(4,4),torch.nn.Tanh())
        self.d_model=4; self.pooling='cls'

    def _encode_traj(self,x,mask,temporal,unused,graph,hidden):
        values=x[:,:,:4].float().clone()
        values[:,:,1]=values[:,:,1]/1e7
        pooled=(values*mask[:,:,None]).sum(1)/mask.sum(1)[:,None]
        return self.pooler(self.bert(pooled))


def main():
    (run.ROOT / 'cache2').mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(2)
    checks=[]
    vocab=SimpleNamespace(loc2index={1:2},usr2index={0:0})
    a=dict(vocab=vocab,node_features=torch.ones(2,3))
    b=dict(vocab=vocab,node_features=torch.zeros(2,3))
    assert run.feature_sha(a)!=run.feature_sha(b)
    checks.append('road feature fingerprints reject changed graph tensors')
    # Test actual patched hook.loss with branch methods that fail if disabled.
    class Hook:
        def __init__(self,seed=0):
            self.active=True; self.spatial_weight=0.; self.temporal_weight=0.; self.temporal_every=16
        def _spatial_loss(self,*args):
            self.calls.append('s'); random.random(); np.random.rand(); torch.rand(1)
            return next(args[0].parameters()).square().sum(),1
        def _time_loss(self,*args):
            self.calls.append('t'); random.random(); np.random.rand(); torch.rand(1)
            return next(args[0].parameters()).square().sum(),{}
    with patch.dict(sys.modules,{'libcity.executor.local_alignment_hook':SimpleNamespace(LocalAlignmentHook=Hook)}):
        run.install_local_loss()
        for arm,(s,t) in run.ARMS.items():
            hook=Hook(seed=7); hook.calls=[]; hook.active=arm not in ('random','g')
            hook.spatial_weight=.5 if s else 0.; hook.temporal_weight=1. if t else 0.
            model=Encoder(); run.seed_all(12)
            before=torch.random.get_rng_state().clone(); py=random.getstate(); nr=np.random.get_state()
            loss,_=hook.loss(model,[],None,{},0)
            assert hook.calls==(['s'] if s else [])+(['t'] if t else [])
            assert torch.equal(before,torch.random.get_rng_state()) and random.getstate()==py
            assert np.array_equal(np.random.get_state()[1],nr[1])
            loss.backward()
            if s or t: assert next(model.parameters()).grad.abs().sum()>0
            hook.calls=[]; hook.loss(model,[],None,{},1)
            assert hook.calls==(['s'] if s else [])
    checks.append('G/S/T branch removal and local RNG isolation across all five arms')
    with tempfile.TemporaryDirectory(prefix='ablation_fixed_',dir=run.ROOT/'cache2') as temp:
        saved=[]
        dummy=SimpleNamespace(epochs=47,local_alignment_eval_hook=None,lr_scheduler=None,
            evaluate_res_dir=temp,last_recall_metrics={'r1':.1},_logger=SimpleNamespace(info=lambda *a:None),
            _train_epoch=lambda *a:(1.,0.),_valid_epoch=lambda *a,**kw:(2.,0.,.1),
            save_model_with_epoch=lambda e:saved.append(e) or Path(temp)/f'epoch{e}.tar',
            _save_best_alias=lambda path:None)
        run.train_fixed_epochs(dummy,None,None)
        assert saved==[46]
        assert len(run.read(Path(temp)/'ablation_fixed_epoch_history.json'))==47
    checks.append('fixed epoch runner exports only epoch46 despite constant dev retrieval')
    original=run.ROOT
    with tempfile.TemporaryDirectory(prefix='ablation_selfcheck_',dir=original/'cache2') as tmp:
        root=Path(tmp)
        vocab=SimpleNamespace(loc2index={i:i for i in range(9)},usr2index={0:0,1:1},unk_index=2,pad_index=0,sos_index=1)
        dataset=SimpleNamespace(vocab=vocab,seq_len=8)
        def ctx(city,arm,seed,mode,device):
            run.seed_all(seed); model=Encoder().to(device)
            # Different upstream representations; own-arm init must reach adaptation unchanged.
            with torch.no_grad(): model.bert.bias.add_(list(run.ARMS).index(arm)*.1)
            return model,dataset,{},dict(city=city,arm=arm,seed=seed)
        def spec(city,task):
            return dict(epochs=2,patience=2,batch_size=64,eval_batch_size=32,learning_rate=2e-4,warmup=4,weight_decay=.01,clip_grad_norm=5.)
        with patch.object(run,'ROOT',root),patch.object(run,'context',ctx),patch.object(run,'engine',lambda:dict(fixture=True)),patch.object(run,'settings',spec):
            for city in ('bj','porto'):
                for task in ('cla','tte','dp'):
                    for split,offset in [('train',0),('eval',1000000),('test',2000000)]:
                        path=run.paths(city,task)[split]
                        if path.exists(): continue
                        path.parent.mkdir(parents=True,exist_ok=True)
                        with path.open('w',newline='') as f:
                            writer=csv.DictWriter(f,fieldnames=['path','tlist','usr_id','vflag'],delimiter=';'); writer.writeheader()
                            for i in range(65):
                                writer.writerow(dict(path=str([3,4,5,6,7,8]*2),
                                    tlist=str([1000+offset+i*1000+j*10 for j in range(12)]),usr_id=i%2,vflag=i%2))
                for arm in run.ARMS:
                    seed=run.SEEDS[0]
                    run.write(run.directory(city,arm,seed,'formal')/'upstream/completed.json',dict(fixture=arm))
                    for task in ('cla','tte','dp'):
                        run.downstream(city,arm,seed,'formal',task,'smoke',torch.device('cpu'))
                        receipt=run.downstream(city,arm,seed,'formal',task,'formal',torch.device('cpu'))
                        result=run.test(city,arm,seed,task,torch.device('cpu'))
                        assert result['split']=='test' and result['data_stats']['rows']==65
                        folder=run.directory(city,arm,seed,'formal')/f'downstream/{task}'
                        pred=run.read(folder/'test/predictions.json')
                        assert pred['row_indices']==list(range(65))
                        scored=score_saved(pred,city,task,9 if task=='dp' else 2)
                        if task=='tte':
                            assert scored['last_batch_size']==1
                            assert scored['author_style_batch32']==result['metrics']['author_style_batch_mean']
                        else:
                            for k,v in scored.items():
                                if isinstance(v,float): assert np.isclose(v,result['metrics'][k])
                        history=run.read(folder/'formal/history.json')
                        assert receipt['selected_epoch']==min(history,key=lambda r:r['score'])['epoch']
                        sha_before=run.sha(folder/'formal/best.pt')
                        assert run.test(city,arm,seed,task,torch.device('cpu'))==result
                        assert run.downstream(city,arm,seed,'formal',task,'formal',torch.device('cpu'))==receipt
                        assert run.sha(folder/'formal/best.pt')==sha_before
            import summarize_downstream_ablation_v1 as summary
            with patch.object(summary,'ROOT',root):
                summary.main()
            table=run.read(root/f'cache2/{run.NAME}/summary.json')
            assert len(table['groups'])==30 and not table['all_90_runs_complete']
            assert table['paired_deltas'] and all(len(r['seeds'])==1 for r in table['paired_deltas'].values())
            # Broken source metadata is rejected on completed-run reuse.
            p=run.paths('bj','tte')['train']
            with p.open('a') as f: f.write('\n')
            try: run.downstream('bj','g',run.SEEDS[0],'formal','tte','formal',torch.device('cpu'))
            except ValueError: pass
            else: raise AssertionError('Changed source accepted')
    checks += ['30 task/arm/city combinations train, select on dev, evaluate ordered65 test rows',
        'saved predictions independently rescored, including partial final batch',
        'verified completed runs skip without retraining; changed source rejected',
        'summary retains all30 single-seed groups and paired deltas, without declaring three-seed completion']
    out=original/f'log2/{run.NAME}/validation.json'
    run.write(out,dict(passed=True,checks=checks,real_server_data=False,real_upstream_training=False,
        actual_scope='CPU synthetic encoder and CSV fixtures; real upstream needs server smoke'))
    print(out)


if __name__=='__main__': main()
