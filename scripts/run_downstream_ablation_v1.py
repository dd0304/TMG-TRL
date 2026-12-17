"""Independent G/S/T pretraining ablations, followed by fixed downstream adaptation."""
import argparse
import csv
from functools import partial
import hashlib
import json
import math
import os
from pathlib import Path
import random
import sys

os.environ.setdefault('USE_TF', '0')
sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
NAME = 'downstream_ablation_v1_20261122'
ARMS = {'random': (False, False), 'g': (False, False), 'gs': (True, False),
        'gt': (False, True), 'gst': (True, True)}
SEEDS = (20261119, 20261120, 20261121)
UPSTREAM_EPOCHS = 47


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''): h.update(b)
    return h.hexdigest()


def read(path):
    return json.loads(Path(path).read_text(encoding='utf8'))


def write(path, value):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + '.tmp')
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False)+'\n', encoding='utf8')
    temp.replace(path)


def seed_all(seed):
    import numpy as np
    import torch
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)


def train_fixed_epochs(self, train_loader, valid_loader, test_loader=None):
    """Use the existing epoch engines, but export only the predeclared final epoch."""
    history=[]
    for epoch in range(self.epochs):
        train_loss, train_acc=self._train_epoch(train_loader,epoch)
        dev_loss, dev_acc, recall=self._valid_epoch(valid_loader,epoch,mode='Eval',compute_recall=True)
        row=dict(epoch=epoch,train_loss=float(train_loss),dev_loss=float(dev_loss),
            retrieval=dict(self.last_recall_metrics),selected=epoch==self.epochs-1)
        hook=getattr(self,'local_alignment_eval_hook',None)
        if hook is not None:
            row['local']=hook.evaluate_dev(self.model,self.graph_dict,
                batch_size=valid_loader.batch_size or 64,
                max_examples=(self.smoke_batches*(valid_loader.batch_size or 64) if self.smoke_batches else 0))
        history.append(row)
        write(Path(self.evaluate_res_dir)/'ablation_fixed_epoch_history.json',history)
        self._logger.info('[fixed-budget-ablation] %s',json.dumps(row,default=str))
        if self.lr_scheduler is not None:
            if self.lr_scheduler_type.lower()=='reducelronplateau': self.lr_scheduler.step(dev_loss)
            elif self.lr_scheduler_type.lower()=='cosinelr': self.lr_scheduler.step(epoch+1)
            else: self.lr_scheduler.step()
        if epoch==self.epochs-1:
            checkpoint=self.save_model_with_epoch(epoch)
            self._save_best_alias(checkpoint)
    return recall


def state_sha(model):
    h = hashlib.sha256()
    for key, tensor in sorted(model.state_dict().items()):
        h.update(key.encode()); h.update(str(tensor.dtype).encode())
        h.update(str(tuple(tensor.shape)).encode()); h.update(tensor.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def feature_sha(features):
    import numpy as np
    import torch
    h=hashlib.sha256()
    for key in ('node_features','edge_index','loc_trans_prob','coord_table','region_table'):
        value=features.get(key)
        h.update(key.encode())
        if torch.is_tensor(value):
            h.update(str((value.dtype,tuple(value.shape))).encode())
            h.update(value.detach().cpu().contiguous().numpy().tobytes())
        elif isinstance(value,np.ndarray):
            h.update(str((value.dtype,value.shape)).encode()); h.update(value.tobytes())
        else: h.update(repr(value).encode())
    for name in ('loc2index','usr2index'):
        mapping=getattr(features['vocab'],name)
        h.update(repr(sorted(((repr(k),v) for k,v in mapping.items()))).encode())
    return h.hexdigest()


def engine():
    files = ['scripts/run_downstream_ablation_v1.py', 'scripts/run_upstream_joint_retrain_v1.py',
        'scripts/train_upstream_joint_downstream_v1.py', 'scripts/eval_upstream_final_v1.py',
        'scripts/score_downstream_predictions_v1.py', 'scripts/score_downstream_unified_v1.py',
        'libcity/executor/local_alignment_hook.py', 'libcity/executor/crossmodal_executor.py']
    return {p: sha(ROOT/p) for p in files}


def directory(city, arm, seed, mode):
    return ROOT/f'cache2/{NAME}/{city}/{arm}/s{seed}/{mode}'


def configuration(city, arm, seed, mode, gpu):
    import run_upstream_joint_retrain_v1 as prior
    cfg, labels = prior.prepare(city, gpu, mode, seed)
    spatial, temporal = ARMS[arm]
    tag = f'{NAME}_{city}_{arm}_s{seed}_{mode}'
    cfg.update(exp_id=tag, cache_root=str(directory(city, arm, seed, mode)/'upstream'),
        log_dir=str(ROOT/f'log2/{NAME}/{city}/{arm}/s{seed}/{mode}/upstream'),
        max_epoch=1 if mode=='smoke' else UPSTREAM_EPOCHS, lr_T_max=50,
        load_best_epoch=False, use_early_stop=False,
        local_alignment_arm='joint_local' if spatial or temporal else 'global_control',
        local_alignment_spatial_weight=.5 if spatial else 0.,
        local_alignment_temporal_weight=1. if temporal else 0.,
        local_alignment_temporal_every=1 if mode=='smoke' else 16)
    # No outcomes or test hashes enter the training contract.
    contract=dict(city=city, arm=arm, seed=seed, mode=mode, config=cfg,
        supervision_hashes=labels, code_sha256=engine(),
        source_sha256={s:sha(ROOT/f'raw_data/{city}/{city}_{s}.csv') for s in ('train','eval')},
        upstream_selection='fixed epoch0 smoke / epoch46 formal; no retrieval selection',
        local_rng='forked seed per global batch; restore global torch/python/numpy states',
        test_access=False)
    return contract


def install_local_loss():
    """Do not execute disabled branches; keep global RNG independent of local passes."""
    import numpy as np
    import torch
    from libcity.executor.local_alignment_hook import LocalAlignmentHook
    def loss(self, model, row_inds, local_alignment, graph_dict, batch_index):
        zero = next(model.parameters()).sum()*0.
        if not self.active:
            return zero, dict(active=False, spatial_queries=0, time_update=False)
        py, nr = random.getstate(), np.random.get_state()
        devices = [next(model.parameters()).device.index] if next(model.parameters()).is_cuda else []
        try:
            with torch.random.fork_rng(devices=devices):
                # Hook owns a private seed set by its constructor wrapper below.
                local_seed = self.ablation_seed + int(batch_index)
                random.seed(local_seed); np.random.seed(local_seed % (2**32))
                torch.random.default_generator.manual_seed(local_seed)
                if devices:
                    with torch.cuda.device(devices[0]): torch.cuda.manual_seed(local_seed)
                s, n = self._spatial_loss(model, local_alignment, row_inds, zero.device) if self.spatial_weight else (zero, 0)
                t, stats = zero, {}
                run = bool(self.temporal_weight and batch_index % self.temporal_every == 0)
                if run: t, stats = self._time_loss(model, graph_dict, zero.device)
                return self.spatial_weight*s+self.temporal_weight*t, dict(active=True,
                    spatial_queries=n, spatial_loss=float(s.detach()),time_update=run,
                    time_loss=float(t.detach()),**stats)
        finally:
            random.setstate(py); np.random.set_state(nr)
    original = LocalAlignmentHook.__init__
    def init(self, *args, **kwargs):
        original(self, *args, **kwargs); self.ablation_seed=int(kwargs.get('seed', 0))
    LocalAlignmentHook.__init__ = init
    LocalAlignmentHook.loss = loss


def existing(path, contract, checkpoint='checkpoint', digest='checkpoint_sha256'):
    if not path.exists(): return None
    old = read(path)
    if not old['complete'] or old['contract'] != contract or sha(ROOT/old[checkpoint]) != old[digest]:
        raise ValueError(f'Completed run changed: {path}')
    return old


def upstream(city, arm, seed, mode, gpu):
    import torch
    contract=configuration(city,arm,seed,mode,gpu)
    folder=directory(city,arm,seed,mode)/'upstream'
    receipt=folder/'completed.json'
    if existing(receipt,contract): return read(receipt)
    if folder.exists(): raise FileExistsError(f'Incomplete upstream: preserve/rename {folder}')
    if mode=='formal':
        smoke=directory(city,arm,seed,'smoke')/'upstream/completed.json'
        if not existing(smoke,configuration(city,arm,seed,'smoke',gpu)):
            raise ValueError('Run matching upstream smoke before formal')
    cfg=contract['config']; folder.mkdir(parents=True)
    write(folder/'launch.json',contract)
    # Seed immediately before model construction in both random and pretrained arms.
    import libcity.utils as utils
    import libcity.pipeline.pipeline as pipeline
    native_factory=utils.get_model
    pipeline_factory=pipeline.get_model
    initial={}
    def factory(*args, **kwargs):
        seed_all(seed); model=native_factory(*args,**kwargs)
        initial['state_sha256']=state_sha(model)
        initial['features_sha256']=feature_sha(args[1] if len(args)>1 else kwargs['data_feature'])
        return model
    utils.get_model=factory
    pipeline.get_model=factory
    try:
        if arm=='random':
            import eval_upstream_final_v1 as context
            context.EXPERIMENT=f'{NAME}/{city}/{arm}/s{seed}/{mode}'
            ds,graph,make,identity=context.load_context(cfg,torch.device(f'cuda:{gpu}'))
            model=make(); checkpoint=folder/'random_initial.pt'
            torch.save(dict(model=model.state_dict(),epoch=-1),checkpoint)
            epoch=-1
        else:
            import run_upstream_joint_retrain_v1 as prior
            prior.install_selection(); install_local_loss()
            from libcity.executor.crossmodal_executor import CrossModalExecutor
            CrossModalExecutor._train_recall_select=train_fixed_epochs
            from libcity.pipeline import run_model
            run_model(task='trajectory_embedding',model_name='BERTCrossModalLM',dataset_name=city,
                saved_model=True,train=True,other_args=cfg)
            checkpoint=folder/cfg['exp_id']/f'model_cache/BERTCrossModalLM_{city}_best.tar'
            epoch=cfg['max_epoch']-1
    finally:
        utils.get_model=native_factory
        pipeline.get_model=pipeline_factory
    if not checkpoint.is_file(): raise FileNotFoundError(checkpoint)
    for other in ARMS:
        peer=directory(city,other,seed,mode)/'upstream/completed.json'
        if peer.exists():
            prior=read(peer)
            if (prior['initial']!=initial or prior['contract']['source_sha256']!=contract['source_sha256']
                    or prior['contract']['supervision_hashes']!=contract['supervision_hashes']):
                raise ValueError('Paired upstream initialization/data differ across arms')
    result=dict(complete=True,contract=contract,checkpoint=str(checkpoint.relative_to(ROOT)),
        checkpoint_sha256=sha(checkpoint),selected_epoch=epoch,initial=initial,test_access=False)
    write(receipt,result)
    return result


def context(city, arm, seed, mode, device):
    import torch
    import eval_upstream_final_v1 as shared
    receipt=read(directory(city,arm,seed,mode)/'upstream/completed.json')
    if not receipt['complete'] or receipt['test_access'] or receipt['contract']['code_sha256']!=engine():
        raise ValueError('Upstream receipt/code differs from frozen training contract')
    if receipt['contract']['source_sha256']!={s:sha(ROOT/f'raw_data/{city}/{city}_{s}.csv') for s in ('train','eval')}:
        raise ValueError('Train/dev sources changed after upstream training')
    if sha(ROOT/receipt['checkpoint'])!=receipt['checkpoint_sha256']: raise ValueError('Upstream checkpoint changed')
    shared.EXPERIMENT=f'{NAME}/{city}/{arm}/s{seed}/{mode}'
    ds,graph,factory,identity=shared.load_context(receipt['contract']['config'],device)
    if feature_sha(ds.get_data_feature())!=receipt['initial']['features_sha256']:
        raise ValueError('Road graph or vocabulary changed after upstream training')
    seed_all(seed); model=factory()
    if state_sha(model)!=receipt['initial']['state_sha256']:
        raise ValueError('Model factory initial state differs from upstream; verify seed/data architecture')
    shared.load_weights(model,dict(name='scratch_joint',checkpoint=receipt['checkpoint'],sha256=receipt['checkpoint_sha256']))
    identity.update(upstream_receipt_sha256=sha(directory(city,arm,seed,mode)/'upstream/completed.json'),
        checkpoint_sha256=receipt['checkpoint_sha256'])
    return model,ds,graph,identity


def settings(city,task):
    return dict(epochs=30 if task=='tte' else (80 if city=='bj' and task=='dp' else 50),
        patience=15 if city=='bj' and task=='dp' else 10,batch_size=64,eval_batch_size=32,
        learning_rate=2e-4,warmup=4,weight_decay=.01,clip_grad_norm=5.)


def paths(city,task):
    binary=city=='bj' and task=='cla'
    return {s:ROOT/(f'raw_data/BJ/BJ_data/BJ_{s}.csv' if binary else f'raw_data/{city}/{city}_{s}.csv')
        for s in ('train','eval','test')}


def loaders(data,ds,task,shuffle,seed):
    import torch
    from torch.utils.data import DataLoader
    import train_upstream_joint_downstream_v1 as base
    generator=torch.Generator().manual_seed(seed)
    return DataLoader(data,batch_size=64 if shuffle else 32,shuffle=shuffle,num_workers=0,
        generator=generator,collate_fn=partial(base.collate,task=task,pad_index=ds.vocab.pad_index))


def downstream(city,arm,seed,source_mode,task,mode,device):
    import numpy as np
    import torch
    import train_upstream_joint_downstream_v1 as base
    seed_all(seed)
    folder=directory(city,arm,seed,source_mode)/f'downstream/{task}/{mode}'
    source=paths(city,task); spec=settings(city,task)
    up=directory(city,arm,seed,source_mode)/'upstream/completed.json'
    contract=dict(city=city,arm=arm,seed=seed,source_mode=source_mode,task=task,settings=spec,
        upstream_receipt_sha256=sha(up),data_sha256={s:sha(source[s]) for s in ('train','eval')},
        code_sha256=engine(),selection='minimum dev batch32 RMSE' if task=='tte' else 'minimum dev cross entropy',
        adaptation='trajectory BERT + pooler + fresh linear head; no guard or fallback',test_access=False)
    receipt=folder/'completed.json'
    if existing(receipt,contract): return read(receipt)
    if folder.exists(): raise FileExistsError(f'Incomplete downstream: preserve/rename {folder}')
    if mode=='formal':
        smoke=read(folder.parent/'smoke/completed.json')
        if not smoke['complete'] or smoke['contract']!=contract: raise ValueError('Matching downstream smoke required')
    print(json.dumps(dict(phase='load_context',city=city,arm=arm,seed=seed,task=task,mode=mode,device=str(device))),flush=True)
    encoder,ds,graph,identity=context(city,arm,seed,source_mode,device)
    binary=city=='bj' and task=='cla'; mapping=None
    if task=='cla' and not binary:
        users=set()
        for split in ('train','eval'):
            with source[split].open(encoding='utf-8-sig',newline='') as f:
                users.update(r['usr_id'].strip() for r in csv.DictReader(f,delimiter=';'))
        if '' in users: raise ValueError('Empty class')
        mapping={u:i for i,u in enumerate(sorted(users))}
    train=base.TaskData(source['train'],ds.vocab,ds.seq_len,task,128 if mode=='smoke' else None,mapping,binary=binary)
    dev=base.TaskData(source['eval'],ds.vocab,ds.seq_len,task,64 if mode=='smoke' else None,mapping,binary=binary)
    if train.rides & dev.rides: raise ValueError('Train/dev duplicate trips')
    for data in (train,dev):
        if not len(data) or data.stats['skipped_short']: raise ValueError('Empty data or skipped samples')
        if task=='tte' and any(not math.isfinite(r[1]) or r[1]<1e-4 for r in data.rows): raise ValueError('Invalid TTE targets')
    if binary and mode=='formal' and any(set(d.stats['labels'])!={'0','1'} for d in (train,dev)):
        raise ValueError('Full binary train/dev need both classes')
    classes=(2 if binary else len(mapping)) if task=='cla' else max(ds.vocab.loc2index.values())+1
    if task=='tte': classes=1
    seed_all(seed)
    model=base.Adaptation(encoder,task,classes).to(device); model.binary_classification=binary
    optimizer=torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],lr=spec['learning_rate'],weight_decay=.01)
    from libcity.executor.scheduler import CosineLRScheduler
    scheduler=CosineLRScheduler(optimizer,t_initial=spec['epochs'],lr_min=1e-6,decay_rate=.1,
        warmup_t=4,warmup_lr_init=1e-6,t_in_epochs=True)
    train_loader=loaders(train,ds,task,True,seed); dev_loader=loaders(dev,ds,task,False,seed)
    folder.mkdir(parents=True)
    print(json.dumps(dict(phase='data_ready',city=city,arm=arm,seed=seed,task=task,mode=mode,
        train=train.stats,dev=dev.stats)),flush=True)
    write(folder/'protocol.json',dict(contract=contract,train=train.stats,dev=dev.stats,identity=identity,
        label_mapping=mapping,classes=classes,initial_model_sha256=state_sha(model)))
    history=[]; best=None; stale=0; updates=0
    before=next(encoder.bert.parameters()).detach().clone()
    for epoch in range(1 if mode=='smoke' else spec['epochs']):
        model.train(); running=0.; count=0
        for i,(x,mask,temporal,target,_) in enumerate(train_loader):
            if mode=='smoke' and i>=2: break
            optimizer.zero_grad(set_to_none=True)
            logits=model(x.to(device),mask.to(device),temporal.to(device),graph)
            loss=base.training_loss(logits,target.to(device).reshape(-1),task,'baseline',1.)/target.numel()
            if not torch.isfinite(loss): raise ValueError('Nonfinite loss')
            loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(),5.); optimizer.step()
            running+=loss.item()*target.numel(); count+=target.numel(); updates+=1
            if (i+1)%500==0: print(json.dumps(dict(phase='train',city=city,arm=arm,task=task,seed=seed,epoch=epoch,batches=i+1)),flush=True)
        metrics,predictions=base.evaluate(model,dev_loader,graph,device)
        score=metrics['author_style_batch_mean']['RMSE'] if task=='tte' else metrics['dev_loss']
        if not math.isfinite(score): raise ValueError('Nonfinite selection score')
        row=dict(epoch=epoch,dev=metrics,score=score,train_loss=running/count,optimizer_updates=updates)
        history.append(row); write(folder/'history.json',history)
        print(json.dumps(dict(city=city,arm=arm,task=task,seed=seed,**row)),flush=True)
        if best is None or score<best:
            best=score; stale=0
            torch.save(dict(model=model.state_dict(),epoch=epoch,contract=contract,metrics=metrics),folder/'best.pt')
            write(folder/'best_dev_predictions.json',predictions)
        else: stale+=1
        scheduler.step(epoch+1)
        if stale>=spec['patience']: break
    if mode=='smoke' and torch.equal(before,next(encoder.bert.parameters()).detach()): raise ValueError('Encoder did not update')
    pack=torch.load(folder/'best.pt',map_location='cpu',weights_only=False)
    result=dict(complete=True,contract=contract,checkpoint=str((folder/'best.pt').relative_to(ROOT)),
        checkpoint_sha256=sha(folder/'best.pt'),selected_epoch=pack['epoch'],metrics=pack['metrics'],
        optimizer_updates=updates,test_access=False)
    write(receipt,result)
    return result


def test(city,arm,seed,task,device):
    import torch
    import train_upstream_joint_downstream_v1 as base
    folder=directory(city,arm,seed,'formal')/f'downstream/{task}'
    receipt=read(folder/'formal/completed.json'); protocol=read(folder/'formal/protocol.json')
    contract=receipt['contract']; source=paths(city,task)
    if sha(ROOT/receipt['checkpoint'])!=receipt['checkpoint_sha256']: raise ValueError('Downstream weight hash mismatch')
    provenance=dict(receipt_sha256=sha(folder/'formal/completed.json'),source_sha256=sha(source['test']),engine=engine())
    if provenance['source_sha256'] in contract['data_sha256'].values(): raise ValueError('Test equals training/dev source')
    if contract['code_sha256']!=engine() or contract['upstream_receipt_sha256']!=sha(directory(city,arm,seed,'formal')/'upstream/completed.json'):
        raise ValueError('Training code or upstream receipt changed before test')
    out=folder/'test'; dest=out/'completed.json'
    if dest.exists():
        result=read(dest)
        if result['provenance']!=provenance or result['predictions_sha256']!=sha(out/'predictions.json'):
            raise ValueError('Existing test changed')
        return result
    if out.exists(): raise FileExistsError(f'Incomplete test: preserve/rename {out}')
    encoder,ds,graph,identity=context(city,arm,seed,'formal',device)
    if identity!=protocol['identity']: raise ValueError('Test context changed')
    model=base.Adaptation(encoder,task,protocol['classes']).to(device)
    model.binary_classification=city=='bj' and task=='cla'
    pack=torch.load(ROOT/receipt['checkpoint'],map_location='cpu',weights_only=False)
    if pack['contract']!=contract or pack['epoch']!=receipt['selected_epoch']: raise ValueError('Selected checkpoint metadata mismatch')
    model.load_state_dict(pack['model'],strict=True); model.requires_grad_(False)
    data=base.TaskData(source['test'],ds.vocab,ds.seq_len,task,label_mapping=protocol['label_mapping'],binary=model.binary_classification)
    if not len(data) or data.stats['skipped_short']: raise ValueError('Invalid test population')
    # Do not silently accept identical trips across splits.
    for split in ('train','eval'):
        other=base.TaskData(source[split],ds.vocab,ds.seq_len,task,label_mapping=protocol['label_mapping'],binary=model.binary_classification)
        if data.rides & other.rides: raise ValueError(f'Test/{split} duplicate trips')
        del other
    batches=[0]
    def progress(module,inputs,output):
        batches[0]+=1
        if batches[0]%200==0:
            print(json.dumps(dict(phase='test_progress',city=city,arm=arm,seed=seed,task=task,batches=batches[0])),flush=True)
    model.register_forward_hook(progress)
    print(json.dumps(dict(phase='test_start',city=city,arm=arm,seed=seed,task=task,rows=len(data))),flush=True)
    metrics,pred=base.evaluate(model,loaders(data,ds,task,False,seed),graph,device)
    metrics['loss']=metrics.pop('dev_loss')
    write(out/'predictions.json',pred)
    result=dict(complete=True,city=city,arm=arm,seed=seed,task=task,split='test',test_access=True,
        training_performed=False,selected_epoch=receipt['selected_epoch'],metrics=metrics,data_stats=data.stats,
        provenance=provenance,predictions_sha256=sha(out/'predictions.json'),
        limitations=['Own splits; not strict MetaTRL reproduction','Previously inspected test; exploratory ablation'])
    write(dest,result)
    write(ROOT/f'log2/{NAME}/{city}/{arm}/s{seed}/test/{task}.json',result)
    return result


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--city',choices=('bj','porto'),required=True)
    p.add_argument('--arm',choices=tuple(ARMS),required=True)
    p.add_argument('--seed',type=int,choices=SEEDS,default=SEEDS[0])
    p.add_argument('--gpu-id',type=int,default=0)
    p.add_argument('--mode',choices=('preflight','smoke','formal','test'),required=True)
    p.add_argument('--stage',choices=('upstream','downstream','all'),default='all')
    a=p.parse_args(); os.chdir(ROOT)
    if a.mode=='preflight':
        configuration(a.city,a.arm,a.seed,'formal',a.gpu_id)
        for task in ('cla','tte','dp'):
            for path in paths(a.city,task).values():
                if not path.is_file(): raise FileNotFoundError(path)
        print('Preflight source files/label hashes checked; test contents not read'); return
    import torch
    if not torch.cuda.is_available(): raise RuntimeError('Server GPU required for smoke/formal/test')
    device=torch.device(f'cuda:{a.gpu_id}')
    if a.mode in ('smoke','formal') and a.stage in ('upstream','all'):
        upstream(a.city,a.arm,a.seed,a.mode,a.gpu_id)
        import gc
        gc.collect(); torch.cuda.empty_cache()
    if a.stage in ('downstream','all'):
        source_mode='smoke' if a.mode=='smoke' else 'formal'
        for task in ('cla','tte','dp'):
            if a.mode in ('smoke','formal'):
                downstream(a.city,a.arm,a.seed,source_mode,task,'smoke',device)
            if a.mode=='formal': downstream(a.city,a.arm,a.seed,source_mode,task,'formal',device)
            if a.mode in ('formal','test'): test(a.city,a.arm,a.seed,task,device)
            torch.cuda.empty_cache()


if __name__=='__main__': main()
