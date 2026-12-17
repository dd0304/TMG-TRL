"""Fresh three-objective upstream training on the project's own BJ/Porto splits."""

import argparse

import hashlib

import json

import os

from pathlib import Path

import sys

sys.dont_write_bytecode=True

os.environ.setdefault('USE_TF','0')

ROOT=Path(__file__).resolve().parents[1]

sys.path.insert(0,str(ROOT))

EXPERIMENT='upstream_joint_retrain_v1_20261119'

def training_metrics(sim):
    """Paper-code pessimistic ties, both directions; names retained for hooks."""
    import torch
    result={}
    for name,scores in [('traj_to_text',sim),('text_to_traj',sim.T)]:
        gold=scores.diagonal()[:,None]
        ranks=(scores>=gold).sum(1).double()
        for k in (1,5,10,50):
            result[f'{name}_r{k}']=(ranks<=k).double().mean().item()
        result[f'{name}_mrr']=(1/ranks).mean().item()
        result[f'{name}_mrr10']=torch.where(ranks<=10,1/ranks,0).mean().item()
        for k in (1,5,10):
            result[f'{name}_ndcg{k}']=torch.where(ranks<=k,1/torch.log2(ranks+1),0).mean().item()
        result[f'{name}_tie_queries']=int(((scores==gold).sum(1)>1).sum())
    return result

def install_selection():
    from libcity.executor.crossmodal_executor import CrossModalExecutor
    CrossModalExecutor._bidirectional_retrieval_metrics=staticmethod(training_metrics)
    original=CrossModalExecutor._recall1_from_collected
    def primary(self,*args,**kwargs):
        original(self,*args,**kwargs)
        return self.last_recall_metrics['text_to_traj_r1']
    CrossModalExecutor._recall1_from_collected=primary
    # Prevent misleading legacy log labels in this isolated training process.
    import logging
    class Labels(logging.Filter):
        def filter(self,record):
            if isinstance(record.msg,str):
                record.msg=record.msg.replace('Recall@1_traj2text','Recall@1_text2traj')
            return True
    for handler in logging.getLogger().handlers:handler.addFilter(Labels())

def prepare(city,gpu,mode,seed):
    cfg=json.loads((ROOT/f'config/local_alignment_scratch_v1/{city}.json').read_text(encoding='utf8'))
    labels=Path(os.environ.get('TMG_SUPERVISION_ROOT', str(ROOT/'data/supervision')))/city
    source=json.loads((labels/'data_manifest.json').read_text(encoding='utf8'))
    hashes={}
    for kind in ('spatial_train','spatial_eval','time_train','time_eval'):
        path=labels/f'{kind}.jsonl';digest=hashlib.sha256(path.read_bytes()).hexdigest()
        if digest!=source['output_hashes'][path.name]:raise ValueError(f'Supervision changed: {path}')
        cfg[f'local_alignment_{kind}']=str(path);hashes[path.name]=digest
    tag=f'{EXPERIMENT}_{city}_{mode}_s{seed}'
    cfg.update(max_epoch=1 if mode=='smoke' else 50,lr_T_max=50,
        gpu=True,gpu_id=gpu,seed=seed,exp_id=tag,
        cache_root=str(ROOT/f'cache2/{EXPERIMENT}/{city}'),
        log_dir=str(ROOT/f'log2/{EXPERIMENT}/{city}'),
        initial_ckpt=None,pretrain_path=None,resume_path=None,resume_training_state=False,
        pretrain_road_emb=None,load_node2vec=False,local_alignment_from_scratch=True,
        local_alignment_enabled=True,local_alignment_clean_global=True,local_alignment_arm='joint_local',
        freeze_text_encoder=True,text_encoder_random_init=False,
        skip_test_loading=True,num_workers=0,smoke_batches=2 if mode=='smoke' else 0,
        local_alignment_temporal_every=1 if mode=='smoke' else 16,
        local_alignment_spatial_weight=.5,local_alignment_temporal_weight=1.,
        select_best_by_recall=True,use_early_stop=False,maxsim_test_subset_size=3000,
        maxsim_test_subset_seed=20261028,load_best_epoch=True)
    return cfg,hashes

