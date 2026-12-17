"""Frozen dev verification then full-test comparison of three upstream models.

Run from START. No training entry, optimizer, local-supervision loader or
augmented trajectory cache is used. Final output is isolated in log2/cache2.
"""

import argparse

import ast

from collections import Counter

import csv

import datetime

from decimal import Decimal

import hashlib

import json

import logging

import os

from pathlib import Path

import sys

sys.dont_write_bytecode=True

os.environ.setdefault('USE_TF','0')

os.environ.setdefault('HF_HUB_OFFLINE','1')

os.environ.setdefault('TRANSFORMERS_OFFLINE','1')

ROOT = Path(__file__).resolve().parents[1]

sys.path.insert(0,str(ROOT))

import numpy as np

import torch

EXPERIMENT = 'upstream_final_test_v1_20261119'

MANIFEST = ROOT / f'cache2/{EXPERIMENT}/frozen_manifest.json'

def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''): h.update(b)
    return h.hexdigest()

def features(rows,vocab,seq_len):
    """Mirror clean BaseDataset inputs: [CLS,roads], UTC calendars, absolute dt."""
    tensors=[]; unknown=0; total=0
    for r in rows:
        prefix=getattr(vocab,'city_prefix',None)
        ids=[vocab.loc2index.get(f'{prefix}_{x}' if prefix is not None else x,vocab.unk_index) for x in r['roads']]
        unknown+=sum(x==vocab.unk_index for x in ids); total+=len(ids)
        user=int(r['user']) if r['user'].lstrip('-').isdigit() else r['user']
        u=vocab.usr2index.get(user,vocab.unk_index)
        ts=r['times']; pad=vocab.pad_index
        data=[[vocab.sos_index,int(ts[0]),pad,pad,u]]
        for loc,t in zip(ids,ts):
            dt=datetime.datetime.fromtimestamp(t,datetime.timezone.utc)
            data.append([loc,int(t),dt.hour*60+dt.minute+1,dt.weekday()+1,u])
        tensors.append(torch.tensor(data[:seq_len],dtype=torch.long))
    return tensors,dict(unknown_road_tokens=unknown,total_road_tokens=total,
                        unknown_fraction=unknown/max(1,total))

def load_context(cfg,device):
    from libcity.config import ConfigParser
    from libcity.data.dataset.base_dataset import BaseDataset
    from libcity.utils import get_model
    cfg=dict(cfg)
    cfg.update(train=False,saved_model=False,gpu=device.type=='cuda',gpu_id=device.index or 0,
        device=device,skip_test_loading=True,num_workers=0,
        cache_root=str(ROOT/f'cache2/{EXPERIMENT}/context'),
        log_dir=str(ROOT/f'log2/{EXPERIMENT}'),resume_path=None,resume_training_state=False)
    # Graph loader may generate this cache in raw_data. Require existing graph
    # cache so this read-only evaluation cannot write new artifacts there.
    name=cfg['roadnetwork']+'_node_features'
    if cfg.get('append_degree2gcn',True): name+='_degree'
    graph_cache=ROOT/f"raw_data/{cfg['roadnetwork']}/{name}_shared.npy"
    if cfg.get('add_gat',True) and not graph_cache.is_file():
        raise FileNotFoundError(f'Existing training graph cache required: {graph_cache}')
    region_cache=graph_cache.parent/f"{cfg['roadnetwork']}_regions_256.npy"
    if not region_cache.is_file():
        raise FileNotFoundError(f'Existing training region cache required: {region_cache}')
    config=ConfigParser('trajectory_embedding','BERTCrossModalLM',cfg['dataset'],saved_model=False,train=False,other_args=cfg)
    ds=BaseDataset(config)  # graph and vocabulary only; no get_data()
    feat=ds.get_data_feature()
    graph={k:feat[k].to(device) if torch.is_tensor(feat.get(k)) else feat.get(k)
           for k in ('node_features','edge_index','loc_trans_prob')}
    def factory(): return get_model(config,feat).to(device)
    identity=dict(vocab_sha256=sha(ds.vocab_path),graph_cache_sha256=sha(graph_cache),
        region_cache_sha256=sha(region_cache),
        graph_tensor_sha256={k:hashlib.sha256(v.detach().cpu().numpy().tobytes()).hexdigest()
                            for k,v in graph.items() if torch.is_tensor(v)})
    return ds,graph,factory,identity

def load_weights(model,entry):
    path=ROOT/entry['checkpoint']
    if sha(path)!=entry['sha256']: raise ValueError(f'Checkpoint hash mismatch: {path}')
    pack=torch.load(path,map_location='cpu',weights_only=False)
    state=pack['model'].state_dict() if hasattr(pack['model'],'state_dict') else pack['model']
    incompat=model.load_state_dict(state,strict=False)
    if any(not k.startswith('local_phrase_interval_head.') for k in incompat.missing_keys):
        raise ValueError(f'Active weights missing: {incompat}')
    if any(not (k=='candidate_bias' or k.startswith(('traj_token_proj.','mask_l_by_city.'))) for k in incompat.unexpected_keys):
        raise ValueError(f'Unexpected checkpoint architecture: {incompat}')
    if entry['name']=='scratch_joint' and (incompat.missing_keys or incompat.unexpected_keys):
        raise ValueError('Scratch model requires strict complete state')
    del pack,state
    # Frozen SBERT is deliberately outside historical checkpoint state_dict.
    st=model.text_encoder._st_holder[0]
    if not model.freeze_text_encoder or any(p.requires_grad for p in st.parameters()):
        raise ValueError('Expected frozen pretrained text backbone')
    h=hashlib.sha256()
    for k,v in sorted(st.state_dict().items()):
        h.update(k.encode()); h.update(v.detach().cpu().contiguous().numpy().tobytes())
    return dict(missing_inactive_local_head=incompat.missing_keys,
                omitted_inactive_heads=incompat.unexpected_keys,frozen_sbert_sha256=h.hexdigest())

