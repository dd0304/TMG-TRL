"""Frozen checkpoint inference only. No optimizer, train loop or backward entry."""

import argparse

from collections import Counter, defaultdict

import csv

import hashlib

import json

import os

from pathlib import Path

import statistics

import sys

import tarfile

from datetime import datetime, timezone

sys.dont_write_bytecode=True

os.environ.setdefault('USE_TF','0')

os.environ.setdefault('HF_HUB_OFFLINE','1')

os.environ.setdefault('TRANSFORMERS_OFFLINE','1')

HERE=Path(__file__).resolve().parent

ROOT=Path.cwd().resolve()

sys.path[:0]=[str(ROOT/'scripts'),str(ROOT)]

from common import read,dump,sha,receipt,source,canonical_id,csv_write

from protocol import *

OUT=ROOT/'log2/write'/NAME

CACHE=ROOT/'cache2'/NAME

def write_jsonl(path,rows):
    with Path(path).open('w',encoding='utf8') as f:
        for row in rows: f.write(json.dumps(row,ensure_ascii=False,allow_nan=False)+'\n')

def read_jsonl(path):
    with Path(path).open(encoding='utf-8-sig') as f: return [json.loads(x) for x in f if x.strip()]

def spatial_eval(model,graph,vocab,seq_len,raw,questions,shared,torch,device):
    from legacy_time import make_inputs
    results=[]
    byrow=defaultdict(list)
    for q in questions: byrow[q['row_id']].append(q)
    for idx,(key,qs) in enumerate(byrow.items()):
        row=raw[key]
        x,mask,temporal=make_inputs([row,row],vocab,seq_len,device,shared,torch)
        _,tokens=model._encode_traj(x[:1],mask[:1],temporal[:1],[],graph,output_hidden_states=False,return_tokens=True)
        tokens=tokens[:,1:]
        for q in qs:
            intervals=torch.tensor([q['candidate_intervals']],dtype=torch.long,device=device)
            phrase=model.text_encoder([q['query']])
            scores=model.local_phrase_interval_head.score(tokens,phrase,intervals)[0].detach().cpu().tolist()
            pos=[i for i,interval in enumerate(q['candidate_intervals']) if interval in q['positive_intervals']]
            results.append(dict(case_id=q['case_id'],route_sha256=q['route_sha256'],label_state=q['label_state'],
                row_id=key,query=q['query'],candidate_intervals=q['candidate_intervals'],positive_intervals=q['positive_intervals'],scores=scores,positive_indices=pos,metrics=ranked_metrics(scores,pos)))
        if idx%100==0: print('SPATIAL',idx+1,'/',len(byrow),flush=True)
    return results

def temporal_eval(model,graph,vocab,seq_len,raw,pairs,shared,torch,device):
    from legacy_time import evaluate_pair,make_inputs
    results=[]
    for idx,label in enumerate(pairs):
        rows=[raw[canonical_id(label['source_row_'+k])] for k in 'ab']
        matrices={}
        modified=[dict(r,times=list(r['times'])) for r in rows]
        modified[1]['times']=list(modified[0]['times'])
        ux,um,ut=make_inputs(modified,vocab,seq_len,device,shared,torch)
        remaining=dict(non_time_road_channel_diff=bool((ux[0,:,0]!=ux[1,:,0]).any().item()),
            non_time_user_channel_diff=bool((ux[0,:,4]!=ux[1,:,4]).any().item()),
            mask_diff=not torch.equal(um[0],um[1]),time_channels_identical=torch.equal(ux[0,:,1:4],ux[1,:,1:4]),
            temporal_matrix_identical=torch.equal(ut[0],ut[1]),raw_user_diff=rows[0]['user']!=rows[1]['user'])
        for control in PROTOCOL['interventions']:
            scored=evaluate_pair(model,graph,vocab,seq_len,rows,label,control,shared,torch,device)
            mat=scored['scores'];matrices[control]=mat
            # Unified/identical inputs are controls, not forced correct-label accuracy.
            values=time_metrics(mat,swapped=control=='swapped_time')
            if control in ('unified_time','identical_input'):
                for key in ('trip_to_text_acc','text_to_trip_acc','assignment_acc'): values.pop(key)
            if control=='identical_input' and values['mean_row_score_gap']>1e-5: raise ValueError('Identical-input consistency failure')
            results.append(dict(case_id=label['case_id'],route_sha256=label['route_sha256'],subset=label['subset'],
                control=control,source_row_a=label['source_row_a'],source_row_b=label['source_row_b'],scores=mat,components=scored['components'],metrics=values,
                identical_inputs=scored['identical_inputs'],input_sha256=scored['input_sha256'],unified_other_inputs=remaining))
        def margin(m): return m[0][0]+m[1][1]-m[0][1]-m[1][0]
        before=margin(matrices['original']);after=margin(matrices['swapped_time'])
        swap=results[-2]
        swap['metrics']['preference_flip_rate']=float(before*after<0) if abs(before)>EPS and abs(after)>EPS else None
        swap['metrics']['flip_evaluable_rate']=float(abs(before)>EPS and abs(after)>EPS)
        swap['metrics']['row_swap_max_error']=max(abs(matrices['original'][1-i][j]-matrices['swapped_time'][i][j]) for i in range(2) for j in range(2))
        if idx%25==0: print('TEMPORAL',idx+1,'/',len(pairs),flush=True)
    return results

