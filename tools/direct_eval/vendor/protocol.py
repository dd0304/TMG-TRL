"""Frozen direct-test protocol and pure metrics. No model imports."""
import ast
import csv
import hashlib
import json
import math
import statistics
from collections import Counter, defaultdict
from pathlib import Path
from common import canonical_id, sha

NAME = 'frozen_direct_test_v1_20261215'
SEEDS = (20261119, 20261120, 20261121)
ARMS = ('g', 'gs', 'gt', 'gst')
EPS = 1e-8
PROTOCOL = dict(version=NAME, epoch=46, train=False, seeds=SEEDS, arms=ARMS,
    isolation='Exclude every exact visible road sequence present in raw train/eval, plus identical trip fingerprints. No claim of 95-percent LCS family isolation.',
    spatial_max_routes=2000, spatial_selection='one deterministic trip per route; hash-select at most 2000 routes; all eligible predecessor questions',
    spatial_candidates='all maximal same-category runs; at least one positive and one negative; hash order independent of gold',
    spatial_gold='structured road-map rule labels, not independent human gold',
    spatial_k=[1,3,5], tie_tolerance=EPS,
    spatial_ties='primary stable hash-order tie break; expected hit/coverage averaged over cutoff ties also reported',
    temporal_primary='existing strict real-trip swapped-duration construction, unchanged native thresholds, one pair per route',
    temporal_secondary='one actual-duration pair per other route, total relative difference<=0.10, front fraction gap>=0.10, equal rounded text totals, different users',
    temporal_score='sum of first/second half phrase-interval scores; no full-text substitute',
    temporal_ties='half credit for ties, fixed absolute tolerance 1e-8',
    interventions=['original','unified_time','swapped_time','identical_input'],
    unified_time='copy trip A complete timestamps to B; user IDs retained; report remaining non-time tensor differences',
    swapped_time='exchange complete timestamp arrays, regenerate calendars and temporal matrices; retain other inputs; score against swapped gold',
    interpretation='full-time intervention changes departure, total and local rhythm jointly; responsiveness alone is not correct matching',
    test_history='user-reviewed provenance required before opening test sources',
    selection='fixed epoch46; never change thresholds based on test outcomes',
    downstream='historical classification/TTE/DP results unchanged')


def digest(obj):
    return hashlib.sha256(json.dumps(obj,sort_keys=True,separators=(',',':')).encode()).hexdigest()


def route_hash(roads):
    return digest(list(roads))


def visible_hash(roads):
    return route_hash(roads[:127])


def trip_hash(r):
    # IDs can restart in each split; identity uses actual observations instead.
    return digest([r['roads'],r['times'],r['user']])


def iter_raw(path, counters):
    seen=set()
    with Path(path).open(encoding='utf-8-sig',newline='') as f:
        reader=csv.DictReader(f,delimiter=';')
        required={'id','path','tlist','usr_id'}
        if not required.issubset(reader.fieldnames or []): raise ValueError('Missing raw CSV columns')
        for line in reader:
            key=canonical_id(line['id'])
            if key in seen: raise ValueError('Duplicate normalized source ID: '+key)
            seen.add(key)
            try:
                roads=ast.literal_eval(line['path'])
                times=[float(t) for t in ast.literal_eval(line['tlist'])]
                if not isinstance(roads,(list,tuple)) or not roads or any(type(x) is not int or x<0 for x in roads):
                    raise ValueError('Invalid road IDs')
                if len(roads)!=len(times) or not all(math.isfinite(x) for x in times): raise ValueError('Invalid timestamps')
                if any(a>b for a,b in zip(times,times[1:])): raise ValueError('Decreasing times')
                length=float(line.get('length') or 0)
                if not math.isfinite(length): length=0.
                row=dict(row_id=key,roads=list(roads),times=times,user=canonical_id(line['usr_id']),length=length)
            except (ValueError,TypeError,SyntaxError):
                counters['invalid_rows']+=1
                continue
            counters['valid_rows']+=1
            yield row


def time_native_row(r):
    n=len(r['roads']); ts=r['times']; m=n//2
    if not 8<=n<=127 or ts[-1]-ts[0]<180: return None
    if r['roads'].count(r['roads'][m])>1: return None
    if max(ts[m]-ts[m-1],ts[m+1]-ts[m])>60: return None
    front,back=ts[m]-ts[0],ts[-1]-ts[m]
    if min(front,back)<60: return None
    return dict(row_id=r['row_id'],user_id=r['user'],roads=r['roads'],length=r['length'],
                duration_seconds=front+back,front_seconds=front,back_seconds=back)


def secondary_pair(rows, city, native):
    best=None
    for i,a in enumerate(rows):
        for b in rows[i+1:]:
            if a['user_id']==b['user_id'] or native.rel_diff(a['duration_seconds'],b['duration_seconds'])>.10: continue
            if city=='bj' and (min(a['length'],b['length'])<=0 or native.rel_diff(a['length'],b['length'])>.10): continue
            if abs(a['front_seconds']/a['duration_seconds']-b['front_seconds']/b['duration_seconds'])<.10: continue
            va=[native.round_minute(a[x+'_seconds']) for x in ('front','back')]
            vb=[native.round_minute(b[x+'_seconds']) for x in ('front','back')]
            if sum(va)!=sum(vb) or va==vb: continue
            key=(native.rel_diff(a['duration_seconds'],b['duration_seconds']),a['row_id'],b['row_id'])
            item=dict(city=city,route_sha256=route_hash(a['roads']),source_row_a=a['row_id'],source_row_b=b['row_id'])
            item['case_id']=digest([city,'secondary',item['route_sha256'],a['row_id'],b['row_id']])
            for c,r,vs in zip('ab',(a,b),(va,vb)):
                item['total_'+c+'_seconds']=r['duration_seconds']
                for part,val in zip(('front','back'),vs): item[f'target_{c}_{part}_minutes']=val
            if best is None or key<best[0]: best=(key,item)
    return None if best is None else best[1]


def spatial_questions(city,r,highway,names):
    classes=[highway.get(x) for x in r['roads']]
    if any(x is None for x in classes): return []
    runs=[]; s=0
    for i in range(1,len(classes)+1):
        if i==len(classes) or classes[i]!=classes[s]:
            runs.append((classes[s],s,i,classes[s-1] if s else None)); s=i
    out=[]
    for a,b in sorted({(prev,c) for c,s,e,prev in runs if prev is not None}):
        candidates=[[s,e] for c,s,e,prev in runs if c==b]
        positives=[[s,e] for c,s,e,prev in runs if c==b and prev==a]
        if len(candidates)==len(positives): continue
        qid=digest([city,route_hash(r['roads']),a,b])
        candidates.sort(key=lambda interval:digest([qid,interval]))
        out.append(dict(case_id=qid,city=city,row_id=r['row_id'],route_sha256=route_hash(r['roads']),
            class_a=a,class_b=b,query=f'Which {names.get(b,f"road class {b}")} road stretch occurs immediately after a {names.get(a,f"road class {a}")} road stretch?',
            candidate_intervals=candidates,positive_intervals=positives,
            label_state='multiple' if len(positives)>1 else 'unique'))
    return out


def ranked_metrics(scores,positive_indices):
    if not scores or not all(math.isfinite(x) for x in scores): raise ValueError('Invalid interval scores')
    pos=set(positive_indices); n=len(scores)
    if not pos or not pos.issubset(set(range(n))): raise ValueError('Invalid positives')
    # Candidate order is a fixed hash order, never positives-first.
    order=sorted(range(n),key=lambda i:-scores[i])
    top=[i for i in range(n) if scores[order[0]]-scores[i]<=EPS]
    result=dict(hit_at_1=float(order[0] in pos),expected_hit_at_1=len(pos.intersection(top))/len(top),
                top_tie_rate=float(len(top)>1),random_hit_at_1=len(pos)/n)
    for k in PROTOCOL['spatial_k']:
        k=min(k,n); cutoff=scores[order[k-1]]
        fixed={i for i in range(n) if scores[i]>cutoff+EPS}
        tied={i for i in range(n) if abs(scores[i]-cutoff)<=EPS}
        slots=k-len(fixed)
        good=len(tied&pos); bad=len(tied)-good
        expected_coverage=(len(fixed&pos)+slots*good/len(tied))/len(pos)
        prob_none=0. if slots>bad else math.comb(bad,slots)/math.comb(len(tied),slots)
        expected_hit=1. if fixed&pos else 1.-prob_none
        selected=set(order[:k])
        # Values are addressed by requested K, including K greater than n.
        for requested in [x for x in PROTOCOL['spatial_k'] if min(x,n)==k]:
            result[f'hit_at_{requested}']=float(bool(selected&pos))
            result[f'positive_recall_at_{requested}']=len(selected&pos)/len(pos)
            result[f'expected_hit_at_{requested}']=expected_hit
            result[f'expected_positive_recall_at_{requested}']=expected_coverage
    return result


def time_metrics(m,swapped=False):
    if swapped: m=[m[1],m[0]]
    (a,b),(c,d)=m
    def h(x): return 1. if x>EPS else 0. if x < -EPS else .5
    margin=a+d-b-c
    return dict(trip_to_text_acc=(h(a-b)+h(d-c))/2,text_to_trip_acc=(h(a-c)+h(d-b))/2,
        assignment_acc=h(margin),assignment_margin=margin,absolute_assignment_margin=abs(margin),
        assignment_tie_rate=float(abs(margin)<=EPS),mean_row_score_gap=(abs(a-c)+abs(b-d))/2)


def aggregate(rows):
    if not rows: return dict(cases=0,routes=0,pair_or_query_mean=None,route_macro=None)
    byroute=defaultdict(list)
    for r in rows: byroute[r['route_sha256']].append(r['metrics'])
    def mean_metric(items,k):
        vals=[x[k] for x in items if x.get(k) is not None]
        return statistics.mean(vals) if vals else None
    keys=sorted({k for r in rows for k in r['metrics']})
    raw=[r['metrics'] for r in rows]
    route_values={k:[mean_metric(g,k) for g in byroute.values()] for k in keys}
    return dict(cases=len(rows),routes=len(byroute),pair_or_query_mean={k:mean_metric(raw,k) for k in keys},
        route_macro={k:statistics.mean([x for x in v if x is not None]) if any(x is not None for x in v) else None for k,v in route_values.items()},
        nonmissing_counts={k:sum(x.get(k) is not None for x in raw) for k in keys})
