"""
One-off script to precompute the (vocab_size,) KMeans region label cache.
Run ONCE on the server before bash run_bj_v8.sh, so the training process
never has to import sklearn / OpenBLAS — that combo segfaults on this box
(precompiled NUM_THREADS exceeded vs 224-core host).

Usage:
    OPENBLAS_NUM_THREADS=4 python build_region_cache.py --dataset bj
    OPENBLAS_NUM_THREADS=4 python build_region_cache.py --dataset porto

Output: raw_data/{roadnetwork}/{roadnetwork}_regions_256.npy
"""
import os
# Cap threads BEFORE numpy/sklearn import. This is what avoids the segfault.
os.environ.setdefault('OPENBLAS_NUM_THREADS', '4')
os.environ.setdefault('OMP_NUM_THREADS', '4')
os.environ.setdefault('MKL_NUM_THREADS', '4')

import argparse
import json
import numpy as np
import pandas as pd

parser = argparse.ArgumentParser()
parser.add_argument('--dataset', type=str, default='bj', choices=['bj', 'porto'])
parser.add_argument('--n_regions', type=int, default=256)
args = parser.parse_args()

if args.dataset == 'bj':
    roadnetwork = 'bj_roadmap_edge_bj_True_1_merge'
    geo_file    = 'bj_roadmap_edge_bj_True_1_merge_withdegree'
    vocab_path  = 'raw_data/vocab_bj_True_1_merge.pkl'
else:
    roadnetwork = 'porto_roadmap_edge_porto_True_1_merge'
    geo_file    = 'porto_roadmap_edge_porto_True_1_merge_withdegree'
    vocab_path  = 'raw_data/vocab_porto_True_1_merge.pkl'

data_path = './raw_data/{}/'.format(roadnetwork)
geo = pd.read_csv(data_path + geo_file + '.geo')
print('Loaded {} roads from {}.geo'.format(len(geo), geo_file))

# Replicate _build_coord_table's normalization to keep KMeans input identical
# to what BERT will see later (so labels and coords agree).
import pickle
with open(vocab_path, 'rb') as f:
    vocab = pickle.load(f)
vocab_size = vocab.vocab_size
print('vocab_size =', vocab_size)

# Build per-vocab normalized coords.
geo_ids = list(geo['geo_id'])
geo_to_ind = {g: i for i, g in enumerate(geo_ids)}
ind_to_geo = {i: g for i, g in enumerate(geo_ids)}

coords = np.zeros((vocab_size, 2), dtype=np.float32)
parsed = []
lats, lons = [], []
for s in geo['coordinates'].tolist():
    try:
        pts = json.loads(s) if isinstance(s, str) else s
        arr = np.asarray(pts, dtype=np.float32)
        lon = float(arr[:, 0].mean())
        lat = float(arr[:, 1].mean())
        parsed.append((lon, lat))
        lons.append(lon); lats.append(lat)
    except Exception:
        parsed.append(None)

lon_min, lon_max = min(lons), max(lons)
lat_min, lat_max = min(lats), max(lats)
lon_rng = max(lon_max - lon_min, 1e-6)
lat_rng = max(lat_max - lat_min, 1e-6)

for ind, p in enumerate(parsed):
    if p is None:
        continue
    geo_id = ind_to_geo[ind]
    encoded = vocab.loc2index.get(geo_id, vocab.unk_index)
    lon, lat = p
    coords[encoded, 0] = (lat - lat_min) / lat_rng
    coords[encoded, 1] = (lon - lon_min) / lon_rng

print('Running KMeans (n_regions={}) on {} road centers'.format(
    args.n_regions, vocab_size))

# n_init=4 keeps it fast; random_state=0 for reproducibility.
from sklearn.cluster import KMeans
km = KMeans(n_clusters=args.n_regions, n_init=4, random_state=0)
labels = km.fit_predict(coords).astype(np.int64)

out_path = data_path + '{}_regions_{}.npy'.format(roadnetwork, args.n_regions)
np.save(out_path, labels)
print('Saved {} labels to {}'.format(len(labels), out_path))
print('Done. Now run: bash run_bj_v8.sh gpu')
