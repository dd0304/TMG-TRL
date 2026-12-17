import os
import json
import numpy as np
from torch.utils.data import Dataset
from tqdm import tqdm
import torch
import datetime
import pickle
import pandas as pd
import scipy.sparse as sp
from logging import getLogger
from torch.utils.data import DataLoader
from libcity.data.dataset import AbstractDataset, WordVocab


class BaseDataset(AbstractDataset):
    def __init__(self, config):
        self.logger = getLogger()
        self.config = config
        self.dataset = self.config.get('dataset', '')
        self.max_train_size = self.config.get('max_train_size', None)
        self.batch_size = self.config.get('batch_size', 64)
        self.num_workers = self.config.get('num_workers', 0)
        self.vocab_path = self.config.get('vocab_path', None)
        road_vocab_path = self.config.get('road_vocab_path', None)
        if road_vocab_path is not None:
            self.vocab_path = road_vocab_path
        self.baseline_bert = self.config.get('baseline_bert', False)
        self.baseline_tf = self.config.get('baseline_tf', False)
        self.min_freq = self.config.get('min_freq', 1)
        self.merge = self.config.get('merge', True)
        if self.vocab_path is None:
            self.vocab_path = 'raw_data/vocab_{}_True_{}.pkl'.format(self.dataset, self.min_freq)
            if self.merge:
                self.vocab_path = 'raw_data/vocab_{}_True_{}_merge.pkl'.format(self.dataset, self.min_freq)
        if self.baseline_bert:
            self.vocab_path = self.vocab_path[:-4]
            self.vocab_path += '_eos.pkl'
        self.seq_len = self.config.get('seq_len', 512)
        self.add_cls = self.config.get('add_cls', True)
        self.usr_num = 0
        self.vocab_size = 0
        self.vocab = None
        self._load_vocab()
        self.collate_fn = None
        self._logger = getLogger()

        self.roadnetwork = self.config.get('roadnetwork', 'bj_road_edge')
        self.data_path = './raw_data/' + self.roadnetwork + '/'
        self.geo_file = self.config.get('geo_file', self.roadnetwork)
        self.rel_file = self.config.get('rel_file', self.roadnetwork)
        self.bidir_adj_mx = self.config.get('bidir_adj_mx', False)
        assert os.path.exists(self.data_path + self.geo_file + '.geo')
        assert os.path.exists(self.data_path + self.rel_file + '.rel')

        self.append_degree2gcn = self.config.get('append_degree2gcn', True)
        self.add_gat = self.config.get('add_gat', True)
        self.gat_K = self.config.get('gat_K', 1)
        self.load_trans_prob = self.config.get('load_trans_prob', True)
        self.normal_feature = self.config.get('normal_feature', False)
        self.device = self.config.get('device', torch.device('cpu'))
        # City-agnostic ablation switch: BJ/Porto/SF have wildly different
        # OSM maxspeed tagging coverage (~0.4% / ~7% / ~29% known), so a
        # "known" maxspeed bit can leak city identity instead of real speed
        # semantics. Zeroing this block (same effect as "always unknown")
        # lets zero-shot experiments compare Full-45D vs w/o-maxspeed without
        # touching the .geo files or the cross-city 45D layout.
        self.zero_maxspeed_feature = self.config.get('zero_maxspeed_feature', False)

        self.geo_file = self._load_geo()
        self.rel_file = self._load_rel()

        if self.add_gat:
            self.node_features, self.node_fea_dim = self._load_geo_feature(self.geo_file)
            self.edge_index, self.loc_trans_prob = self._load_k_neighbors_and_trans_prob()
            self.adj_mx_encoded = None
        else:
            self.node_features, self.node_fea_dim = None, 0
            self.adj_mx_encoded = None
            self.edge_index = None
            self.loc_trans_prob = None

    def _load_vocab(self):
        self.logger.info("Loading Vocab from {}".format(self.vocab_path))
        self.vocab = WordVocab.load_vocab(self.vocab_path)
        if getattr(self.vocab, 'cache_tag', '') == '_sharedid':
            self.vocab.city_prefix = self.dataset
        self.usr_num = self.vocab.user_num
        self.vocab_size = self.vocab.vocab_size
        self.logger.info('vocab_path={}, usr_num={}, vocab_size={}'.format(
            self.vocab_path, self.usr_num, self.vocab_size))

    def _load_geo(self):
        geofile = pd.read_csv(self.data_path + self.geo_file + '.geo')
        self.geo_ids = list(geofile['geo_id'])
        self.num_nodes = len(self.geo_ids)
        self.geo_to_ind = {}
        self.ind_to_geo = {}
        for index, geo_id in enumerate(self.geo_ids):
            self.geo_to_ind[geo_id] = index
            self.ind_to_geo[index] = geo_id
        self._logger.info("Loaded file " + self.geo_file + '.geo' + ', num_nodes=' + str(len(self.geo_ids)))
        self.coord_table = self._build_coord_table(geofile)
        return geofile

    def _build_coord_table(self, geofile):
        """Per-vocab normalized (lat, lon) of each road's geometric center.

        Output: torch.FloatTensor of shape (vocab_size, 2), values in [0, 1].
        Used by TextEncoder so the cross-modal text branch sees absolute
        position (BJ vocab=35964 makes hash-based location features useless).
        """
        if not hasattr(self, 'vocab') or self.vocab is None:
            return None
        vocab_size = self.vocab.vocab_size
        coords = np.zeros((vocab_size, 2), dtype=np.float32)
        try:
            raw = geofile['coordinates'].tolist()
        except KeyError:
            return None
        lats, lons = [], []
        parsed = []
        for s in raw:
            try:
                pts = json.loads(s) if isinstance(s, str) else s
                arr = np.asarray(pts, dtype=np.float32)
                lon = float(arr[:, 0].mean())
                lat = float(arr[:, 1].mean())
                parsed.append((lon, lat))
                lons.append(lon); lats.append(lat)
            except Exception:
                parsed.append(None)
        if not lons:
            return None
        lon_min, lon_max = min(lons), max(lons)
        lat_min, lat_max = min(lats), max(lats)
        lon_rng = max(lon_max - lon_min, 1e-6)
        lat_rng = max(lat_max - lat_min, 1e-6)
        for ind, p in enumerate(parsed):
            if p is None:
                continue
            geo_id = self.ind_to_geo[ind]
            encoded = self.vocab.loc2index.get(geo_id, self.vocab.unk_index)
            lon, lat = p
            coords[encoded, 0] = (lat - lat_min) / lat_rng
            coords[encoded, 1] = (lon - lon_min) / lon_rng
        # Cache region labels for the auxiliary cross-modal supervision (#4).
        # Using normalized coords directly so KMeans sees comparable scales
        # on Porto/BJ. Cached on disk because KMeans on 38k points takes ~10s.
        self._build_region_table(coords)
        return torch.from_numpy(coords)

    def _build_region_table(self, coords_np, n_regions=256):
        """KMeans-cluster all roads into n_regions; store as (vocab_size,) long.

        Used by the auxiliary region-classification head: each trajectory's
        start-anchor road -> region label. Forces traj and text branches to
        align onto the same coarse spatial space, providing dense supervision
        that pure cross-modal contrastive on 152k items can't deliver.
        """
        if not hasattr(self, 'vocab') or self.vocab is None:
            self.region_table = None
            return
        cache_path = self.data_path + '{}_regions_{}.npy'.format(
            self.roadnetwork, n_regions)
        if os.path.exists(cache_path):
            labels = np.load(cache_path)
            self._logger.info('Loaded region table from {}'.format(cache_path))
        else:
            try:
                from sklearn.cluster import KMeans
            except ImportError:
                self._logger.warning(
                    'sklearn not available; region aux task disabled.')
                self.region_table = None
                self.n_regions = 0
                return
            self._logger.info(
                'Running KMeans (n_regions={}) on {} road centers...'.format(
                    n_regions, coords_np.shape[0]))
            km = KMeans(n_clusters=n_regions, n_init=4, random_state=0)
            labels = km.fit_predict(coords_np).astype(np.int64)
            np.save(cache_path, labels)
            self._logger.info('Saved region table to {}'.format(cache_path))
        self.region_table = torch.from_numpy(labels.astype(np.int64))
        self.n_regions = int(n_regions)

    # Dense (N,N) adj_mx becomes infeasible for large unfiltered graphs (SF's
    # full 162,764-road static graph needs 98.7 GiB as float32). It is stored
    # on self.adj_mx / data_feature but NOT read anywhere downstream (the GAT
    # path uses the sparse edge_index from _load_k_neighbors_and_trans_prob
    # instead) -- confirmed by repo-wide grep, only abstract_executor.py reads
    # data_feature.get('adj_mx') into an unused attribute. Skip building it
    # above this many nodes rather than risk an OOM for no consumer.
    _DENSE_ADJ_MAX_NODES = 50000

    def _load_rel(self):
        relfile = pd.read_csv(self.data_path + self.rel_file + '.rel')[['origin_id', 'destination_id']]
        n = len(self.geo_ids)
        if n > self._DENSE_ADJ_MAX_NODES:
            self._logger.info(
                "Loaded file " + self.rel_file + '.rel, ' + str(n) +
                ' nodes exceeds dense adj_mx threshold (' +
                str(self._DENSE_ADJ_MAX_NODES) + '); skipping dense (N,N) '
                'adj_mx construction (unused by the GAT path; edge_index is '
                'built separately from the same .rel file). edges=' + str(len(relfile)))
            self.adj_mx = None
            return relfile

        self.adj_mx = np.zeros((n, n), dtype=np.float32)
        for row in relfile.values:
            if row[0] not in self.geo_to_ind or row[1] not in self.geo_to_ind:
                continue
            self.adj_mx[self.geo_to_ind[row[0]], self.geo_to_ind[row[1]]] = 1
            if self.bidir_adj_mx:
                self.adj_mx[self.geo_to_ind[row[1]], self.geo_to_ind[row[0]]] = 1

        self._logger.info("Loaded file " + self.rel_file + '.rel, shape=' + str(self.adj_mx.shape) +
                          ', edges=' + str(self.adj_mx.sum()))
        return relfile


    # D': fixed, CITY-AGNOSTIC geo-feature schema shared by every city so a
    # tower trained on one city can consume another city's node features
    # directly (zero-shot transfer). Per-city pd.get_dummies produced different
    # column widths (BJ 14/9/7 vs Porto 13/11/6) that silently misaligned at
    # 43 dims; these fixed ranges (union over BJ+Porto, OSM highway ontology)
    # guarantee identical column semantics. length uses a fixed scale, not
    # per-city min-max. Total = 1 + 14 + 6 + 11 + 7 + 6 = 45.
    _SCHEMA = [('highway', 14), ('lanes', 6), ('maxspeed', 11),
               ('outdegree', 7), ('indegree', 6)]
    _LENGTH_SCALE_M = 2000.0  # per-segment length cap (m); city-agnostic

    def _fixed_onehot(self, values, n_classes):
        oh = np.zeros((len(values), n_classes), dtype=np.float32)
        for i, v in enumerate(values):
            try:
                c = int(float(v))
            except Exception:
                continue
            if 0 <= c < n_classes:
                oh[i, c] = 1.0  # out-of-range -> all zeros (unknown)
        return oh

    def _load_geo_feature(self, road_info):
        node_fea_path = self.data_path + '{}_node_features.npy'.format(self.roadnetwork)
        if self.append_degree2gcn:
            node_fea_path = node_fea_path[:-4] + '_degree.npy'
        node_fea_path = node_fea_path[:-4] + '_shared.npy'  # D': new schema cache
        if os.path.exists(node_fea_path):
            node_features = np.load(node_fea_path)
        else:
            length_m = road_info['length'].astype(float).values
            length_col = np.clip(length_m / self._LENGTH_SCALE_M, 0.0, 1.0
                                 ).reshape(-1, 1).astype(np.float32)
            blocks = [length_col]
            for col, n_cls in self._SCHEMA:
                if col in ('outdegree', 'indegree') and not self.append_degree2gcn:
                    continue
                blocks.append(self._fixed_onehot(road_info[col].values, n_cls))
            node_features = np.concatenate(blocks, axis=1)
            np.save(node_fea_path, node_features)

        if self.zero_maxspeed_feature:
            # offset/width derived from _SCHEMA: length(1) + highway(14) + lanes(6),
            # then maxspeed(11) at [21:32]. (Previous version omitted the lanes(6)
            # block and zeroed [15:26] -- the last 5 lanes dims + first 6 maxspeed
            # dims -- caught before any ablation run consumed it.)
            ms_offset = 1 + self._SCHEMA[0][1] + self._SCHEMA[1][1]
            ms_width = self._SCHEMA[2][1]
            assert self._SCHEMA[2][0] == 'maxspeed'
            node_features = node_features.copy()
            node_features[:, ms_offset:ms_offset + ms_width] = 0.0
            self._logger.info('zero_maxspeed_feature=True: zeroed maxspeed block '
                               '[{}:{}] (ablation, all roads treated as unknown-speed)'
                               .format(ms_offset, ms_offset + ms_width))

        self._logger.info('node_features: ' + str(node_features.shape))  # (N, fea_dim)
        node_fea_vec = np.zeros((self.vocab.vocab_size, node_features.shape[1]))
        for ind in range(len(node_features)):
            geo_id = self.ind_to_geo[ind]
            #encoded_geo_id = self.vocab.loc2index[geo_id]
            encoded_geo_id = self.vocab.loc2index.get(geo_id, self.vocab.unk_index)
            node_fea_vec[encoded_geo_id] = node_features[ind]
        if self.normal_feature:
            self._logger.info('node_features by a/row_sum(a)')  # (vocab_size, fea_dim)
            row_sum = np.clip(node_fea_vec.sum(1), a_min=1, a_max=None)
            for i in range(len(node_fea_vec)):
                node_fea_vec[i, :] = node_fea_vec[i, :] / row_sum[i]
        node_fea_pe = torch.from_numpy(node_fea_vec).float().to(self.device)  # (vocab_size, fea_dim)
        self._logger.info('node_features_encoded: ' + str(node_fea_pe.shape))  # (vocab_size, fea_dim)
        return node_fea_pe, node_fea_pe.shape[1]

    def _load_k_neighbors_and_trans_prob(self):
        """
        Args:

        Returns:
            (vocab_size, pretrain_dim)
        """
        source_nodes_ids, target_nodes_ids = [], []
        seen_edges = set()
        geoid2neighbors = json.load(open(self.data_path + self.roadnetwork + '_neighbors_{}.json'.format(self.gat_K)))
        if self.load_trans_prob:
            loc_trans_prob = []
            link2prob = json.load(open(self.data_path + self.roadnetwork + '_trans_prob_{}.json'.format(self.gat_K)))
        for k, v in geoid2neighbors.items():
            src_node = self.vocab.loc2index[int(k)]
            for tgt in v:
                trg_node = self.vocab.loc2index[int(tgt)]
                if (src_node, trg_node) not in seen_edges:
                    source_nodes_ids.append(src_node)
                    target_nodes_ids.append(trg_node)
                    seen_edges.add((src_node, trg_node))
                    if self.load_trans_prob:
                        loc_trans_prob.append(link2prob[str(k) + '_' + str(tgt)])
        # add_self_edge
        for i in range(self.vocab.vocab_size):
            if (i, i) not in seen_edges:
                source_nodes_ids.append(i)
                target_nodes_ids.append(i)
                seen_edges.add((i, i))
                if self.load_trans_prob:
                    loc_trans_prob.append(link2prob.get(str(i) + '_' + str(i), 0.0))
        # shape = (2, E), where E is the number of edges in the graph
        edge_index = torch.from_numpy(np.row_stack((source_nodes_ids, target_nodes_ids))).long().to(self.device)
        self.logger.info('edge_index: ' + str(edge_index.shape))  # (vocab_size, pretrain_dim)
        if self.load_trans_prob:
            loc_trans_prob = torch.from_numpy(np.array(loc_trans_prob)).unsqueeze(1).float().to(self.device)  # (E, 1)
            self._logger.info('Trajectory loc-transfer prob shape={}'.format(loc_trans_prob.shape))
        else:
            loc_trans_prob = None
        return edge_index, loc_trans_prob

    def _gen_dataset(self):
        train_dataset = TrajectoryProcessingDataset(data_name=self.dataset,
                                                    data_type='train', vocab=self.vocab,
                                                    seq_len=self.seq_len, add_cls=self.add_cls,
                                                    merge=self.merge, min_freq=self.min_freq,
                                                    max_train_size=self.max_train_size)
        eval_dataset = TrajectoryProcessingDataset(data_name=self.dataset,
                                                   data_type='eval', vocab=self.vocab,
                                                   seq_len=self.seq_len, add_cls=self.add_cls,
                                                   merge=self.merge, min_freq=self.min_freq,
                                                   max_train_size=None)
        test_dataset = TrajectoryProcessingDataset(data_name=self.dataset,
                                                   data_type='test', vocab=self.vocab,
                                                   seq_len=self.seq_len, add_cls=self.add_cls,
                                                   merge=self.merge, min_freq=self.min_freq,
                                                   max_train_size=None)
        return train_dataset, eval_dataset, test_dataset

    def _gen_dataloader(self, train_dataset, eval_dataset, test_dataset):
        assert self.collate_fn is not None
        train_dataloader = DataLoader(train_dataset, batch_size=self.batch_size,
                                      num_workers=self.num_workers, shuffle=True,
                                      collate_fn=lambda x: self.collate_fn(x, max_len=self.seq_len,
                                                                           vocab=self.vocab, add_cls=self.add_cls))
        eval_dataloader = DataLoader(eval_dataset, batch_size=self.batch_size,
                                     num_workers=self.num_workers, shuffle=True,
                                     collate_fn=lambda x: self.collate_fn(x, max_len=self.seq_len,
                                                                          vocab=self.vocab, add_cls=self.add_cls))
        test_dataloader = None if test_dataset is None else DataLoader(test_dataset, batch_size=self.batch_size,
                                     num_workers=self.num_workers, shuffle=False,
                                     collate_fn=lambda x: self.collate_fn(x, max_len=self.seq_len,
                                                                          vocab=self.vocab, add_cls=self.add_cls))
        return train_dataloader, eval_dataloader, test_dataloader

    def get_data(self):
        self.logger.info("Loading Dataset!")
        train_dataset, eval_dataset, test_dataset = self._gen_dataset()
        test_size = 'skipped' if test_dataset is None else str(len(test_dataset))
        self.logger.info('Size of dataset: ' + str(len(train_dataset)) +
                         '/' + str(len(eval_dataset)) + '/' + test_size)

        self.logger.info("Creating Dataloader!")
        return self._gen_dataloader(train_dataset, eval_dataset, test_dataset)

    def get_data_feature(self):
        data_feature = {'usr_num': self.usr_num, 'vocab_size': self.vocab_size, 'vocab': self.vocab,
                        "adj_mx": self.adj_mx, "num_nodes": self.num_nodes,
                        "geo_file": self.geo_file, "rel_file": self.rel_file,
                        "geo_to_ind": self.geo_to_ind, "ind_to_geo": self.ind_to_geo,
                        "node_features": self.node_features, "node_fea_dim": self.node_fea_dim,
                        "adj_mx_encoded": self.adj_mx_encoded, "edge_index": self.edge_index,
                        "loc_trans_prob": self.loc_trans_prob,
                        "coord_table": getattr(self, 'coord_table', None),
                        "region_table": getattr(self, 'region_table', None),
                        "n_regions": getattr(self, 'n_regions', 0)}
        return data_feature


class TrajectoryProcessingDataset(Dataset):

    def __init__(self, data_name, data_type, vocab, seq_len=512,
                 add_cls=True, merge=True, min_freq=1, max_train_size=None):
        self.vocab = vocab
        self.seq_len = seq_len
        self.add_cls = add_cls
        self.max_train_size = max_train_size
        self._logger = getLogger()

        self.data_path = 'raw_data/{}/{}_{}.csv'.format(data_name, data_name, data_type)
        vocab_tag = getattr(vocab, 'cache_tag', '')
        self.cache_path = 'raw_data/{}/cache_{}_{}_{}_{}_{}{}.pkl'.format(
            data_name, data_name, data_type, add_cls, merge, min_freq, vocab_tag)
        self.temporal_mat_path = self.cache_path[:-4] + '_temporal_mat.pkl'
        self._load_data()

    def _load_data(self):
        if os.path.exists(self.cache_path) and os.path.exists(self.temporal_mat_path):
            self.traj_list = pickle.load(open(self.cache_path, 'rb'))
            self.temporal_mat_list = pickle.load(open(self.temporal_mat_path, 'rb'))
            self._logger.info('Load dataset from {}'.format(self.cache_path))
        else:
            origin_data_df = pd.read_csv(self.data_path, sep=';')
            self.traj_list, self.temporal_mat_list = self.data_processing(origin_data_df)
        if self.max_train_size is not None:
            self.traj_list = self.traj_list[:self.max_train_size]
            self.temporal_mat_list = self.temporal_mat_list[:self.max_train_size]

    def _cal_mat(self, tim_list):
        # calculate the temporal relation matrix
        seq_len = len(tim_list)
        mat = np.zeros((seq_len, seq_len))
        for i in range(seq_len):
            for j in range(seq_len):
                off = abs(tim_list[i] - tim_list[j])
                mat[i][j] = off
        return mat  # (seq_len, seq_len)

    def data_processing(self, origin_data, desc=None, cache_path=None, tmat_path=None):
        self._logger.info('Processing dataset in TrajectoryProcessingDataset!')
        sub_data = origin_data[['path', 'tlist', 'usr_id', 'traj_id', 'vflag']]
        traj_list = []
        temporal_mat_list = []
        for i in tqdm(range(sub_data.shape[0]), desc=desc):
            traj = sub_data.iloc[i]
            # 修复 path
            try:
                loc_list = eval(traj['path'])
            except:
                loc_list = []

            # 修复 tlist 并自动对齐长度
            try:
                tim_list = eval(traj['tlist'])
            except:
                try:
                    tim_list = eval(traj['tlist'] + ']')
                except:
                    tim_list = [0] * len(loc_list)

            # 强制长度对齐（解决 ValueError: axes don't match array）
            min_len = min(len(loc_list), len(tim_list))
            loc_list = loc_list[:min_len]
            tim_list = tim_list[:min_len]

            usr_id = traj['usr_id']
            city_prefix = getattr(self.vocab, 'city_prefix', None)
            if city_prefix is not None:
                new_loc_list = [self.vocab.loc2index.get(
                    f'{city_prefix}_{loc}', self.vocab.unk_index) for loc in loc_list]
            else:
                new_loc_list = [self.vocab.loc2index.get(loc, self.vocab.unk_index) for loc in loc_list]
            new_tim_list = [datetime.datetime.utcfromtimestamp(tim) for tim in tim_list]
            minutes = [new_tim.hour * 60 + new_tim.minute + 1 for new_tim in new_tim_list]
            weeks = [new_tim.weekday() + 1 for new_tim in new_tim_list]
            usr_list = [self.vocab.usr2index.get(usr_id, self.vocab.unk_index)] * len(new_loc_list)
            if self.add_cls:
                new_loc_list = [self.vocab.sos_index] + new_loc_list
                minutes = [self.vocab.pad_index] + minutes
                weeks = [self.vocab.pad_index] + weeks
                usr_list = [usr_list[0]] + usr_list
                tim_list = [tim_list[0]] + tim_list
            temporal_mat = self._cal_mat(tim_list)
            temporal_mat_list.append(temporal_mat)
            traj_fea = np.array([new_loc_list, tim_list, minutes, weeks, usr_list]).transpose((1, 0))
            traj_list.append(traj_fea)
        if cache_path is None:
            cache_path = self.cache_path
        if tmat_path is None:
            tmat_path = self.temporal_mat_path
        pickle.dump(traj_list, open(cache_path, 'wb'))
        pickle.dump(temporal_mat_list, open(tmat_path, 'wb'))
        return traj_list, temporal_mat_list

    def __len__(self):
        return len(self.traj_list)

    def __getitem__(self, ind):
        traj_ind = self.traj_list[ind]  # (seq_length, feat_dim)
        temporal_mat = self.temporal_mat_list[ind]  # (seq_length, seq_length)
        return torch.LongTensor(traj_ind), torch.LongTensor(temporal_mat)


def padding_mask(lengths, max_len=None):
    batch_size = lengths.numel()
    max_len = max_len or lengths.max_val()  # trick works because of overloading of 'or' operator for non-boolean types
    return (torch.arange(0, max_len, device=lengths.device)
            .type_as(lengths)
            .repeat(batch_size, 1)
            .lt(lengths.unsqueeze(1)))
