"""Direct, cache-free ETA train/eval input with no test split constructor."""
import ast
import csv
import datetime
import hashlib
from decimal import Decimal, InvalidOperation
from pathlib import Path

import torch
from torch.utils.data import Dataset


def encode_user_id(raw_id, vocab):
    """Keep string IDs intact; CSV numeric strings may index an integer vocab."""
    if raw_id in vocab.usr2index:
        return vocab.usr2index[raw_id]
    try:
        numeric_id = int(raw_id)
    except (ValueError, TypeError):
        return vocab.unk_index
    return vocab.usr2index.get(numeric_id, vocab.unk_index)


def parse_integer_field(value, name):
    """Accept CSV integer-valued decimals without truncating invalid labels."""
    try:
        number = Decimal(str(value))
    except (InvalidOperation, ValueError, TypeError) as exc:
        raise ValueError(f'{name} must be a finite integer, got {value!r}') from exc
    if not number.is_finite() or number != number.to_integral_value():
        raise ValueError(f'{name} must be a finite integer, got {value!r}')
    return int(number)


class TrainEvalETA(Dataset):
    def __init__(self, city, split, vocab, seq_len, add_cls, limit=None):
        if city not in ('bj', 'porto') or split not in ('train', 'eval'):
            raise ValueError('Only the fixed cities and train/eval splits are accepted')
        if seq_len < 3 or not add_cls:
            raise ValueError('Requires existing CLS convention and at least two road slots')
        self.path = Path(f'raw_data/{city}/{city}_{split}.csv')
        self.rows, self.ride_hashes = [], set()
        self.skipped_short = 0
        prefix = getattr(vocab, 'city_prefix', None)
        self.unknown_roads = self.visible_roads = 0
        with self.path.open(encoding='utf-8-sig', newline='') as f:
            reader = csv.DictReader(f, delimiter=';')
            if not {'path', 'tlist', 'usr_id'}.issubset(reader.fieldnames or []):
                raise ValueError('Missing ETA CSV fields')
            for row_index, row in enumerate(reader):
                roads, times = ast.literal_eval(row['path']), ast.literal_eval(row['tlist'])
                if not isinstance(roads, list) or not isinstance(times, list):
                    raise ValueError('Road/time fields must be lists')
                if len(roads) != len(times):
                    raise ValueError(f'Mismatched road/time lengths at {self.path}:{row_index}')
                if len(roads) < 2:
                    self.skipped_short += 1
                    continue
                if any(not isinstance(v, (int, float)) or not float(v).is_integer() for v in roads + times):
                    raise ValueError('Road IDs and second timestamps must be finite integers')
                roads, times = [int(v) for v in roads], [int(v) for v in times]
                if any(b < a for a, b in zip(times, times[1:])):
                    raise ValueError('Nonmonotone timestamps')
                ride = hashlib.sha256(repr((roads, times)).encode()).hexdigest()
                self.ride_hashes.add(ride)
                # Match legacy ETA semantics: withhold the final visible point;
                # regress elapsed minutes to that point, including on long rides.
                roads, times = roads[:seq_len-1], times[:seq_len-1]
                indices = [vocab.loc2index.get(f'{prefix}_{r}' if prefix else r, vocab.unk_index) for r in roads]
                self.unknown_roads += sum(i == vocab.unk_index for i in indices)
                self.visible_roads += len(indices)
                utc = [datetime.datetime.fromtimestamp(t, datetime.timezone.utc) for t in times]
                minutes = [d.hour * 60 + d.minute + 1 for d in utc]
                weekdays = [d.weekday() + 1 for d in utc]
                user = encode_user_id(row['usr_id'], vocab)
                flags = parse_integer_field(row.get('vflag', 0), 'vflag')
                features = torch.tensor([
                    [vocab.sos_index, times[0], vocab.pad_index, vocab.pad_index, user, flags],
                    *[[i, t, m, d, user, flags] for i, t, m, d in zip(indices, times, minutes, weekdays)],
                ], dtype=torch.long)
                self.rows.append(features)
                if limit is not None and len(self.rows) >= limit:
                    break
        if not self.rows:
            raise ValueError('Empty ETA split')

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        return self.rows[index]


def collate_eta(rows, seq_len, pad_index):
    # Identical masking/zero temporal matrix to legacy collate_superv_eta.
    x = torch.zeros(len(rows), seq_len, rows[0].shape[1], dtype=torch.long)
    mask = torch.zeros(len(rows), seq_len, dtype=torch.bool)
    temporal = torch.zeros(len(rows), seq_len, seq_len, dtype=torch.long)
    targets = []
    for i, features in enumerate(rows):
        end = min(len(features), seq_len) - 1
        x[i, :end] = features[:end]
        x[i, 2:end, 2:4] = pad_index
        mask[i, :end] = True
        targets.append(float(features[end, 1] - features[1, 1]) / 60.)
    return x, torch.tensor(targets).unsqueeze(-1), mask, temporal
