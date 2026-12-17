"""Road-scoped query schema and conservative three-state supervision.

Only this module reads road facts. Neural scorers never receive facts or labels.
Unknown=0, satisfied=1, violated=-1. Matrix axes: trajectory, query.
"""
import copy
import ast
import torch
from decimal import Decimal, InvalidOperation


def canonical_trajectory_id(value):
    """Compare integral CSV identifiers without floating-point rounding."""
    text = str(value)
    try:
        number = Decimal(text)
        if number.is_finite() and number == number.to_integral_value():
            return str(int(number))
    except (InvalidOperation, ValueError):
        pass
    return text

from libcity.data.road_order_relation import parse_order_claim, is_subsequence
from libcity.data.road_endpoint_relation import parse_endpoint_claim_from_text

SCHEMA_VERSION = 'road_projection_v1'


def verify_encoded_paths(paths, times, encoded_rows, vocab, add_cls=True):
    """Fail on stale/reordered caches; return true raw-end visibility flags.

    Pure validation helper. Production calls this only while loading server
    data; synthetic checks use invented lists. Never silently repair raw rows.
    """
    if not len(paths) == len(times) == len(encoded_rows):
        raise ValueError('candidate raw path/cache row count mismatch')
    complete = []
    prefix = getattr(vocab, 'city_prefix', None)
    for i, (path, ts, encoded) in enumerate(zip(paths, times, encoded_rows)):
        try:
            roads = ast.literal_eval(path) if isinstance(path, str) else path
            timestamps = ast.literal_eval(ts) if isinstance(ts, str) else ts
            if not isinstance(roads, list) or not isinstance(timestamps, list):
                raise ValueError('path/tlist must be lists')
        except (ValueError, SyntaxError) as exc:
            raise ValueError(f'candidate raw path/tlist parse failed at row {i}; repair upstream') from exc
        length = min(len(roads), len(timestamps))
        keys = [f'{prefix}_{r}' if prefix is not None else r for r in roads[:length]]
        expected = ([vocab.sos_index] if add_cls else []) + [vocab.loc2index.get(k, vocab.unk_index) for k in keys]
        actual = encoded[:, 0].tolist()
        if expected != actual:
            raise ValueError(f'candidate stale/reordered trajectory cache at row {i}; rebuild cache with current vocabulary')
        complete.append(length == len(roads))
    return complete


def render_query(query):
    parts = []
    order = [c['atoms'][0] for c in query['conditions'] if c['role'] == 'order']
    if order:
        parts.append('passing through ' + ' then '.join(order) + ' roads')
    for c in query['conditions']:
        if c['role'] in ('start', 'end'):
            parts.append(('starting on ' if c['role'] == 'start' else 'ending on ')
                         + c['atoms'][0] + ' roads')
    return ', '.join(parts) or query.get('original_text', '')


def parse_query(text):
    conditions = []
    for cls in parse_order_claim(text) or []:
        conditions.append({'atoms': [cls], 'role': 'order'})
    endpoints = parse_endpoint_claim_from_text(text)
    if endpoints:
        for role, cls in zip(('start', 'end'), endpoints):
            conditions.append({'atoms': [cls], 'role': role})
    q = {'conditions': conditions, 'original_text': text, 'schema': SCHEMA_VERSION}
    q['text'] = render_query(q)
    return q


def expand_queries(texts, include_aux=True):
    """Primary road projections, proven relaxations, and minimal text edits.

    An unsupported original query stays present, with U labels (never a forced
    diagonal positive). No arbitrary short/long sentence refinement relation.
    """
    queries = [parse_query(t) for t in texts]
    refinements, edits = [], []
    if not include_aux:
        return queries, refinements, edits
    for i, q in enumerate(queries[:]):
        if len(q['conditions']) > 1:
            coarse = copy.deepcopy(q)
            coarse['conditions'] = coarse['conditions'][:-1]
            coarse['text'] = render_query(coarse)
            refinements.append((i, len(queries)))  # fine, coarse
            queries.append(coarse)
        order_ids = [j for j, c in enumerate(q['conditions']) if c['role'] == 'order']
        endpoints = {c['role']: j for j, c in enumerate(q['conditions'])
                     if c['role'] in ('start', 'end')}
        for kind in ('order', 'endpoint'):
            edited = copy.deepcopy(q)
            cs = edited['conditions']
            if kind == 'order':
                if len(order_ids) < 2:
                    continue
                values = [cs[j]['atoms'] for j in order_ids][::-1]
                for j, value in zip(order_ids, values):
                    cs[j]['atoms'] = value
            else:
                if len(endpoints) != 2:
                    continue
                a, b = endpoints['start'], endpoints['end']
                cs[a]['atoms'], cs[b]['atoms'] = cs[b]['atoms'], cs[a]['atoms']
            edited['text'] = render_query(edited)
            if edited['text'] != q['text']:
                edits.append((i, len(queries), kind))
                queries.append(edited)
    return queries, refinements, edits


def path_facts(encoded_ids, class_by_index, complete=True):
    """Use exactly the clean *visible* path, excluding CLS before this call."""
    classes = [class_by_index.get(int(i)) for i in encoded_ids]
    seq = []
    for c in classes:
        if not seq or seq[-1] != c:
            seq.append(c)
    return {'sequence': seq, 'start': classes[0] if classes else None,
            'end': classes[-1] if classes and complete else None,
            'complete': bool(complete), 'has_unknown': None in classes}


def judge_query(query, facts):
    """A P requires every stated condition to be known and satisfied."""
    cs = query['conditions']
    if not cs:
        return 0
    statuses = []
    order = [c['atoms'][0] for c in cs if c['role'] == 'order']
    if order:
        known_seq = [c for c in facts['sequence'] if c is not None]
        if is_subsequence(order, known_seq):
            statuses.append(1)
        elif facts['complete'] and not facts['has_unknown']:
            statuses.append(-1)
        else:
            statuses.append(0)
    for c in cs:
        if c['role'] in ('start', 'end'):
            actual = facts[c['role']]
            statuses.append(0 if actual is None else (1 if actual == c['atoms'][0] else -1))
        # Multi-attribute schema is supported by the scorer, but no unverified
        # atom type may produce a positive training label in this road prototype.
        if len(c['atoms']) != 1 or c['role'] not in ('order', 'start', 'end'):
            statuses.append(0)
    return -1 if -1 in statuses else (0 if 0 in statuses else 1)


def relation_matrix(queries, facts, device=None):
    return torch.tensor([[judge_query(q, f) for q in queries] for f in facts],
                        dtype=torch.int8, device=device)


def condition_labels(queries, facts, device=None):
    """Independent occurrence/endpoint labels; not full-query labels reused per atom."""
    labels = []
    occurrence_cache = {}
    for q in queries:
        per_query = []
        for c in q['conditions']:
            key = tuple(c['atoms'])
            if key in occurrence_cache:
                per_query.append(occurrence_cache[key])
                continue
            per_traj = []
            for f in facts:
                if len(c['atoms']) != 1:
                    verdict = 0
                else:
                    verdict = (1 if c['atoms'][0] in f['sequence'] else
                               (-1 if f['complete'] and not f['has_unknown'] else 0))
                per_traj.append(verdict)
            occurrence_cache[key] = per_traj
            per_query.append(per_traj)
        labels.append(per_query)
    flat = [x for q in labels for x in q]
    if not flat:
        return [[] for q in queries]
    tensor = torch.tensor(flat, dtype=torch.int8, device=device)
    offset, out = 0, []
    for q in labels:
        out.append([tensor[i] for i in range(offset, offset + len(q))])
        offset += len(q)
    return out
