"""Retrieve products from training users and directed history-to-target counts."""
from collections import Counter

import numpy as np
from scipy import sparse


def _vectors(rows, columns, idf, recent):
    """Weighted, L2-normalized histories for sparse cosine similarity."""
    size = sum(map(len, rows))
    indices = np.empty(size, dtype=np.int32)
    weights = np.empty(size, dtype=np.float32)
    indptr = np.zeros(len(rows) + 1, dtype=np.int32)
    offset = 0
    for i, row in enumerate(rows, 1):
        for rank, item in enumerate(reversed(row)):
            col = columns.get(item)
            if col is not None:
                indices[offset] = col
                weights[offset] = 1.0 / (1.0 + rank / 12.0) if recent else 1.0
                offset += 1
        indptr[i] = offset
    matrix = sparse.csr_matrix((weights[:offset], indices[:offset], indptr),
                               shape=(len(rows), len(columns)))
    matrix.sum_duplicates()
    matrix.data = np.minimum(matrix.data, 2.0) * idf[matrix.indices]
    norm = np.sqrt(matrix.power(2).sum(axis=1).A1)
    return matrix.multiply((1 / np.maximum(norm, 1e-6))[:, None]).tocsr()


def _top_items(ids, values, limit):
    if len(ids) > limit:
        idx = np.argpartition(-values, limit - 1)[:limit]
        ids, values = ids[idx], values[idx]
    return ids[np.lexsort((ids, -values))]


def neighbor_products(train, queries, targets, *, recent):
    """Each of the nearest 160 training users votes for their later clicks."""
    freq = Counter()
    for row in train:
        freq.update(set(row))
    columns = {item: col for col, item in enumerate(item for item, n in freq.items() if n >= 2)}
    idf = np.empty(len(columns), dtype=np.float32)
    for item, col in columns.items():
        idf[col] = 1.0 + 0.20 * np.log((len(train) + 1) / (freq[item] + 1))
    index = _vectors(train, columns, idf, recent).T.tocsr()
    query = _vectors(queries, columns, idf, recent)
    labels = np.full((len(targets), max(map(len, targets))), -1, dtype=np.int32)
    for i, row in enumerate(targets):
        labels[i, :len(row)] = row
    popularity = np.bincount(labels[labels >= 0])

    results = []
    for start in range(0, len(queries), 256):
        similarities = (query[start:start + 256] @ index).tocsr()
        for i in range(similarities.shape[0]):
            lo, hi = similarities.indptr[i:i+2]
            scores, users = similarities.data[lo:hi], similarities.indices[lo:hi]
            if len(users) > 160:
                top = np.argpartition(-scores, 159)[:160]
                scores, users = scores[top], users[top]
            if not len(users):
                results.append([])
                continue
            votes = labels[users].ravel()
            weights = np.repeat(scores ** 1.5, labels.shape[1])
            present = votes >= 0
            items, inverse = np.unique(votes[present], return_inverse=True)
            value = np.bincount(inverse, weights=weights[present]) / (popularity[items] + 1.0) ** 0.18
            # Preserve the experiment's 128-way selection before using the leading 64.
            results.append(_top_items(items, value, 128)[:64].tolist())
    return results


def _recent_distinct(history, limit):
    return list(dict.fromkeys(reversed(history)))[:limit]


def _incidence(rows, columns, limit, *, decay=False):
    offsets = [0]
    indices, values = [], []
    for row in rows:
        for pos, item in enumerate(_recent_distinct(row, limit)):
            if item in columns:
                indices.append(columns[item])
                values.append(1. / (1. + pos / 4) if decay else 1.)
        offsets.append(len(indices))
    return sparse.csr_matrix((np.asarray(values, dtype=np.float32), np.asarray(indices, dtype=np.int32),
                              np.asarray(offsets, dtype=np.int32)), shape=(len(rows), len(columns)))


def transition_products(train, queries, targets, window):
    """Build H.T @ Y from training histories and later clicks only."""
    freq = Counter(i for row in train for i in _recent_distinct(row, window))
    columns = {item: col for col, item in enumerate(item for item, n in freq.items() if n >= 3)}
    weights = np.array([(freq[item] + 4.) ** -0.6 for item in columns], dtype=np.float32)
    products = {iid: i for i, iid in enumerate(sorted({t for row in targets for t in row}))}
    history = _incidence(train, columns, window)
    query = _incidence(queries, columns, window, decay=True)
    future = _incidence(targets, products, 100)
    penalty = (np.asarray(future.sum(axis=0)).ravel() + 4) ** -0.25
    transitions = (history.T.tocsr() @ future).tocsr()
    transitions.data[transitions.data < 2] = 0
    transitions.eliminate_zeros()
    transitions.data *= penalty[transitions.indices]
    query = query.multiply(weights).tocsr()
    ids = np.fromiter(products, dtype=np.int64)
    results = []
    for start in range(0, len(queries), 256):
        scores = (query[start:start+256] @ transitions).tocsr()
        for i in range(scores.shape[0]):
            lo, hi = scores.indptr[i:i+2]
            items, values = ids[scores.indices[lo:hi]], scores.data[lo:hi]
            order = np.lexsort((items, -values))[:32]
            results.append(items[order].tolist())
    return results
