def reciprocal_rank_fusion(dense_ids, sparse_ids, k=60):
    """
    dense_ids / sparse_ids: ranked lists of chunk_ids (best match first).
    k=60 is the standard RRF damping constant (Cormack et al., 2009).
    Returns chunk_ids sorted by fused score, best first.
    """
    scores = {}
    for rank, cid in enumerate(dense_ids):
        scores[cid] = scores.get(cid, 0) + 1.0 / (k + rank + 1)
    for rank, cid in enumerate(sparse_ids):
        scores[cid] = scores.get(cid, 0) + 1.0 / (k + rank + 1)
    return sorted(scores.keys(), key=lambda c: scores[c], reverse=True)