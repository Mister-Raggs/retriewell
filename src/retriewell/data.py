"""Reading runs and qrels, per-query metrics, ranks from similarity matrices, and grouping queries into items."""
from __future__ import annotations

from collections import defaultdict
import math
import re
import warnings

import numpy as np


def _lines(path):
    with open(path) as fh:
        for i, line in enumerate(fh, 1):
            line = line.strip()
            if line and not line.startswith('#'):
                yield i, line.split()


def _number(x, path, i, what):
    try:
        v = float(x)
    except ValueError:
        raise ValueError(f'{path}:{i}: {what} {x!r} is not a number') from None
    if not math.isfinite(v):
        raise ValueError(f'{path}:{i}: {what} {x!r} is not finite')
    return v


def read_qrels(path) -> dict[str, dict[str, int]]:
    """Relevance judgements. Accepts TREC (`query iteration doc relevance`) and 3-column (`query doc relevance`,
    as in BEIR TSVs; a header line is skipped). Returns {query: {doc: relevance}}.
    """
    qrels = defaultdict(dict)
    for i, cols in _lines(path):
        if len(cols) >= 4:
            q, doc, rel = cols[0], cols[2], cols[3]
        elif len(cols) == 3:
            q, doc, rel = cols
        else:
            raise ValueError(f'{path}:{i}: expected 3 or 4 columns, got {len(cols)}')
        try:
            float(rel)
        except ValueError:
            if not qrels:   # header line such as "query-id corpus-id score"
                continue
        value = _number(rel, path, i, 'relevance')
        qrels[q][doc] = int(value) if value.is_integer() else value
    if not qrels:
        raise ValueError(f'{path}: no relevance judgements found')
    return dict(qrels)


def read_run(path, ties: str = 'trec_eval', third_column: str = 'auto') -> dict[str, list[str]]:
    """A ranked run: {query: docs, best first}.

    Formats: TREC (`query Q0 doc rank score tag`) or 3 columns (`query doc value`). For 3 columns, ``third_column``
    says what the value is: 'rank' (MS MARCO, 1 = best), 'score' (higher = better), or 'auto' (default): ranks if,
    for every query, the values are exactly 1, 2, ..., n; otherwise scores.
    Ties: 'trec_eval' breaks equal scores by doc id, descending, like trec_eval; 'file' keeps file order.
    A document listed twice for one query is kept once (its best position), with a warning.
    """
    if ties not in ('trec_eval', 'file'):
        raise ValueError("ties must be 'trec_eval' or 'file'")
    if third_column not in ('auto', 'rank', 'score'):
        raise ValueError("third_column must be 'auto', 'rank' or 'score'")
    rows, three = defaultdict(list), None
    for i, cols in _lines(path):
        if len(cols) >= 5:
            q, doc, score = cols[0], cols[2], _number(cols[4], path, i, 'score')
            is_three = False
        elif len(cols) == 3:
            q, doc, score = cols[0], cols[1], _number(cols[2], path, i, 'value')
            is_three = True
        else:
            raise ValueError(f'{path}:{i}: expected a TREC run (6 columns) or a 3-column run, got {len(cols)} columns')
        if three is None:
            three = is_three
        elif three != is_three:
            raise ValueError(f'{path}:{i}: the file mixes 3-column and TREC lines')
        rows[q].append((score, i, doc))
    if not rows:
        raise ValueError(f'{path}: the run is empty')
    if three:
        as_rank = third_column == 'rank'
        if third_column == 'auto':
            as_rank = all(sorted(v for v, _, _ in r) == list(range(1, len(r) + 1)) for r in rows.values())
        if as_rank:
            rows = {q: [(-v, i, d) for v, i, d in r] for q, r in rows.items()}
    run, dupes = {}, 0
    for q, r in rows.items():
        if ties == 'trec_eval':
            r.sort(key=lambda t: t[2], reverse=True); r.sort(key=lambda t: t[0], reverse=True)
        else:
            r.sort(key=lambda t: (-t[0], t[1]))
        seen, docs = set(), []
        for _, _, doc in r:
            if doc in seen:
                dupes += 1
            else:
                seen.add(doc); docs.append(doc)
        run[q] = docs
    if dupes:
        warnings.warn(f'{path}: {dupes} duplicate (query, doc) lines ignored; each document is counted once.')
    return run


def judged_queries(qrels, min_rel: int = 1) -> list[str]:
    """Queries with at least one relevant document (relevance >= min_rel), sorted. Others cannot be scored."""
    return sorted(q for q, d in qrels.items() if any(r >= min_rel for r in d.values()))


def groups_from_qrels(qrels, queries=None, min_rel: int = 1) -> list[str]:
    """One group label per query: queries with the same set of relevant documents form one group.

    This finds the captions of an image or video (one relevant item each) and the paraphrases of a scenario (they
    share its relevant set). It cannot find query variants of one topic whose relevant sets differ: pass topics as
    groups for those. For ordinary IR test collections (one query per topic), don't group (CLI: --group-by none).
    """
    queries = judged_queries(qrels, min_rel) if queries is None else list(queries)
    labels = ['|'.join(sorted(d for d, r in qrels[q].items() if r >= min_rel)) for q in queries]
    sizes = defaultdict(int)
    for lab in labels:
        sizes[lab] += 1
    owners = defaultdict(set)
    for label in sizes:
        for doc in label.split('|'):
            owners[doc].add(label)
    shared = {lab for labs in owners.values() if len(labs) > 1 for lab in labs}
    singletons = sum(1 for v in sizes.values() if v == 1)
    if shared and singletons > len(sizes) / 2:
        warnings.warn(f'{len(shared)} of {len(sizes)} groups share relevant documents with another group, and most '
                      'groups hold a single query. If these are variants of a topic, group them by topic '
                      '(--group-by FILE); for an ordinary test collection, use --group-by none.')
    return labels


_METRIC = re.compile(r'^(r|hit|success|recall|p|ndcg)@(\d+)$|^(mrr|rr|rprec|r-precision|ap|map|ndcg)$')
METRICS = ('hit@k / success@k (any relevant document in the top k), R@k (the same, only when every query has one '
           'relevant document), recall@k, P@k, ndcg@k or ndcg, rr, rprec, ap')


def per_query(run, qrels, metric: str, queries=None, *, missing: str = 'error', gain: str = 'linear',
              min_rel: int = 1) -> np.ndarray:
    """Per-query scores for every query in ``queries`` (default: queries with a relevant document, sorted).

    metric   hit@k / success@k: 1 if any relevant document is in the top k (image and video retrieval call this R@k);
             R@k: the same, accepted only when every query has exactly one relevant document, because in IR R@k
             means recall; recall@k; P@k; ndcg@k or ndcg (full ranking); rr (reciprocal rank); rprec; ap.
    missing  'error' (default): stop if any query has no results in the run, which usually means mismatched ids;
             'zero': score such queries 0, with a warning.
    gain     nDCG gain: 'linear' (relevance, as trec_eval) or 'exp' (2^relevance - 1).
    min_rel  smallest relevance that counts as relevant for binary metrics (trec_eval -l).
    Queries with no relevant document are not scored (trec_eval scores them 0 when they appear in a run).
    """
    m = _METRIC.match(metric.lower())
    if not m:
        raise ValueError(f'unknown metric {metric!r}; use one of: {METRICS}')
    name, k = (m.group(1), int(m.group(2))) if m.group(1) else (m.group(3), None)
    if k is not None and k < 1:
        raise ValueError('the cut-off k must be at least 1')
    if missing not in ('error', 'zero'):
        raise ValueError("missing must be 'error' or 'zero'")
    if gain not in ('linear', 'exp'):
        raise ValueError("gain must be 'linear' or 'exp'")
    if queries is None:
        queries = judged_queries(qrels, min_rel)
        skipped = len(qrels) - len(queries)
        if skipped:
            warnings.warn(f'{skipped} judged queries have no relevant document and are not scored.')
    queries = list(queries)
    if not queries:
        raise ValueError('no queries with a relevant document to score')
    rel_sets = []
    for q in queries:
        rel = {d: r for d, r in qrels.get(q, {}).items() if r >= min_rel}
        if not rel:
            raise ValueError(f'query {q!r} has no relevant documents')
        rel_sets.append(rel)
    if name == 'r' and any(len(r) != 1 for r in rel_sets):
        raise ValueError(f'{metric} is ambiguous here because some queries have several relevant documents: use '
                         f'hit@{k} (any relevant in the top {k}) or recall@{k} (share of relevant in the top {k})')
    absent = [q for q in queries if q not in run]
    if len(absent) == len(queries):
        raise ValueError(f'none of the {len(queries)} judged queries appear in the run (e.g. {absent[0]!r}); '
                         'the run and qrels probably use different query ids')
    if absent:
        msg = f'{len(absent)} of {len(queries)} judged queries have no results in the run (e.g. {absent[0]!r})'
        if missing == 'error':
            raise ValueError(msg + "; fix the run, or pass missing='zero' (CLI: --allow-missing) to score them 0")
        warnings.warn(msg + '; they score 0')
    gfun = (lambda r: r) if gain == 'linear' else (lambda r: 2 ** r - 1)
    out = np.zeros(len(queries))
    for i, (q, rel) in enumerate(zip(queries, rel_sets)):
        ranked = run.get(q, [])
        hits = [d in rel for d in ranked]
        if name in ('r', 'hit', 'success'):
            out[i] = float(any(hits[:k]))
        elif name == 'recall':
            out[i] = sum(hits[:k]) / len(rel)
        elif name == 'p':
            out[i] = sum(hits[:k]) / k
        elif name == 'ndcg':
            graded = {d: r for d, r in qrels[q].items() if r > 0}
            depth = k if k is not None else len(ranked)
            dcg = sum(gfun(graded.get(d, 0)) / math.log2(j + 2) for j, d in enumerate(ranked[:depth]))
            ideal_k = k if k is not None else len(graded)
            ideal = sum(gfun(r) / math.log2(j + 2) for j, r in enumerate(sorted(graded.values(), reverse=True)[:ideal_k]))
            out[i] = dcg / ideal if ideal > 0 else 0.0
        elif name in ('rr', 'mrr'):
            out[i] = next((1 / (j + 1) for j, h in enumerate(hits) if h), 0.0)
        elif name in ('rprec', 'r-precision'):
            out[i] = sum(hits[:len(rel)]) / len(rel)
        else:  # ap / map
            found, total = 0, 0.0
            for j, h in enumerate(hits):
                if h:
                    found += 1; total += found / (j + 1)
            out[i] = total / len(rel)
    return out


def hits_from_ranks(ranks, k: int = 1) -> np.ndarray:
    """Rank of the gold item per query, 0-BASED (0 = ranked first) -> hit@k as 0/1."""
    r = np.asarray(ranks)
    if r.size and r.min() >= 1:
        warnings.warn('no rank is 0: hits_from_ranks expects 0-based ranks (0 = first). If yours start at 1, '
                      'subtract 1 first.')
    return (r < k).astype(float)


def ranks_from_similarity(sim, gold) -> np.ndarray:
    """0-based rank of each query's best gold item in a (queries x items) similarity matrix.

    gold: one item index per query, or for several correct items per query (image-to-text with 5 captions per
    image) a list of index lists. Ties count against the query. NaN or inf similarities are an error.
    """
    s = np.asarray(sim, float)
    if s.ndim != 2:
        raise ValueError('sim must be a (queries x items) matrix')
    if not np.isfinite(s).all():
        bad = int((~np.isfinite(s)).any(1).sum())
        raise ValueError(f'similarity matrix has NaN or inf values in {bad} rows (e.g. from fp16 overflow)')
    if len(gold) != len(s):
        raise ValueError(f'{len(gold)} gold entries for {len(s)} queries (is the matrix transposed?)')
    if all(np.ndim(gi) == 0 for gi in gold):
        gi = np.asarray(gold, int)
        return (s > s[np.arange(len(s)), gi][:, None]).sum(1)
    best = np.array([s[i, list(gi)].max() for i, gi in enumerate(gold)])
    return (s > best[:, None]).sum(1)
