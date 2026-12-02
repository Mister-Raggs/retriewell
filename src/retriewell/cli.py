"""retriewell command line.

  retriewell check -a A.run [-a A_seed2.run ...] -b B.run [...] --qrels qrels.txt --metric R@1 --unit image
  retriewell table -s ours=ours.run -s base=s0.run,s1.run --qrels qrels.txt --metric ndcg@10,ap --baseline base
  retriewell plan --target 0.5 --se-test 0.18 --seed-sd 0.3
  retriewell consistency RUN --qrels qrels.txt --metric R@1
  retriewell floors
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
import sys
import warnings

import numpy as np

from . import __version__
from .compare import A_BETTER, compare
from .consistency import consistency
from .data import METRICS, groups_from_qrels, judged_queries, per_query, read_qrels, read_run
from .floors import table as floors_table
from .plan import plan
from .table import compare_many


def _groups(spec, qrels, queries, min_rel):
    if spec == 'qrels':
        return groups_from_qrels(qrels, queries, min_rel)
    if spec == 'none':
        return list(queries)
    mapping = {}
    with open(spec) as fh:
        for i, line in enumerate(fh, 1):
            cols = line.split()
            if cols and not cols[0].startswith('#'):
                if len(cols) < 2:
                    raise ValueError(f'{spec}:{i}: expected "query_id group"')
                mapping[cols[0]] = cols[1]
    missing = [q for q in queries if q not in mapping]
    if missing:
        raise ValueError(f'{len(missing)} queries have no group in {spec} (e.g. {missing[0]!r})')
    return [mapping[q] for q in queries]


def _scale(metric, scale):
    return scale if scale is not None else (
        100.0 if metric.lower().startswith(('r@', 'hit@', 'success@', 'recall@', 'p@')) else 1.0)


def _scores(files, qrels, queries, a, metric):
    return np.stack([per_query(read_run(f, ties=a.ties, third_column=a.third_column), qrels, metric, queries,
                               missing='zero' if a.allow_missing else 'error', gain=a.gain, min_rel=a.min_rel)
                     for f in files])


def _system_name(files):
    """A system's default name: its run file name, with a trailing seed tag (_s0, -seed3, ...) removed."""
    stem = Path(files[0]).stem
    return re.sub(r'[_.-](s|seed|run)?\d+$', '', stem) or stem if len(files) > 1 else stem


def _metrics(spec):
    return [m.strip() for m in spec.split(',') if m.strip()]


def _parser():
    p = argparse.ArgumentParser(prog='retriewell', description='Hygiene checks for retrieval evaluation.')
    p.add_argument('--version', action='version', version=__version__)
    sub = p.add_subparsers(dest='cmd', required=True)

    def run_options(c):
        c.add_argument('--qrels', required=True, help='TREC qrels or a 3-column query/doc/relevance file')
        c.add_argument('--metric', default='R@1', help=METRICS + '. Several: comma-separated')
        c.add_argument('--group-by', default='qrels', metavar='qrels|none|FILE',
                       help='"qrels" (default): queries with the same relevant documents form a group (captions of '
                            'an image, paraphrases of a scenario). "none": every query on its own (ordinary IR test '
                            'collections). Or a file of "query_id group" lines, e.g. the topic of each query variant')
        c.add_argument('--min-rel', type=int, default=1, help='smallest relevance counted as relevant (trec_eval -l)')
        c.add_argument('--third-column', choices=['auto', 'rank', 'score'], default='auto',
                       help='for 3-column runs: is the third column a rank (MS MARCO) or a score? (default: auto)')
        c.add_argument('--allow-missing', action='store_true', help='score queries missing from a run as 0')
        c.add_argument('--ties', choices=['trec_eval', 'file'], default='trec_eval')
        c.add_argument('--gain', choices=['linear', 'exp'], default='linear', help='nDCG gain (trec_eval: linear)')
        c.add_argument('--scale', type=float, help='multiply scores (default 100 for R@k / recall@k, else 1)')
        c.add_argument('--json', action='store_true')

    def seed_options(c):
        c.add_argument('--crossed', metavar='FILE', help='a second grouping that cuts across the first, as '
                       '"query_id group" lines (e.g. the wording template of each query): two-way clustering')
        c.add_argument('--crossed-unit', default='template', help='what a crossed group is called')
        c.add_argument('--weight', choices=['query', 'group'], default='query',
                       help='"group": each group counts equally (mean of group means), e.g. topics with unequal '
                            'numbers of query variants')
        c.add_argument('--paired-seeds', action='store_true', help='seed i of A and of B share seed and data order')
        c.add_argument('--estimand', choices=['recipe', 'checkpoints'],
                       help='with several seeds: are the training setups different (default), or these models?')
        c.add_argument('--deterministic', action='append', default=[], metavar='NAME',
                       help='a system without training randomness (e.g. BM25): adds no seed noise; repeatable')
        c.add_argument('--sesoi', type=float,
                       help='smallest gap that matters, in reported units (points for R@k); enables "equivalent"')

    c = sub.add_parser('check', help='is the gap between two systems real?')
    c.add_argument('-a', action='append', required=True, metavar='RUN', help='run of system A (repeat per seed)')
    c.add_argument('-b', action='append', required=True, metavar='RUN', help='run of system B (repeat per seed)')
    run_options(c)
    c.add_argument('--unit', default='item', help='what a group is called, e.g. image, video, scenario, topic')
    c.add_argument('--names', nargs=2, metavar=('A', 'B'), help='default: the first run file names')
    seed_options(c)
    c.add_argument('--exit-code', action='store_true', help='exit 1 unless A is detected as better (for CI)')

    t = sub.add_parser('table', help='compare several systems (Holm-corrected), on one or more metrics')
    t.add_argument('-s', action='append', required=True, metavar='NAME=RUN[,RUN...]',
                   help='a system and its run file(s), one per seed; repeat for each system')
    run_options(t)
    t.add_argument('--unit', default='item')
    t.add_argument('--baseline', help='compare every system with this one only (default: all pairs)')
    seed_options(t)
    t.add_argument('--format', choices=['text', 'markdown', 'latex'], default='text')

    pl = sub.add_parser('plan', help='can a test set detect a target gap, and with how many seeds?')
    pl.add_argument('--target', type=float, required=True)
    pl.add_argument('--se-test', type=float, help='test-set SE of the gap without seed noise (from `check`)')
    pl.add_argument('--groups', type=int); pl.add_argument('--per-group', type=float)
    pl.add_argument('--sd', type=float, help='per-query SD of the score difference')
    pl.add_argument('--icc', type=float, help='ICC of the per-query difference within groups')
    pl.add_argument('--seed-sd', type=float, nargs='+', help='seed SD of a system mean (one value, or one per system)')
    pl.add_argument('--max-seeds', type=int, default=20)
    pl.add_argument('--json', action='store_true')

    co = sub.add_parser('consistency', help='(experimental) robustness of one system to how an item is worded')
    co.add_argument('run'); run_options(co)
    co.add_argument('--k', type=int, default=2, help='worst / best of k random wordings (default 2)')
    co.add_argument('--lower-is-better', action='store_true')

    sub.add_parser('floors', help='illustrative noise floors measured on common benchmarks')
    return p


def _run(a):
    if a.cmd == 'floors':
        print(floors_table()); return 0
    if a.cmd == 'plan':
        if a.se_test is None and None in (a.groups, a.per_group, a.sd, a.icc):
            raise ValueError('give --se-test, or all of --groups, --per-group, --sd and --icc')
        sd = None if a.seed_sd is None else (a.seed_sd[0] if len(a.seed_sd) == 1 else tuple(a.seed_sd[:2]))
        r = plan(a.target, se_test=a.se_test, n_groups=a.groups, per_group=a.per_group, sd=a.sd, icc=a.icc,
                 seed_sd=sd, max_seeds=a.max_seeds)
        print(json.dumps(r.to_dict(), indent=2) if a.json else r); return 0
    qrels = read_qrels(a.qrels)
    queries = judged_queries(qrels, a.min_rel)
    skipped = len(qrels) - len(queries)
    if skipped:
        warnings.warn(f'{skipped} judged queries have no relevant document and are not scored.')
    groups = _groups(a.group_by, qrels, queries, a.min_rel)
    metrics = _metrics(a.metric)
    if a.cmd == 'consistency':
        r = consistency(_scores([a.run], qrels, queries, a, metrics[0])[0], groups, k=a.k,
                        higher_is_better=not a.lower_is_better, scale=_scale(metrics[0], a.scale))
        print(json.dumps(r.to_dict(), indent=2) if a.json else r); return 0
    opts = dict(unit=a.unit, paired_seeds=a.paired_seeds, sesoi=a.sesoi, estimand=a.estimand, weight=a.weight,
                crossed=_groups(a.crossed, qrels, queries, a.min_rel) if a.crossed else None,
                crossed_unit=a.crossed_unit)
    if a.cmd == 'table':
        systems = {}
        for spec in a.s:
            if '=' not in spec:
                raise ValueError(f'-s expects NAME=RUN[,RUN...], got {spec!r}')
            name, files = spec.split('=', 1); systems[name] = files.split(',')
        tables = [compare_many({n: _scores(f, qrels, queries, a, m) for n, f in systems.items()}, groups,
                               baseline=a.baseline, metric=m, scale=_scale(m, a.scale),
                               deterministic=tuple(a.deterministic), **opts) for m in metrics]
        if a.json:
            print(json.dumps([t.to_dict() for t in tables], indent=2)); return 0
        render = {'text': str, 'markdown': lambda t: t.to_markdown(), 'latex': lambda t: t.to_latex()}[a.format]
        print('\n\n'.join(render(t) for t in tables)); return 0
    names = a.names or (_system_name(a.a), _system_name(a.b))
    opts['deterministic'] = (names[0] in a.deterministic, names[1] in a.deterministic)
    results = [compare(_scores(a.a, qrels, queries, a, m), _scores(a.b, qrels, queries, a, m), groups, names=names,
                       metric=m, scale=_scale(m, a.scale), **opts) for m in metrics]
    if a.json:
        out = [r.to_dict() for r in results]
        print(json.dumps(out[0] if len(out) == 1 else out, indent=2))
    else:
        print('\n\n'.join(f'{r}\n\n{r.sentence()}' for r in results))
    return 0 if (not a.exit_code or all(r.verdict == A_BETTER for r in results)) else 1


def main(argv=None):
    a = _parser().parse_args(argv)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        try:
            code = _run(a)
        except (ValueError, OSError, OverflowError) as e:
            code = 2; print(f'retriewell: error: {e}', file=sys.stderr)
    for w in caught:
        print(f'retriewell: warning: {w.message}', file=sys.stderr)
    return code


if __name__ == '__main__':
    sys.exit(main())
