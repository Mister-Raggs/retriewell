import json
import math

import numpy as np
import pytest

import retriewell as rw
from retriewell.cli import main

QRELS = """q1 0 d1 1
q2 0 d1 1
q3 0 d2 1
q4 0 d2 1
q5 0 d3 1
q5 0 d4 2
"""
RUN = """q1 Q0 d1 1 0.9 x
q1 Q0 d2 2 0.5 x
q2 Q0 d2 1 0.9 x
q2 Q0 d1 2 0.8 x
q3 Q0 d2 1 0.7 x
q4 Q0 d9 1 0.9 x
q4 Q0 d2 2 0.1 x
q5 Q0 d4 1 0.9 x
q5 Q0 d7 2 0.5 x
q5 Q0 d3 3 0.4 x
"""


@pytest.fixture
def files(tmp_path):
    (tmp_path / 'qrels').write_text(QRELS); (tmp_path / 'ours.run').write_text(RUN)
    (tmp_path / 'base.run').write_text(RUN.replace('q2 Q0 d2 1 0.9', 'q2 Q0 d2 1 0.1'))
    return tmp_path


def test_formats(tmp_path):
    (tmp_path / 'beir.tsv').write_text('query-id\tcorpus-id\tscore\n# comment\nq1\td1\t1.0\nq1\td2\t0\n')
    assert rw.read_qrels(tmp_path / 'beir.tsv') == {'q1': {'d1': 1, 'd2': 0}}
    (tmp_path / 'msmarco.tsv').write_text('q1\td2\t2\nq1\td1\t1\n')
    assert rw.read_run(tmp_path / 'msmarco.tsv') == {'q1': ['d1', 'd2']}
    (tmp_path / 'bad').write_text('q1 d1\n')
    with pytest.raises(ValueError, match='bad:1'):
        rw.read_run(tmp_path / 'bad')


def test_duplicates_and_ties(tmp_path):
    (tmp_path / 'dup').write_text('q1 Q0 d1 1 0.9 x\nq1 Q0 d1 2 0.8 x\nq1 Q0 d2 3 0.5 x\n')
    with pytest.warns(UserWarning, match='duplicate'):
        run = rw.read_run(tmp_path / 'dup')
    assert run == {'q1': ['d1', 'd2']}
    assert rw.per_query(run, {'q1': {'d1': 1}}, 'ap')[0] == 1.0
    (tmp_path / 'tie').write_text('q1 Q0 da 1 0.5 x\nq1 Q0 db 2 0.5 x\n')
    assert rw.read_run(tmp_path / 'tie')['q1'] == ['db', 'da']                  # trec_eval: doc id descending
    assert rw.read_run(tmp_path / 'tie', ties='file')['q1'] == ['da', 'db']


def test_groups_from_qrels(files):
    qrels = rw.read_qrels(files / 'qrels')
    assert rw.groups_from_qrels(qrels, ['q1', 'q2', 'q3', 'q5']) == ['d1', 'd1', 'd2', 'd3|d4']
    with pytest.warns(UserWarning, match='share relevant documents'):
        rw.groups_from_qrels({'a': {'d1': 1}, 'b': {'d1': 1, 'd2': 1}})


def test_metrics(files):
    qrels, run = rw.read_qrels(files / 'qrels'), rw.read_run(files / 'ours.run')
    assert list(rw.per_query(run, qrels, 'hit@1')) == [1, 0, 1, 0, 1]
    assert list(rw.per_query(run, qrels, 'success@1')) == [1, 0, 1, 0, 1]
    with pytest.raises(ValueError, match='ambiguous'):
        rw.per_query(run, qrels, 'R@1')                                         # q5 has two relevant documents
    assert list(rw.per_query(run, qrels, 'R@1', ['q1', 'q2', 'q3'])) == [1, 0, 1]
    assert list(rw.per_query(run, qrels, 'rr')) == [1, 0.5, 1, 0.5, 1]
    assert rw.per_query(run, qrels, 'P@2')[4] == 0.5
    assert rw.per_query(run, qrels, 'ndcg')[4] == pytest.approx((2 + 1 / 2) / (2 + 1 / math.log2(3)))
    assert rw.per_query(run, qrels, 'ap')[4] == pytest.approx((1 + 2 / 3) / 2)
    assert rw.per_query(run, qrels, 'rprec')[4] == pytest.approx(0.5)
    assert rw.per_query(run, qrels, 'recall@2')[4] == pytest.approx(0.5)
    assert rw.per_query(run, qrels, 'ndcg@3')[4] == pytest.approx((2 + 1 / 2) / (2 + 1 / math.log2(3)))
    assert rw.per_query(run, qrels, 'ndcg@3', gain='exp')[4] == pytest.approx((3 + 1 / 2) / (3 + 1 / math.log2(3)))
    with pytest.raises(ValueError, match='unknown metric'):
        rw.per_query(run, qrels, 'MAP@5x')
    with pytest.raises(ValueError, match='at least 1'):
        rw.per_query(run, qrels, 'ndcg@0')


def test_missing_queries(files):
    qrels, run = rw.read_qrels(files / 'qrels'), rw.read_run(files / 'ours.run')
    del run['q3']
    with pytest.raises(ValueError, match='1 of 5'):
        rw.per_query(run, qrels, 'hit@1')
    with pytest.warns(UserWarning):
        assert rw.per_query(run, qrels, 'hit@1', missing='zero')[2] == 0
    with pytest.raises(ValueError, match='different query ids'):
        rw.per_query({'Q1': ['d1']}, qrels, 'hit@1')


def test_ranks_helpers():
    sim = np.array([[0.9, 0.1, 0.5], [0.2, 0.3, 0.8]])
    assert list(rw.ranks_from_similarity(sim, [0, 1])) == [0, 1]
    with pytest.warns(UserWarning, match='0-based'):
        rw.hits_from_ranks([1, 2, 3])


def test_plan():
    p = rw.plan(1.0, se_test=0.2, seed_sd=0.4)
    assert rw.mde(0.2, 0.4, p.seeds_needed) <= 1.0 < rw.mde(0.2, 0.4, p.seeds_needed - 1)
    hopeless = rw.plan(0.5, se_test=0.3, seed_sd=0.1, max_seeds=20)
    assert hopeless.seeds_needed is None and rw.mde(0.3 / math.sqrt(hopeless.test_size_factor), 0.1, 20) \
        == pytest.approx(0.5)
    assert rw.mde(0.2, (0.1, 0.5), 4) > rw.mde(0.2, 0.3, 4)
    design = rw.plan(1.0, n_groups=1000, per_group=5, sd=0.45, icc=0.2)
    assert design.se_test == pytest.approx(0.45 / math.sqrt(5000) * math.sqrt(1.8))
    for bad in (dict(target=0, se_test=1), dict(target=1, se_test=1, max_seeds=0)):
        with pytest.raises(ValueError):
            rw.plan(**bad)
    with pytest.raises(ValueError):
        rw.mde(0.1, 0.1, 0)


def test_plan_from_pilot():
    rng = np.random.default_rng(0); k, m = 500, 5; g = np.arange(k).repeat(m); item = rng.normal(0, 1, k).repeat(m)
    run = lambda shift: item + rng.normal(0, 1, k * m) + shift + rng.normal(0, 0.05)
    multi = rw.compare(np.stack([run(0.1) for _ in range(4)]), np.stack([run(0) for _ in range(4)]), g)
    single = rw.compare(run(0.1), run(0), g)
    p_multi, p_single = rw.plan(0.2, comparison=multi), rw.plan(0.2, comparison=single, seed_sd=0.05)
    assert p_multi.se_test == multi.se_test_only and p_multi.seed_sd[0] > 0
    assert p_single.notes and p_single.se_test == single.se_test > p_multi.se_test
    with pytest.raises(ValueError):
        rw.plan(0.2, comparison=multi, se_test=0.1)


def test_consistency_does_not_depend_on_queries_per_item():
    rng = np.random.default_rng(1)
    def worst(m):
        p = rng.uniform(0.2, 0.9, 3000).repeat(m)
        return rw.consistency((rng.uniform(size=len(p)) < p).astype(float), np.arange(3000).repeat(m)).worst_of_k
    assert worst(3) == pytest.approx(worst(12), abs=0.02)
    lat = rw.consistency([10, 30, 20, 40], [0, 0, 1, 1], higher_is_better=False)
    assert lat.worst_of_k == 35 and lat.mean == 25
    with pytest.raises(ValueError, match='no item'):
        rw.consistency([1, 0], [0, 1])


def test_cli(files, capsys):
    q, ours, base = str(files / 'qrels'), str(files / 'ours.run'), str(files / 'base.run')
    assert main(['check', '-a', ours, '-b', base, '--qrels', q, '--metric', 'hit@1', '--json']) == 0
    out = json.loads(capsys.readouterr().out)
    assert out['name_a'] == 'ours' and out['n_groups'] == 3 and out['metric'] == 'hit@1'
    assert main(['check', '-a', ours, '-b', base, '--qrels', q, '--metric', 'hit@1', '--exit-code']) == 1
    assert 'cluster-robust' in capsys.readouterr().out
    (files / 'topics').write_text('q1 t1\nq2 t1\nq3   t2\nq4 t2\nq5 t2\n')
    assert main(['check', '-a', ours, '-b', base, '--qrels', q, '--metric', 'rr', '--group-by', str(files / 'topics'),
                 '--json']) == 0
    assert json.loads(capsys.readouterr().out)['n_groups'] == 2
    assert main(['check', '-a', ours, '-b', base, '--qrels', q, '--metric', 'rr,ap', '--group-by', 'none',
                 '--json']) == 0
    out = json.loads(capsys.readouterr().out)
    assert [o['metric'] for o in out] == ['rr', 'ap'] and out[0]['n_groups'] == 5
    assert main(['table', '-s', f'ours={ours}', '-s', f'base={base}', '-s', f'two={ours},{base}', '--qrels', q,
                 '--metric', 'rr', '--format', 'markdown']) == 0
    md = capsys.readouterr().out
    assert md.count('| rr |') == 3 and 'Holm' in md
    (files / 'templates').write_text('q1 x\nq2 y\nq3 x\nq4 y\nq5 x\n')
    assert main(['check', '-a', ours, '-b', base, '--qrels', q, '--metric', 'rr', '--crossed', str(files / 'templates'),
                 '--json']) == 0
    assert json.loads(capsys.readouterr().out)['n_groups_crossed'] == 2
    assert main(['check', '-a', ours, '-b', base, '--qrels', q, '--metric', 'rr', '--weight', 'group', '--json']) == 0
    assert json.loads(capsys.readouterr().out)['weight'] == 'group'
    assert main(['plan', '--target', '1', '--se-test', '0.2', '--seed-sd', '0.3', '0.4']) == 0
    assert 'seeds per system' in capsys.readouterr().out
    assert main(['floors']) == 0 and 'Illustrative' in capsys.readouterr().out


def test_cli_errors_are_messages(files, capsys):
    assert main(['check', '-a', 'nope.run', '-b', 'nope.run', '--qrels', str(files / 'qrels')]) == 2
    assert main(['check', '-a', str(files / 'ours.run'), '-b', str(files / 'ours.run'), '--qrels',
                 str(files / 'qrels'), '--metric', 'P@0']) == 2
    (files / 'empty').write_text('query-id corpus-id score\n')
    assert main(['check', '-a', str(files / 'ours.run'), '-b', str(files / 'ours.run'), '--qrels',
                 str(files / 'empty')]) == 2
    (files / 'infrel').write_text('q1 0 d1 inf\n')
    assert main(['check', '-a', str(files / 'ours.run'), '-b', str(files / 'ours.run'), '--qrels',
                 str(files / 'infrel')]) == 2
    assert main(['plan', '--target', '1', '--groups', '0', '--per-group', '5', '--sd', '1', '--icc', '0.1']) == 2
    err = capsys.readouterr().err
    assert err.count('retriewell: error') == 5 and 'Traceback' not in err


def test_three_column_runs(tmp_path):
    (tmp_path / 'scores.tsv').write_text('q1\td1\t0.9\nq1\td2\t0.1\n')
    assert rw.read_run(tmp_path / 'scores.tsv') == {'q1': ['d1', 'd2']}          # scores: higher first
    (tmp_path / 'ranks.tsv').write_text('q1\td2\t2\nq1\td1\t1\n')
    assert rw.read_run(tmp_path / 'ranks.tsv') == {'q1': ['d1', 'd2']}           # ranks 1..n: lower first
    (tmp_path / 'intscores.tsv').write_text('q1\td1\t7\nq1\td2\t3\n')
    assert rw.read_run(tmp_path / 'intscores.tsv') == {'q1': ['d1', 'd2']}      # integers but not 1..n: scores
    assert rw.read_run(tmp_path / 'intscores.tsv', third_column='rank') == {'q1': ['d2', 'd1']}
    (tmp_path / 'nan.run').write_text('q1 Q0 d1 1 nan x\n')
    with pytest.raises(ValueError, match='nan.run:1'):
        rw.read_run(tmp_path / 'nan.run')


def test_similarity_helpers():
    sim = np.array([[0.9, 0.1], [0.2, 0.8], [0.7, 0.75]])
    assert list(rw.ranks_from_similarity(sim, [0, 1, 0])) == [0, 0, 1]
    assert list(rw.ranks_from_similarity(sim.T, [[0, 2], [1]])) == [0, 0]     # image-to-text, several gold captions
    bad = sim.copy(); bad[0, 0] = np.nan
    with pytest.raises(ValueError, match='NaN'):
        rw.ranks_from_similarity(bad, [0, 1, 0])
    with pytest.raises(ValueError, match='transposed'):
        rw.ranks_from_similarity(sim.T, [0, 1, 0])


def test_crossmodal():
    rng = np.random.default_rng(0); items, per = 60, 5; own = np.arange(items).repeat(per)
    def sim(noise):
        s = rng.normal(0, 1, (items * per, items)); s[np.arange(items * per), own] += noise; return s
    a, b = sim(2.0), sim(1.0)
    sc = rw.crossmodal_scores(a, own)
    t2i = rw.ranks_from_similarity(a, own)
    assert sc['T2I R@1'][0].mean() == pytest.approx(rw.hits_from_ranks(t2i).mean() * 100)
    i2t = rw.ranks_from_similarity(a.T, [np.flatnonzero(own == j) for j in range(items)])
    assert sc['I2T R@5'][0].mean() == pytest.approx((i2t < 5).mean() * 100)
    rsum = sum(sc[f'{d} R@{k}'][0].mean() for d in ('T2I', 'I2T') for k in (1, 5, 10))
    assert sc['RSUM'][0].mean() == pytest.approx(rsum)
    table = rw.compare_crossmodal({'strong': a, 'weak': [b, sim(1.0)]}, own)
    assert len(table.rows) == 7 and all(r.comparison.diff > 0 for r in table.rows)
    assert '\\toprule' in table.to_latex() and 'RSUM' in str(table)


def test_holm_and_compare_many():
    assert rw.holm([0.01, 0.04, 0.03]) == pytest.approx([0.03, 0.06, 0.06])
    rng = np.random.default_rng(1); k, m = 200, 5; g = np.arange(k).repeat(m); item = rng.normal(0, 1, k).repeat(m)
    sys = {n: item + rng.normal(0, 1, k * m) for n in 'abcdef'}
    t = rw.compare_many(sys, g)
    assert len(t.rows) == 15 and all(r.p_holm >= r.comparison.p_value for r in t.rows)
    assert len(rw.compare_many(sys, g, baseline='a').rows) == 5
    downgraded = [r for r in t.rows if r.comparison.significant and r.verdict != r.comparison.verdict]
    assert all(r.p_holm >= 0.05 for r in downgraded)


def test_round3_tables_and_crossmodal():
    rng = np.random.default_rng(22); items = 80; per = rng.integers(2, 9, items); own = np.repeat(np.arange(items), per)
    own_with_spare = own                                                       # 10 extra distractor items below
    def sim(noise):
        s = rng.normal(0, 1, (len(own), items + 10)); s[np.arange(len(own)), own] += noise; return s
    a, b = sim(2.5), sim(2.0)
    sc = rw.crossmodal_scores(a, own_with_spare)
    rows = [sc[f'{d} R@{k}'][0].mean() for d in ('T2I', 'I2T') for k in (1, 5, 10)]
    assert sc['RSUM'][0].mean() == pytest.approx(sum(rows))                   # standard RSUM, unequal counts
    assert len(sc['I2T R@1'][0]) == items                                      # captionless items: distractors only
    t = rw.compare_crossmodal({'a': a, 'b': [b, sim(2.0)]}, own, unit='video', crossed=own % 3)
    assert [r.metric for r in t.rows][:2] == ['T2V R@1', 'V2T R@1']
    text = str(t)
    assert '[1]' in text and 'assumed for the other' in text                   # row warnings shown as footnotes
    t2 = rw.compare_crossmodal({'a': a, 'b': [b, sim(2.0)]}, own, unit='video', deterministic={'a'})
    assert 'assumed for the other' not in str(t2) and '\\multicolumn' in t2.to_latex()
    many = rw.compare_many({'x': a[:, 0], 'y': b[:, 0]}, own)
    assert 'metric' not in many.header


def test_round3_gallery_guards():
    rng = np.random.default_rng(23); own = np.arange(30).repeat(3); s = rng.normal(size=(90, 30))
    for bad in (dict(k=0), dict(reps=1)):
        with pytest.raises(ValueError):
            rw.gallery_bootstrap(s, s + 0.1, own, **bad)
    with pytest.raises(ValueError, match='one similarity matrix'):
        rw.gallery_bootstrap([s, s], s, own)
    with pytest.raises(ValueError, match='integer'):
        rw.gallery_bootstrap(s, s, own.astype(float))
    assert not hasattr(rw.gallery_bootstrap(s, s + rng.normal(0, .1, s.shape), own, reps=50), 'ci_percentile')


def test_round3_cli(files, capsys):
    q = str(files / 'qrels')
    for name in ('ours_s0.run', 'ours_s1.run', 'ours_s2.run'):
        (files / name).write_text(RUN)
    assert main(['check', '-a', str(files / 'ours_s0.run'), '-a', str(files / 'ours_s1.run'), '-a',
                 str(files / 'ours_s2.run'), '-b', str(files / 'base.run'), '--qrels', q, '--metric', 'rr',
                 '--deterministic', 'base', '--json']) == 0
    out = json.loads(capsys.readouterr().out)
    assert out['name_a'] == 'ours' and out['deterministic'] == [False, True]
    assert main(['plan', '--target', '1']) == 2
    assert '--se-test' in capsys.readouterr().err
