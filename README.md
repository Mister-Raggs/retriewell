# retriewell

**Seed-aware, clustered confidence intervals for retrieval results.** It tells you whether a gain holds up, how big
a gap your comparison could detect, and how many seeds your next experiment needs. It reads standard run and qrels
files or similarity matrices.

Retrieval benchmarks give each item several queries: five captions per image on COCO and Flickr30k, about 40 per
video on MSVD, many paraphrases per scenario on templated benchmarks. On MSVD the usual per-caption error bars are
about 3x too small. They are then scored as if every query were
independent. They aren't. And a single training run can't say whether a small gain came from the method or the seed.

retriewell:
- groups queries by the item they describe;
- when you give it several runs per system, counts training-seed noise as noise;
- reports the interval, a p-value, the gap the comparison could detect, and a verdict.

The statistics are standard (cluster-robust CR2 errors with Bell-McCaffrey degrees of freedom, as in
[Miller 2024](https://arxiv.org/abs/2411.00640) and [errorbars](https://github.com/antonsoo/errorbars)). What
retriewell adds is the retrieval side and the seeds: see [How it compares](#how-it-compares).

```
pip install -e .        # not on PyPI yet
```

## Example: two training recipes, 10 seeds each (bundled Flickr30k data)

```
5 epochs vs 10 epochs (R@1)  (5,000 queries in 1,000 images)
  scores           74.76 vs 75.04   gap -0.28 (10 epochs higher)
  question         is one training setup better than the other, allowing for training luck (seeds) and the test set?
  95% interval     [-0.66, +0.10], p = 0.139   (if queries were independent: [-0.65, +0.09])
  grouping         widens error bars 1.17x; ~3,625 effective independent queries (design effect 1.38)
  seed noise       SE 0.16 from seeds vs 0.09 from the test set (10 and 10 seeds)
  detectable gap   for this pair on this test set, a true gap of ~0.53 would be detected 80% of the time
  verdict          INCONCLUSIVE: the data are consistent with gaps from -0.66 to +0.10.
```

One run of each recipe (seed 3) shows the 5-epoch recipe *ahead* by 0.24, also inconclusive. Single runs point the
wrong way surprisingly often.

## Which question are you asking?

With several seeds, there are two different questions, and tools that don't say which one they answer can mislead:

| `estimand=` | Question | Noise counted |
| --- | --- | --- |
| `'recipe'` (default) | Is one training setup better than the other? | Test set and training seeds |
| `'checkpoints'` | Do these particular trained models differ? | Test set only (seeds averaged) |

Method papers usually make recipe claims. Averaging seeds and running a test-set-only test (what most tools do)
answers the checkpoint question. In our simulations it gives 10-40% false detections for recipe claims when seed
noise shifts whole runs. A single run can only answer the checkpoint question, and the output says so.

## Use it

```python
import retriewell as rw

# Two systems: per-query scores (one row per seed if you have several) and one group label per query
r = rw.compare(ours, baseline, groups=image_ids, names=("ours", "baseline"), unit="image", metric="R@1", scale=100)
print(r); r.sentence(); r.to_dict()

# Several systems, Holm-corrected; print(t), t.to_markdown() or t.to_latex()
t = rw.compare_many({"ours": ours, "base": base, "abl": abl}, groups=image_ids, baseline="base", scale=100)

# The standard cross-modal table from similarity matrices (one matrix, or a list with one per seed)
t = rw.compare_crossmodal({"ours": [sim_s0, sim_s1, sim_s2], "baseline": sim_base}, item_of_query=caption_to_image)

# Two groupings that cut across each other (each query has an item AND a wording template): two-way clustering
r = rw.compare(ours, base, groups=item_ids, crossed=template_ids, unit="scenario", crossed_unit="template")

# IR topics with different numbers of query variants: weight every topic equally
r = rw.compare(ours, base, groups=topic_ids, unit="topic", weight="group")

# Also resample the retrieval pool, not just the queries (needs similarity matrices)
print(rw.gallery_bootstrap(sim_ours, sim_base, item_of_query=caption_to_image, k=1))
```

`compare_crossmodal` reports T2I and I2T R@1/5/10 plus RSUM:

```
metric    comparison        A      B      gap    95% CI          p        p (Holm)  verdict       detectable
T2I R@1   ours vs baseline  27.33  24.61  +2.73  [+1.34, +4.12]  0.0005   0.0005    a-better      1.96
I2T R@1   ours vs baseline  53.1   49.9   +3.2   [-1.8, +8.3]    0.148    0.148     inconclusive  6.8
...
RSUM      ours vs baseline  365.3  344.9  +20.4  [+9.5, +31.2]   0.0079   0.0079    a-better      14.3
```

How the table is built:
- T2I rows are grouped by image.
- I2T and RSUM have one score per image.
- Holm's correction is applied within each metric.

**Helpers:**
- `rw.ranks_from_similarity(sim, gold)` gives 0-based ranks. It also accepts several gold items per query, for
  image-to-text.
- `rw.hits_from_ranks(ranks, k)` gives hit@k.
- `rw.read_run`, `rw.read_qrels`, `rw.per_query` and `rw.groups_from_qrels` work with files.

**Verdicts:**

| Verdict | Meaning |
| --- | --- |
| `a-better` / `b-better` | The interval excludes zero. In a table, this is after Holm's correction. |
| `inconclusive` | The data are consistent with the interval shown. Not evidence that the systems are equal. |
| `not-established` | Would pass a test that treats queries as independent, but not a grouped one: the over-claim this tool catches. |
| `equivalent` | Only with `sesoi=` (the smallest gap that matters, in reported units): the interval lies inside ±sesoi. |

Lead with the interval, not the label.

## Plan an experiment

```python
print(rw.plan(0.5, comparison=pilot))     # pilot: a compare() result, ideally with 3+ seeds per system
```

```
target gap 0.5; test-set SE 0.0898; seed SD 0.357
  seeds per system -> smallest gap detected 80% of the time
    1 -> 1.44
    3 -> 0.85
   10 -> 0.51
  Detectable with 11 seed(s) per system.
```

How it plans:
- Plan from a pilot pair similar to the one you'll test: the detectable gap depends on how often the two systems
  disagree.
- A single-run pilot overstates the test-set noise, and the planner says so.
- It stops you if the target and the pilot use different units (points vs fractions).

## Command line

```
retriewell check -a ours.run -b base.run --qrels qrels.txt --metric R@1 --unit image
retriewell check -a ours_s0.run -a ours_s1.run -a ours_s2.run -b base_s0.run -b base_s1.run -b base_s2.run --qrels q.txt
retriewell table -s ours=s0.run,s1.run,s2.run -s base=b0.run,b1.run,b2.run -s bm25=bm25.run --qrels q.txt \
                 --metric ndcg@10,ap --group-by none --baseline bm25 --format latex
retriewell plan --target 0.5 --se-test 0.09 --seed-sd 0.36
retriewell floors
```

**Grouping** (`--group-by`):

| Option | Groups | Use for |
| --- | --- | --- |
| `qrels` (default) | Queries with identical relevant sets | Captions of an image, paraphrases of a scenario |
| `none` | Every query alone | Ordinary IR test collections |
| `FILE` | `query_id group` lines | Query variants of a topic |

**Metrics:**
- `hit@k` / `success@k`: any relevant document in the top k, the image and video retrieval "R@k".
- `R@k`: the same, accepted only when every query has a single relevant document, because in IR R@k means recall.
- `recall@k`, `P@k`, `ndcg@k`, `ndcg`, `rr`, `rprec`, `ap`.
- Several at once: `--metric ndcg@10,ap`.

**Conventions:** these follow trec_eval, and per-query scores match pytrec_eval exactly.
- Ties are broken by doc id, descending.
- nDCG gain is linear (`--gain exp` for 2^rel - 1).
- `--min-rel` sets the relevance threshold.
- Queries with no relevant document are not scored. trec_eval counts them as 0, so means can differ slightly.

**Formats:**
- qrels: TREC or 3-column BEIR.
- runs: TREC, or 3 columns, where the third column is read as ranks if it is exactly 1..n per query and as scores
  otherwise (`--third-column`).
- A run that misses judged queries is an error (`--allow-missing` to score them 0).

**Units:** `--sesoi` and plan targets are in reported units: points for R@k, hit@k and recall@k, which are scaled by
100.

## Glossary

| Term | Meaning |
| --- | --- |
| Interval | 95% CI of the gap, queries grouped by item: CR2 standard error, Bell-McCaffrey degrees of freedom. With seeds: seed and test-set noise combined (Satterthwaite). With `crossed=`: two-way clustering (Cameron, Gelbach and Miller), never narrower than either one-way interval. |
| If queries were independent | The interval most papers implicitly use. |
| Design effect | How much grouping inflates the variance; error bars widen by its square root. |
| Detectable gap | For this pair on this test set: the true gap found 80% of the time at the 5% level. Smaller for pairs that disagree less. |
| Effective groups | n² / Σ size². Below about 50, intervals are approximate; below 2, unreliable. |

## What it supports

| Scenario | Status |
| --- | --- |
| Captions per image or video; paraphrases sharing a relevant set | Supported (grouping from qrels) |
| Cross-modal tables (T2I and I2T R@k, RSUM) from similarity matrices | Supported |
| Several systems, several metrics | Supported (Holm) |
| Seeds, independent or paired | Supported. Use 3+ per system, ideally 5+ |
| IR, one query per topic / query variants | `--group-by none` / a topic file |
| Nested designs (passage > question > paraphrase) | Pass the top level |
| Crossed designs (item x template, clip x source video) | `crossed=` / `--crossed FILE` (two-way clustering) |
| Topics with unequal numbers of query variants | `weight="group"` / `--weight group` |
| Uncertainty from the retrieval pool itself | `gallery_bootstrap` (similarity matrices) |
| Private data | Fully offline; outputs contain only names and numbers |

**Limitations:**
- The standard interval treats the retrieval pool (the gallery) as fixed. `gallery_bootstrap` resamples it too, for
  query-to-item hit@k from similarity matrices.
- Two-way clustering needs enough groups in both groupings (it warns below about 50 effective groups).
- `consistency` (worst and best of k random wordings per item) is experimental.

## How it compares

| | retriewell | errorbars | evalci | ranx |
| --- | --- | --- | --- | --- |
| Clustered SE, single run | CR2 + Bell-McCaffrey (matches errorbars to 1e-13) | CR2 + Bell-McCaffrey | cluster bootstrap (opt-in) | no |
| Training seeds as noise (recipe claims) | yes | no | no | no |
| Detectable gap / power | yes, plus seed planning | yes | yes | no |
| Several systems, multiple-comparison correction | Holm | Holm | Holm / BH | Tukey HSD (per query) |
| Equivalence (smallest gap that matters) | yes | no | no | no |
| Run/qrels input, grouping from qrels, IR metrics | yes | no | no | yes (no grouping) |
| LLM-eval logs, HTML reports | no | yes | some | no |

For LLM evaluations, use errorbars. For retrieval results, especially with seeds or several captions per item, use
retriewell.

## How it was checked

- **Paper reproduction:** the tests reproduce the paper's numbers from the same per-query ranks (Flickr30k, public
  data).
- **Simulations with a known answer:** false-detection rates stay near 5% for:
  - single runs;
  - very unbalanced groups;
  - 2, 3 and 5 seeds;
  - crossed item x template designs: two-way gives 4-5%, where one-way gives 18-35%.
- **Cross-checks against other tools:**
  - statsmodels and errorbars for standard errors and degrees of freedom;
  - pytrec_eval for metrics;
  - brute-force code for the seed estimator.

Paper: *How Much of a Retrieval Gain Is Noise?* (Kachroo, 2026; preprint forthcoming). MIT licence.
