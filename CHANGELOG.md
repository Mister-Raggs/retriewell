# Changelog

## 0.5.1 (2026-12-06)

**Correction for 0.5.0 users.** The 0.5.0 quickstart compared the bundled example seeds as independent, but seed *i* of
both recipes shares its random seed and data order. If your seeds share randomness across the systems you compare
(same seed numbers and data order), rerun with `paired_seeds=True` (CLI `--paired-seeds`). Positively matched seeds
analysed as independent give intervals that are too wide; negatively matched seeds give intervals that are too narrow.
0.5.1 warns when seeds look matched but are not declared paired. The statistics themselves are unchanged.

From an outside statistical review and a validation study (paired and independent seeds, two simulators, held-out
scenarios, comparison with established tests).

- **Matched-seed warning:** when seed *i* of two systems looks matched (item-level agreement of seed residuals) but
  `paired_seeds` is not set, `compare()` says so. Pairing is never inferred automatically; declare it with
  `paired_seeds=True` (CLI `--paired-seeds`).
- **Docs:** the quickstart and `examples/flickr30k.py` declare the bundled example seeds as paired (they share data
  order across recipes). The independent-seed estimator is unchanged and still order-invariant.
- **Small-sample rule unchanged:** with fewer than 3 seeds, or a non-positive seed-free test-set estimate, the interval
  falls back to the conservative grouped + seed variance. Truncation at zero and jackknife degrees of freedom were
  validated as alternatives and not adopted (truncation over-rejects with 3 paired seeds; neither held up under
  negatively paired seeds).
- Internal: delete-one-seed jackknife of the test-set variance (`_test_only_var_jackknife`), used in validation.
- Tests for independent, positively and negatively paired seeds and the independent limit.

## 0.5.0 (2026-12-02)

First PyPI release. Fixes from a third review (a first-time user installing from GitHub, a statistical audit of the
0.4.0 features, a release check).

- **Tables:**
  - row warnings are shown as numbered footnotes in text, Markdown and LaTeX;
  - one number format per table;
  - no empty metric column.
- **`deterministic=`** (CLI `--deterministic NAME`): systems without training randomness (BM25, frozen models) add no
  seed noise, instead of silently borrowing the other system's.
- **RSUM:** with unequal captions per item it now equals the sum of the six row means (the standard definition).
- **Cross-modal tables:**
  - items without captions stay in the pool as distractors;
  - `unit="video"` labels rows T2V/V2T;
  - `crossed=` applies to the query-level rows.
- **Estimand:** defaults to `'recipe'` with seeds and `'checkpoints'` for single runs, with a warning if `'recipe'` is
  requested without seeds. The seed-free test SE is computed for both, so `plan()` works from a checkpoint pilot.
- **Crossed grouping:**
  - falls back to one-way, with a warning, when the second grouping has one group or equals the first;
  - notes that it is conservative below about 10 crossed groups;
  - warnings name the right dimension.
- **`weight="group"`:** the output says these are means of group means, drops the meaningless "if independent"
  interval, and warns below 50 groups.
- **`gallery_bootstrap`:**
  - documented as conservative (SE about 5-15% high when the pool has no effect);
  - the off-centre percentile interval is removed;
  - input checks.
- **Smaller fixes:**
  - the CLI strips seed tags from default system names;
  - clearer `plan` errors;
  - `p < 0.0001` wording;
  - a hint when seeds are passed as columns;
  - a warning when scores are scaled twice.
- **Packaging:**
  - `rw.example_data()` ships the Flickr30k example inside the package;
  - README rewritten for PyPI;
  - Python version classifiers;
  - Homepage and Changelog URLs.


## 0.4.0 (GitHub only)

- **Crossed groupings:** `crossed=` / `--crossed FILE` gives two-way cluster-robust intervals (Cameron, Gelbach and
  Miller 2011), with seeds too. On items x templates, false detections fall from 18-35% (one-way) to 4-5%.
- **Per-group weighting:** `weight='group'` / `--weight group` weights each group equally, e.g. IR topics with unequal
  numbers of query variants.
- **`gallery_bootstrap`:** resamples the retrieval pool as well as the queries, from similarity matrices, and reports
  how much the fixed-pool interval understates.


## 0.3.0 (local)

Fixes and features from a second review by users of errorbars, evalci and ranx.

- **Estimand:** with seeds, `estimand='recipe'` (default, training luck counts) or `'checkpoints'` (test set only).
  Every output states the question it answers.
- **Statistics:**
  - Bell-McCaffrey degrees of freedom (match errorbars), replacing the more conservative effective-groups rule;
  - p-values;
  - the naive comparison uses t, so `not-established` can no longer fire without grouping;
  - a loud warning when one group dominates;
  - a stronger loader-mismatch check.
- **New:**
  - `compare_many` (Holm; text, Markdown and LaTeX tables);
  - `compare_crossmodal` and `crossmodal_scores` (T2I/I2T R@k and RSUM from similarity matrices);
  - multi-gold `ranks_from_similarity`;
  - CLI `table`, comma-separated `--metric`, `--group-by none`, `--estimand`, `--min-rel`, `--third-column`.
- **Metrics:** `hit@k`/`success@k`, `P@k`, `ndcg` without a cut-off. `R@k` is refused when queries have several
  relevant documents, because it means recall in IR.
- **Fixed silent errors:**
  - 3-column runs with scores were read as ranks;
  - NaN similarities counted as hits;
  - NaN/inf scores and relevance were accepted;
  - large integer group ids merged;
  - missing labels (NA, NaT) were accepted;
  - plan targets in the wrong units went unnoticed;
  - non-finite `scale`;
  - zero-variance gaps gave no warning;
  - the t quantile was capped at 1000.
- **CLI errors instead of tracebacks** for empty qrels, infinite relevance and `plan --groups 0`.
- **README:** corrected claims about errorbars, and a comparison table.


## 0.2.0 (local)

Hardening after an independent review.

- **Verdicts:** directional (`a-better` / `b-better`), plus `inconclusive` (with the interval),
  `not-established` (passes only a naive test) and `equivalent` (with `sesoi=`, two one-sided tests). Single-run
  detections are labelled "for these checkpoints".
- **Seeds:**
  - The seed-free test-set variance uses an all-pairs U-statistic, so it no longer depends on seed order.
  - Intervals use a Satterthwaite t critical value.
  - With fewer than 3 seeds per system, the conservative interval is used.
  - New `paired_seeds=`.
- **Small or unbalanced groups:** CR2 standard errors (identical to CR1 for equal group sizes) and t(G_eff - 1).
- **Input checks:**
  - Runs must cover every judged query (`missing='zero'` / `--allow-missing` to override).
  - Errors on NaN/inf scores, on fewer than 2 groups and on 2-D groups.
  - Group labels: numbers compare as numbers.
  - Duplicate documents in a run are counted once.
  - CLI errors are messages, not tracebacks.
- **Warnings:**
  - groups that share relevant documents (query variants);
  - scores that do not cluster within groups (possibly misaligned);
  - a seed that disagrees with the others query by query (possibly misordered).
- **Detectable gap** is described as a property of the pair, not the test set.
- **`plan()`:**
  - uses the seed-free test SE from a multi-seed pilot;
  - accepts unequal seed SDs;
  - warns that single-run pilots are pessimistic;
  - its "more items" estimate accounts for seeds.
- **Formats:** trec_eval conventions by default (ties by doc id descending, linear nDCG gain); BEIR 3-column qrels
  and MS MARCO runs; `#` comments.
- **`consistency` (experimental):** expected worst and best of k random wordings, so it is comparable across items
  and benchmarks; `higher_is_better`.
- **New:** `ranks_from_similarity`, `python -m retriewell`, `--exit-code`, `--sesoi`, `--paired-seeds`; run names
  default to file names.
- **Removed from the public API:** `FLOORS`, `SEED_SD`, `bootstrap_se`. `retriewell floors` prints them as
  illustrative only.
- **Packaging:** MIT licence; the sdist includes the test data; single-sourced version.

## 0.1.0

First local version.
