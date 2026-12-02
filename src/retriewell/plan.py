"""Plan an experiment before running it: can this test set detect the gap you care about, and how many seeds?"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
import math

from .stats import power_multiplier

POWER80 = power_multiplier(float('inf'))   # z(0.975) + z(0.80) = 2.8016; planning uses the large-sample value


def _clean(x):
    if isinstance(x, float) and not math.isfinite(x):
        return None
    if isinstance(x, (list, tuple)):
        return [_clean(v) for v in x]
    if isinstance(x, dict):
        return {k: _clean(v) for k, v in x.items()}
    return x


@dataclass
class Plan:
    target: float
    se_test: float
    seed_sd: tuple[float, float]
    mde_by_seeds: dict[int, float]
    seeds_needed: int | None
    test_size_factor: float | None
    message: str
    notes: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return _clean(asdict(self))

    def __str__(self) -> str:
        sd = (f'{self.seed_sd[0]:.3g}' if self.seed_sd[0] == self.seed_sd[1]
              else f'{self.seed_sd[0]:.3g} and {self.seed_sd[1]:.3g}')
        rows = [f'target gap {self.target:g}; test-set SE {self.se_test:.3g}; seed SD {sd}',
                '  seeds per system -> smallest gap detected 80% of the time']
        rows += [f'  {n:>3} -> {m:.3g}' for n, m in self.mde_by_seeds.items()]
        return '\n'.join(rows + [f'  {self.message}'] + [f'  note: {x}' for x in self.notes])


def _seed_var(seed_sd, n):
    sa, sb = seed_sd
    return (sa ** 2 + sb ** 2) / n


def mde(se_test: float, seed_sd: float | tuple[float, float] = 0.0, n_seeds: int = 1) -> float:
    """Smallest gap detected with 80% power at the 5% level, for n_seeds runs of each of two systems.

    se_test is the test-set SE of the gap WITHOUT seed noise; seed_sd is the SD of a system's mean score across
    seeds (one value for both systems, or a pair).
    """
    if n_seeds < 1:
        raise ValueError('n_seeds must be at least 1')
    sd = (seed_sd, seed_sd) if isinstance(seed_sd, (int, float)) else tuple(seed_sd)
    return POWER80 * math.sqrt(se_test ** 2 + _seed_var(sd, n_seeds))


def se_from_design(n_groups: int, per_group: float, sd: float, icc: float) -> float:
    """Test-set SE of a mean per-query difference from the design: sd / sqrt(n) * sqrt(1 + (m - 1) icc)."""
    return sd / math.sqrt(n_groups * per_group) * math.sqrt(1 + (per_group - 1) * icc)


def plan(target: float, *, se_test: float | None = None, comparison=None, n_groups: int | None = None,
         per_group: float | None = None, sd: float | None = None, icc: float | None = None,
         seed_sd: float | tuple[float, float] | None = None, max_seeds: int = 20) -> Plan:
    """How many seeds per system are needed to detect ``target``, and whether the test set is big enough at all.

    Give the test-set noise ONE of three ways:
      se_test                       a test-set SE of the gap you already have, without seed noise,
      comparison                    a pilot :func:`compare` result. With 3+ seeds per system its seed-free test SE
                                    and measured seed SDs are used. A single-run pilot overstates the test-set
                                    floor (its SE also contains query-level seed noise).
      n_groups, per_group, sd, icc  the design: sd is the per-query SD of the score difference, icc its
                                    within-group correlation.
    The SE depends on how often the two systems disagree, so plan with a pilot pair as similar as possible to the
    comparison you intend to make (an ablation of one model, not two unrelated models).
    seed_sd: SD of a system's mean score across training seeds, in the same units as the scores (one value or a pair).
    """
    if not (isinstance(target, (int, float)) and math.isfinite(target) and target > 0):
        raise ValueError('target must be a positive number')
    if max_seeds < 1:
        raise ValueError('max_seeds must be at least 1')
    if se_test is not None and comparison is not None:
        raise ValueError('give se_test or comparison, not both')
    notes = []
    if comparison is not None:
        if comparison.se_test_only is not None:
            se_test = comparison.se_test_only
        else:
            se_test = comparison.se_test
            notes.append('The pilot could not separate seed noise from test-set noise (fewer than 3 seeds per system, '
                         'or an unstable estimate), so its test-set SE also contains query-level seed noise and this '
                         'floor is too pessimistic. A pilot with 3+ seeds per system plans better.')
        means = max(abs(comparison.mean_a), abs(comparison.mean_b))
        if means <= 1 and target >= 1:
            raise ValueError(f'target {target:g} looks like points, but the pilot scores are on a 0-1 scale (means '
                             f'{comparison.mean_a:.3g} and {comparison.mean_b:.3g}). Pass scale=100 to compare() or '
                             'give the target as a fraction.')
        if means > 1 and target < 0.05:
            notes.append(f'target {target:g} is tiny next to pilot scores around {means:.3g}: check the units.')
        if seed_sd is None:
            measured = [s for s in comparison.seed_sd if s is not None]
            if measured:
                seed_sd = math.sqrt(sum(s * s for s in measured) / len(measured))
    if se_test is None:
        if None in (n_groups, per_group, sd, icc):
            raise ValueError('give se_test, a comparison, or all of n_groups, per_group, sd and icc')
        if not (n_groups >= 1 and per_group >= 1 and sd >= 0 and 0 <= icc < 1):
            raise ValueError('need n_groups >= 1, per_group >= 1, sd >= 0 and 0 <= icc < 1')
        se_test = se_from_design(n_groups, per_group, sd, icc)
    if not (math.isfinite(se_test) and se_test >= 0):
        raise ValueError('se_test must be a non-negative number')
    if seed_sd is None:
        seed_sd = 0.0
        notes.append('No seed SD given: assuming fixed models (no training-seed noise).')
    sds = (float(seed_sd), float(seed_sd)) if isinstance(seed_sd, (int, float)) else tuple(map(float, seed_sd))
    if len(sds) != 2 or not all(math.isfinite(x) and x >= 0 for x in sds):
        raise ValueError('seed_sd must be one non-negative number or a pair')
    counts = sorted({1, 2, 3, 5, 10, max_seeds}) if any(sds) else [1]     # without seed noise, seeds don't matter
    table = {n: mde(se_test, sds, n) for n in counts if n <= max_seeds}
    seeds = next((n for n in range(1, max_seeds + 1) if mde(se_test, sds, n) <= target), None)
    factor = None
    if seeds is not None:
        msg = (f'Detectable with {seeds} seed(s) per system.' if any(sds) else
               'Detectable: this test set resolves the target gap.')
    else:
        room = (target / POWER80) ** 2 - _seed_var(sds, max_seeds)
        if room > 0:
            factor = se_test ** 2 / room
            msg = (f'Not detectable with up to {max_seeds} seeds: the test set is the bottleneck. With {max_seeds} '
                   f'seeds you would need about {factor:.1f}x as many independent items (images, videos, scenarios '
                   'or topics). More queries per item help only while queries of one item often disagree (low ICC).')
        else:
            msg = f'Not detectable: seed noise alone exceeds the target even with {max_seeds} seeds per system.'
    return Plan(target=target, se_test=se_test, seed_sd=sds, mde_by_seeds=table, seeds_needed=seeds,
                test_size_factor=factor, message=msg, notes=notes)
