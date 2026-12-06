"""retriewell: hygiene checks for retrieval evaluation.

Benchmarks give each item several queries (five captions per image, many paraphrases per scenario) and are scored as
if every query were independent. retriewell groups queries by item, folds in training-seed noise, and reports an
honest interval, the gap this comparison could reliably detect, and how many seeds an experiment needs.
"""
__version__ = '0.5.1'

from .compare import A_BETTER, B_BETTER, EQUIVALENT, INCONCLUSIVE, NOT_ESTABLISHED, VERDICTS, Comparison, compare
from .consistency import Consistency, consistency
from .data import (groups_from_qrels, hits_from_ranks, judged_queries, per_query, ranks_from_similarity, read_qrels,
                   read_run)
from .example import example_data
from .gallery import GalleryBootstrap, gallery_bootstrap
from .plan import Plan, mde, plan
from .table import Table, compare_crossmodal, compare_many, crossmodal_scores, holm

__all__ = ['compare', 'Comparison', 'VERDICTS', 'A_BETTER', 'B_BETTER', 'EQUIVALENT', 'NOT_ESTABLISHED',
           'INCONCLUSIVE', 'plan', 'Plan', 'mde', 'consistency', 'Consistency', 'read_run', 'read_qrels',
           'per_query', 'groups_from_qrels', 'hits_from_ranks', 'ranks_from_similarity', 'judged_queries', 'compare_many',
           'compare_crossmodal', 'crossmodal_scores', 'holm', 'Table', 'gallery_bootstrap', 'GalleryBootstrap', 'example_data',
           '__version__']
