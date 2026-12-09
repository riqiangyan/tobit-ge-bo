"""Benchmark runner and evaluation metrics."""

from .metrics import compute_campaign_metrics, compute_surrogate_metrics, mean_pairwise_hamming
from .runner import MethodSpec, run_single_campaign

__all__ = [
    "MethodSpec",
    "run_single_campaign",
    "compute_campaign_metrics",
    "compute_surrogate_metrics",
    "mean_pairwise_hamming",
]
