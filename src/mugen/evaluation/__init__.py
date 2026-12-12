"""Keep the paired score analysis usable with NumPy alone."""

from importlib import import_module

from .statistics import compare_full_to_best_baselines, paired_bootstrap_delta

_LAZY_EXPORTS = {
    "EvaluationRunner": "runner",
    "VBenchAdapter": "vbench_adapter",
    "CustomMetrics": "custom_metrics",
    "ReportGenerator": "report_generator",
    "imagebind_audio_video_alignment": "audio_control",
    "onset_flow_correlation": "audio_control",
}

__all__ = [*_LAZY_EXPORTS, "compare_full_to_best_baselines", "paired_bootstrap_delta"]


def __getattr__(name):
    if name not in _LAZY_EXPORTS:
        raise AttributeError(name)
    module = import_module(f".{_LAZY_EXPORTS[name]}", __name__)
    return getattr(module, name)
