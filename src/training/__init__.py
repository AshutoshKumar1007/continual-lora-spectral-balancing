"""
Continual learning training loop, orthogonal regularization, and spectral callbacks.

Requires torch — imported lazily so analysis-only paths work without GPU deps.
"""


def __getattr__(name):
    if name == "CLTrainer":
        from src.training.trainer import CLTrainer
        return CLTrainer
    if name == "OrthoRegularizer":
        from src.training.orthogonal import OrthoRegularizer
        return OrthoRegularizer
    if name in ("SpectralRegularizer", "SpectralBalanceCallback", "SpectralExtractionCallback"):
        from src.training import spectral_balance
        return getattr(spectral_balance, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    "CLTrainer",
    "OrthoRegularizer",
    "SpectralRegularizer",
    "SpectralBalanceCallback",
    "SpectralExtractionCallback",
]
