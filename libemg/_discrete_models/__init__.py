from libemg._discrete_models.MVLDA import MVLDA

# DTWClassifier needs tslearn, which imports PyTorch whenever it is installed,
# and MyoCrossUserPretrained needs PyTorch itself. Both are loaded on first
# access so that `import libemg` does not import torch (see issue #139).
_LAZY_MODELS = {
    "DTWClassifier": "libemg._discrete_models.DTW",
    "MyoCrossUserPretrained": "libemg._discrete_models.MyoCrossUser",
}

__all__ = ["MVLDA", "DTWClassifier", "MyoCrossUserPretrained"]


def __getattr__(name):
    if name in _LAZY_MODELS:
        import importlib
        return getattr(importlib.import_module(_LAZY_MODELS[name]), name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
