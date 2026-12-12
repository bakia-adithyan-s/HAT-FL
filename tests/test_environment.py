"""Foundation environment, dependency, and package import tests."""

from __future__ import annotations

import importlib
import sys

import flwr
import ray
import torch


def test_python_and_core_frameworks() -> None:
    assert sys.version_info[:2] == (3, 11)
    assert torch.__version__.startswith("2.11.")
    assert flwr.__version__ == "1.46.0"
    assert ray.__version__ == "2.56.0"


def test_required_runtime_dependencies_importable() -> None:
    required_modules = (
        "torchvision",
        "numpy",
        "pandas",
        "PIL",
        "sklearn",
        "scipy",
        "pywt",
        "cv2",
        "yaml",
        "dotenv",
        "pydantic",
        "cryptography",
        "Crypto",
    )
    for mod_name in required_modules:
        module = importlib.import_module(mod_name)
        assert module is not None


def test_optional_cuda_query_is_safe() -> None:
    # CUDA is optional on generic machines; querying availability must return a bool cleanly.
    assert isinstance(torch.cuda.is_available(), bool)


def test_hatfl_package_imports() -> None:
    modules = [
        "hatfl",
        "hatfl.data",
        "hatfl.models",
        "hatfl.federated",
        "hatfl.attacks",
        "hatfl.defenses",
        "hatfl.defenses.data",
        "hatfl.defenses.model",
        "hatfl.security",
        "hatfl.evaluation",
        "hatfl.utils",
        "hatfl.utils.paths",
        "hatfl.utils.config",
        "hatfl.utils.logging",
        "hatfl.utils.reproducibility",
    ]
    for mod_name in modules:
        module = importlib.import_module(mod_name)
        assert module is not None
