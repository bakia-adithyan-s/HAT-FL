"""Verify HAT-FL runtime environment, packages, paths, and YAML configurations."""

from __future__ import annotations

import importlib
import platform
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from hatfl.utils import get_logger, get_paths, load_all_configs  # noqa: E402

REQUIRED_IMPORTS: tuple[tuple[str, str], ...] = (
    ("torch", "PyTorch"),
    ("torchvision", "TorchVision"),
    ("flwr", "Flower"),
    ("ray", "Ray"),
    ("numpy", "NumPy"),
    ("pandas", "pandas"),
    ("PIL", "Pillow"),
    ("sklearn", "scikit-learn"),
    ("scipy", "SciPy"),
    ("pywt", "PyWavelets"),
    ("cv2", "OpenCV"),
    ("yaml", "PyYAML"),
    ("dotenv", "python-dotenv"),
    ("pydantic", "Pydantic"),
    ("cryptography", "cryptography"),
    ("Crypto", "pycryptodome"),
    ("matplotlib", "matplotlib"),
    ("seaborn", "seaborn"),
    ("tqdm", "tqdm"),
    ("rich", "rich"),
    ("tensorboard", "tensorboard"),
)

HATFL_MODULES: tuple[str, ...] = (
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
)


def main() -> int:
    logger = get_logger("hatfl.verify_env")
    has_failure = False

    # 1. Required dependencies
    logger.info("[1/5] Checking required dependencies...")
    logger.info(
        "OS: %s (%s) | Python: %s",
        platform.system(),
        platform.release(),
        platform.python_version(),
    )
    if sys.version_info[:2] != (3, 11):
        logger.warning("Expected Python 3.11.x; running %s", platform.python_version())

    for import_name, display_name in REQUIRED_IMPORTS:
        try:
            mod = importlib.import_module(import_name)
            version = getattr(mod, "__version__", "installed")
            logger.info("  [PASS] %s (%s): %s", display_name, import_name, version)
        except Exception as exc:  # pragma: no cover - defensive runtime check
            logger.error("  [FAIL] %s (%s): %s", display_name, import_name, exc)
            has_failure = True

    # 2. Optional CUDA availability
    logger.info("[2/5] Checking optional CUDA availability...")
    try:
        import torch

        cuda_available = torch.cuda.is_available()
        if cuda_available:
            logger.info(
                "  [INFO] CUDA available: True (device: %s)",
                torch.cuda.get_device_name(0),
            )
        else:
            logger.info("  [INFO] CUDA available: False (CPU fallback active)")
    except Exception as exc:  # pragma: no cover
        logger.warning("  [WARN] Could not query CUDA status: %s", exc)

    # 3. Project package imports
    logger.info("[3/5] Checking HAT-FL package imports...")
    for module_name in HATFL_MODULES:
        try:
            importlib.import_module(module_name)
            logger.info("  [PASS] Imported %s", module_name)
        except Exception as exc:
            logger.error("  [FAIL] Failed importing %s: %s", module_name, exc)
            has_failure = True

    # 4. External path availability (read-only; never creates or modifies external storage)
    logger.info("[4/5] Checking centralized paths & external path availability...")
    paths = get_paths()
    logger.info("  Project root: %s (exists=%s)", paths.project_root, paths.project_root.is_dir())
    outside_flags = paths.is_external_outside_repo()
    for label, root_path in (
        ("data_root", paths.data_root),
        ("mnist_root", paths.mnist_root),
        ("experiment_root", paths.experiment_root),
        ("checkpoint_root", paths.checkpoint_root),
    ):
        exists = root_path.exists()
        is_outside = outside_flags[label]
        status = "PASS" if (exists and is_outside) else ("WARN" if is_outside else "FAIL")
        logger.info(
            "  [%s] %s: %s (exists=%s, outside_repo=%s)",
            status,
            label,
            root_path,
            exists,
            is_outside,
        )
        if not is_outside:
            has_failure = True

    # 5. YAML configuration loading
    logger.info("[5/5] Checking YAML configuration loading...")
    try:
        configs = load_all_configs(paths=paths)
        logger.info("  [PASS] Loaded %d YAML configs: %s", len(configs), ", ".join(sorted(configs)))
    except Exception as exc:
        logger.error("  [FAIL] Failed loading YAML configs: %s", exc)
        has_failure = True

    if has_failure:
        logger.error("Environment and foundation verification FAILED.")
        return 1

    logger.info("Environment and foundation verification PASSED.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
