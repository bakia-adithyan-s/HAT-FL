"""Verify HAT-FL runtime environment, centralized paths, and YAML configurations."""

from __future__ import annotations

import platform
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

import flwr  # noqa: E402
import ray  # noqa: E402
import torch  # noqa: E402

from hatfl.utils import get_logger, get_paths, load_all_configs  # noqa: E402


def main() -> int:
    logger = get_logger("hatfl.verify_env")
    paths = get_paths()
    configs = load_all_configs(paths=paths)

    logger.info("OS: %s (%s)", platform.system(), platform.release())
    logger.info("Python: %s", platform.python_version())
    logger.info("PyTorch: %s | CUDA available: %s", torch.__version__, torch.cuda.is_available())
    if torch.cuda.is_available():
        logger.info("CUDA device: %s", torch.cuda.get_device_name(0))
    logger.info("Flower (flwr): %s", flwr.__version__)
    logger.info("Ray: %s", ray.__version__)

    logger.info("Project root: %s", paths.project_root)
    logger.info("Data root: %s (exists=%s)", paths.data_root, paths.data_root.exists())
    logger.info(
        "Experiment root: %s (exists=%s)",
        paths.experiment_root,
        paths.experiment_root.exists(),
    )
    logger.info(
        "Checkpoint root: %s (exists=%s)",
        paths.checkpoint_root,
        paths.checkpoint_root.exists(),
    )

    outside_flags = paths.is_external_outside_repo()
    if not all(outside_flags.values()):
        logger.error("External directories must reside outside the Git repo: %s", outside_flags)
        return 1

    logger.info("Loaded %d YAML configs: %s", len(configs), ", ".join(sorted(configs)))
    logger.info("Environment and foundation verification PASSED.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
