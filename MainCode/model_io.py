"""Save and load everything needed to predict without retraining."""

import json
import logging
import os
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from importlib import metadata
from pathlib import Path

import joblib

from scalers import ColumnGroups

# Must be set before TensorFlow is imported to silence its start-up logs.
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
os.environ.setdefault("TF_ENABLE_ONEDNN_OPTS", "0")

from tensorflow.keras.models import load_model  # noqa: E402

logger = logging.getLogger(__name__)

ARTIFACTS_DIR = Path(__file__).with_name("artifacts")
MODEL_FILE = "model.keras"
SCALERS_FILE = "scalers.joblib"
METADATA_FILE = "metadata.json"
TRACKED_LIBRARIES = ("tensorflow", "scikit-learn", "numpy", "pandas")


@dataclass
class ModelBundle:
    """Everything required to run a trained model on new data."""

    model: object
    scalers: dict
    columns: list
    groups: ColumnGroups
    look_back: int


def _library_versions():
    """Return the installed versions of the libraries that matter."""
    versions = {}
    for name in TRACKED_LIBRARIES:
        try:
            versions[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            versions[name] = None
    return versions


def save_artifacts(directory, model, scalers, columns, groups, look_back):
    """Write the model, fitted scalers and metadata into ``directory``."""
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)

    model.save(str(directory / MODEL_FILE))
    joblib.dump(scalers, directory / SCALERS_FILE)

    info = {
        "columns": list(columns),
        "look_back": int(look_back),
        "groups": asdict(groups),
        "trained_at": datetime.now(timezone.utc).isoformat(),
        "library_versions": _library_versions(),
    }
    (directory / METADATA_FILE).write_text(
        json.dumps(info, indent=2), encoding="utf-8"
    )
    logger.info("Model artifacts saved to %s", directory)
    return directory


def load_artifacts(directory=ARTIFACTS_DIR):
    """Load a :class:`ModelBundle` saved by :func:`save_artifacts`.

    Raises:
        FileNotFoundError: if the model has not been trained and saved yet.
    """
    directory = Path(directory)
    required = (MODEL_FILE, SCALERS_FILE, METADATA_FILE)
    missing = [name for name in required if not (directory / name).exists()]
    if missing:
        raise FileNotFoundError(
            f"Missing {missing} in {directory}. "
            "Run main.py first to train and save the model."
        )

    info = json.loads((directory / METADATA_FILE).read_text(encoding="utf-8"))
    current = _library_versions()
    for name, saved in info.get("library_versions", {}).items():
        if saved != current.get(name):
            logger.warning(
                "%s version differs from training (%s -> %s); loading may "
                "fail or give different results.",
                name,
                saved,
                current.get(name),
            )

    return ModelBundle(
        model=load_model(str(directory / MODEL_FILE), compile=False),
        scalers=joblib.load(directory / SCALERS_FILE),
        columns=info["columns"],
        groups=ColumnGroups(**info["groups"]),
        look_back=info["look_back"],
    )
