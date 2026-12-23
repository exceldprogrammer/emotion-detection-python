"""Downloads the pretrained models the first time they are needed."""

import hashlib
import urllib.request
from pathlib import Path

MODELS_DIR = Path(__file__).parent / "models"
BASE_URL = "https://media.githubusercontent.com/media/opencv/opencv_zoo/main/models/"

# name -> (path inside OpenCV Zoo, SHA-256 fingerprint of the correct file)
MODELS = {
    "detector": (
        "face_detection_yunet/face_detection_yunet_2023mar.onnx",
        "8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4",
    ),
    "emotion": (
        "facial_expression_recognition/facial_expression_recognition_mobilefacenet_2022july.onnx",
        "4f61307602fc089ce20488a31d4e4614e3c9753a7d6c41578c854858b183e1a9",
    ),
}


def fingerprint(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def get_model(name):
    """Return the path of a model file, downloading it if we don't have it yet."""
    remote_path, expected = MODELS[name]
    target = MODELS_DIR / Path(remote_path).name

    if target.exists() and fingerprint(target) == expected:
        return str(target)

    MODELS_DIR.mkdir(exist_ok=True)
    print(f"Downloading {target.name} (first run only)...")
    partial = target.with_suffix(".part")
    urllib.request.urlretrieve(BASE_URL + remote_path, partial)

    # A wrong fingerprint means the download was cut off or the file was changed.
    if fingerprint(partial) != expected:
        partial.unlink()
        raise RuntimeError(f"{target.name} did not download correctly. Please try again.")

    partial.replace(target)
    return str(target)
