"""Core emotion detection logic: find faces, straighten them, classify the expression."""

import cv2
import numpy as np

from model_files import get_model

# Hide harmless OpenCV start-up warnings.
cv2.utils.logging.setLogLevel(cv2.utils.logging.LOG_LEVEL_ERROR)

# The order matters: it is the order of the model's 7 outputs.
EMOTIONS = ["angry", "disgust", "fearful", "happy", "neutral", "sad", "surprised"]
MAX_SIDE = 1280

# Where the eyes, nose and mouth corners should sit in a 112x112 face picture.
# The model was trained on faces lined up this way.
TEMPLATE = np.array([
    [38.2946, 51.6963], [73.5318, 51.5014], [56.0252, 71.7366],
    [41.5493, 92.3655], [70.7299, 92.2041],
])


def load_image(path):
    image = cv2.imread(str(path))
    if image is None:
        raise ValueError(f"Could not open image: {path}")
    scale = MAX_SIDE / max(image.shape[:2])
    if scale < 1:
        image = cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    return image


def softmax(scores):
    """Turn raw scores into probabilities that add up to 1."""
    exp = np.exp(scores - np.max(scores))
    return exp / exp.sum()


def alignment_matrix(landmarks):
    """Find the rotate + scale + move that best places 5 landmarks on TEMPLATE.

    Every point must satisfy:  X = a*x - b*y + tx   and   Y = b*x + a*y + ty
    5 points give 10 equations for 4 unknowns, so we use least squares.
    """
    x, y = landmarks[:, 0], landmarks[:, 1]
    zeros, ones = np.zeros(5), np.ones(5)
    equations = np.vstack([
        np.column_stack([x, -y, ones, zeros]),
        np.column_stack([y, x, zeros, ones]),
    ])
    targets = np.concatenate([TEMPLATE[:, 0], TEMPLATE[:, 1]])
    a, b, tx, ty = np.linalg.lstsq(equations, targets, rcond=None)[0]
    return np.array([[a, -b, tx], [b, a, ty]])


class EmotionEngine:
    """Wraps the pretrained face detector and the pretrained emotion classifier."""

    def __init__(self, min_confidence=0.8):
        self.detector = cv2.FaceDetectorYN.create(
            get_model("detector"), "", (320, 320), min_confidence
        )
        self.classifier = cv2.dnn.readNet(get_model("emotion"))

    def find_faces(self, image):
        height, width = image.shape[:2]
        self.detector.setInputSize((width, height))
        _, faces = self.detector.detect(image)
        return [] if faces is None else list(faces)

    def classify(self, image, face):
        """Return {emotion: probability} for one detected face."""
        landmarks = face[4:14].reshape(5, 2).astype(np.float64)
        crop = cv2.warpAffine(image, alignment_matrix(landmarks), (112, 112))
        rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB).astype(np.float32)
        normalised = (rgb / 255.0 - 0.5) / 0.5  # pixels now go from -1 to 1
        self.classifier.setInput(cv2.dnn.blobFromImage(normalised))
        scores = self.classifier.forward().flatten()
        return dict(zip(EMOTIONS, softmax(scores).tolist()))

    def analyse(self, image):
        """Classify every face in the image."""
        results = []
        for face in self.find_faces(image):
            probabilities = self.classify(image, face)
            emotion = max(probabilities, key=probabilities.get)
            results.append({
                "box": [int(v) for v in face[:4]],
                "emotion": emotion,
                "confidence": probabilities[emotion],
                "all": probabilities,
            })
        return results


def draw(image, results):
    """Return a copy of the image with labelled boxes."""
    output = image.copy()
    for result in results:
        x, y, w, h = result["box"]
        cv2.rectangle(output, (x, y), (x + w, y + h), (60, 180, 60), 2)
        label = f"{result['emotion']} {result['confidence']:.0%}"
        cv2.putText(output, label, (max(x, 0), max(y - 8, 16)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (60, 180, 60), 2)
    return output
