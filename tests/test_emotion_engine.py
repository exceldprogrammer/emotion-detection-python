import numpy as np
import pytest

from emotion_engine import TEMPLATE, alignment_matrix, draw, load_image, softmax


def apply(matrix, points):
    return points @ matrix[:, :2].T + matrix[:, 2]


def test_softmax_adds_up_to_one_and_keeps_the_order():
    result = softmax(np.array([1.0, 3.0, 2.0]))
    assert result.sum() == pytest.approx(1.0)
    assert result.argmax() == 1


def test_softmax_survives_huge_scores():
    assert np.isfinite(softmax(np.array([1000.0, 999.0]))).all()


def test_face_already_in_position_is_not_moved():
    assert np.allclose(alignment_matrix(TEMPLATE), [[1, 0, 0], [0, 1, 0]], atol=1e-6)


def test_tilted_scaled_moved_face_is_straightened():
    angle = np.radians(25)
    rotation = np.array([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]])
    tilted = (TEMPLATE @ rotation.T) * 3 + [200, 90]
    assert np.allclose(apply(alignment_matrix(tilted), tilted), TEMPLATE, atol=1e-6)


def test_missing_image_gives_clear_error():
    with pytest.raises(ValueError, match="Could not open"):
        load_image("does-not-exist.jpg")


def test_draw_does_not_change_the_original():
    image = np.zeros((200, 200, 3), np.uint8)
    output = draw(image, [{"box": [50, 50, 80, 80], "emotion": "happy", "confidence": 0.9}])
    assert image.sum() == 0 and output.sum() > 0
