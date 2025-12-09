# test predict_single_image without really loading the heavy CNN,
#by injecting a fake model:
import numpy as np
import tensorflow as tf
import cv2

from src.inference.predict import predict_single_image
from src.config import gender_mapping, IMAGE_SIZE, NUM_CHANNELS
from src.features.preprocessing import preprocess_facial_image


class DummyModel:
    def predict(self, batch, verbose=0):
        # batch shape: (1, H, W, C)
        # age_output: constant 10
        # gender_output: constant 0.8
        age = np.array([[[10.0]]], dtype=np.float32)
        gender = np.array([[[0.8]]], dtype=np.float32)
        return [age, gender]


def test_predict_single_image(tmp_path):
    # Create a random test image
    img = np.random.randint(0, 255, (300, 300), dtype=np.uint8)
    img_path = tmp_path / "test_face.jpg"
    cv2.imwrite(str(img_path), img)

    dummy_model = DummyModel()
    result = predict_single_image(str(img_path), dummy_model)

    assert "age" in result
    assert "gender" in result
    assert "gender_probability" in result

    assert isinstance(result["age"], int)
    assert result["gender"] in gender_mapping.values()
    assert 0.0 <= result["gender_probability"] <= 1.0
