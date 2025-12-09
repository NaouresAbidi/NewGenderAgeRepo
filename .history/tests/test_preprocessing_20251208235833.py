# checks that preprocessing returns the right shape / dtype and normalization
import os
import tensorflow as tf
import numpy as np

from src.features.preprocessing import preprocess_facial_image
from src.config import IMAGE_SIZE, NUM_CHANNELS


def test_preprocess_facial_image_tmpfile(tmp_path):
    # Create a fake grayscale image 200x200
    import cv2

    img = np.random.randint(0, 255, (200, 200), dtype=np.uint8)
    img_path = tmp_path / "fake_face.jpg"
    cv2.imwrite(str(img_path), img)

    tensor = preprocess_facial_image(
        tf.constant(str(img_path), dtype=tf.string),
        apply_equalization=False,
        final_normalization="[-1, 1]",
    )

    assert isinstance(tensor, tf.Tensor)
    assert tensor.shape == (IMAGE_SIZE[0], IMAGE_SIZE[1], NUM_CHANNELS)
    assert tensor.dtype == tf.float32

    arr = tensor.numpy()
    assert arr.min() >= -1.01
    assert arr.max() <= 1.01
