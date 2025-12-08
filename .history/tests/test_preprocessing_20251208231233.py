import os
import tensorflow as tf

from src.config import IMAGE_SIZE, NUM_CHANNELS
from src.features.preprocessing import preprocess_facial_image

def test_preprocess_facial_image_shape(tmp_path):
    # create a dummy gray image on disk
    h, w = 200, 200
    img = tf.random.uniform((h, w, 1), 0, 255, dtype=tf.float32)
    img_uint8 = tf.cast(img, tf.uint8).numpy()

    from PIL import Image
    img_path = tmp_path / "dummy.jpg"
    Image.fromarray(img_uint8.squeeze(), mode="L").save(str(img_path))

    tensor = preprocess_facial_image(
        tf.constant(str(img_path), dtype=tf.string),
        apply_equalization=False,
        final_normalization="[-1, 1]"
    )
    assert tensor.shape == (IMAGE_SIZE[0], IMAGE_SIZE[1], NUM_CHANNELS)
    assert tf.reduce_max(tensor) <= 1.0
    assert tf.reduce_min(tensor) >= -1.0
