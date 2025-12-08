# src/inference/predict.py
import os
import numpy as np
import tensorflow as tf

from src.config import gender_mapping, CHILD_TUNED_MODEL_PATH, IMAGE_SIZE, NUM_CHANNELS
from src.features.preprocessing import preprocess_facial_image
from src.models.age_gender_model import build_classification_model


def load_final_model():
    """
    Rebuilds the CNN architecture in code and loads the tuned weights
    from best_age_gender_model_children_tuned.h5.

    This avoids all tf/keras deserialization issues with load_model().
    """
    # build the architecture exactly like training
    model = build_classification_model(
        input_shape=(IMAGE_SIZE[0], IMAGE_SIZE[1], NUM_CHANNELS)
    )

    # load weights from your existing .h5 (works even if it was saved as a full model)
    model.load_weights(CHILD_TUNED_MODEL_PATH)

    print(f"Loaded weights from {CHILD_TUNED_MODEL_PATH}")
    return model


def predict_single_image(image_path, model):
    preprocessed_tensor = preprocess_facial_image(
        tf.constant(image_path, dtype=tf.string),
        apply_equalization=False,
        final_normalization="[-1, 1]",
    )
    image_for_prediction = tf.expand_dims(preprocessed_tensor, axis=0)
    age_pred, gender_pred = model.predict(image_for_prediction, verbose=0)

    pred_age = age_pred[0][0]
    pred_gender_prob = gender_pred[0][0]
    pred_gender_idx = 1 if pred_gender_prob > 0.5 else 0

    return {
        "age": int(np.round(pred_age)),
        "gender": gender_mapping[pred_gender_idx],
        "gender_probability": float(pred_gender_prob),
    }


def predict_child_tta(image_path, model, n=6):
    img = preprocess_facial_image(tf.constant(image_path), False, "[-1, 1]")
    imgs = [img]
    imgs.append(tf.image.flip_left_right(img))
    for _ in range(n - 2):
        x = tf.image.random_brightness(img, 0.05)
        x = tf.image.random_contrast(x, 0.95, 1.05)
        imgs.append(x)
    batch = tf.stack(imgs, axis=0)
    age_pred, gender_pred = model.predict(batch, verbose=0)
    return np.round(np.mean(age_pred)).item(), float(np.mean(gender_pred))
