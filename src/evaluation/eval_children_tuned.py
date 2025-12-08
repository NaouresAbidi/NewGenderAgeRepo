import os
import json
import glob

import tensorflow as tf
from sklearn.model_selection import train_test_split
import mlflow
import mlflow.tensorflow

from src.config import (
    CROP_DIR,
    CHILD_TUNED_MODEL_PATH,
    LEARNING_RATE,
)
from src.inference.predict import load_final_model
from src.features.preprocessing import preprocess_facial_image


def make_children_val_dataset(batch_size=32):
    """
    Build a validation dataset of children (0–17) from the cropped UTKFace images.
    """
    crop_files = [p for p in glob.glob(os.path.join(CROP_DIR, "*.jpg*"))]

    c_paths, c_ages, c_genders = [], [], []
    for p in crop_files:
        base = os.path.basename(p).split('.')[0]
        age_str, gender_str = base.split('_')[:2]
        age = int(age_str)
        gender = int(gender_str)
        if 0 <= age <= 17:
            c_paths.append(p)
            c_ages.append(age)
            c_genders.append(gender)

    # train/val split — we only need val here for evaluation
    (
        _paths_tr,
        paths_val,
        _age_tr,
        ages_val,
        _gen_tr,
        gen_val,
    ) = train_test_split(
        c_paths, c_ages, c_genders,
        test_size=0.2,
        random_state=42
    )

    def map_xy(path, age, gender):
        img = preprocess_facial_image(
            path,
            apply_equalization=False,
            final_normalization='[-1, 1]'
        )
        y_age = tf.cast(age, tf.float32)
        y_gender = tf.cast(gender, tf.float32)
        return img, (y_age, y_gender)

    def make_ds(paths, ages, genders, shuffle=False):
        ds = tf.data.Dataset.from_tensor_slices((paths, ages, genders))
        if shuffle:
            ds = ds.shuffle(buffer_size=4096, reshuffle_each_iteration=True)
        ds = ds.map(map_xy, num_parallel_calls=tf.data.AUTOTUNE)
        ds = ds.batch(batch_size).prefetch(tf.data.AUTOTUNE)
        return ds

    val_ds = make_ds(paths_val, ages_val, gen_val, shuffle=False)
    return val_ds


def main():
    # Enable TF autolog (it will log metrics for evaluate)
    mlflow.tensorflow.autolog()

    # Set MLflow experiment
    mlflow.set_experiment("age-gender-utkface")

    # Build validation dataset for children 0–17
    val_ds = make_children_val_dataset()

    # Load your already fine-tuned model (weights from .h5)
    model = load_final_model()

    # 🔹 IMPORTANT: compile model before calling evaluate()
    age_delta = 2.0  # same as you used in fine-tuning
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=LEARNING_RATE),
        loss={
            "age_output": tf.keras.losses.Huber(delta=age_delta),
            "gender_output": "binary_crossentropy",
        },
        metrics={
            "age_output": ["mae"],
            "gender_output": ["accuracy"],
        },
    )

    with mlflow.start_run(run_name="eval_children_tuned_h5"):
        mlflow.log_param("eval_dataset", "children_0_17_crop_part1")
        mlflow.log_param("model_file", CHILD_TUNED_MODEL_PATH)
        mlflow.log_param("source", "pretrained_h5_only_no_retrain")

        # Evaluate model on children validation set
        results = model.evaluate(val_ds, return_dict=True)
        print("Tuned children model evaluation:", results)

        # Save metrics to JSON for DVC
        os.makedirs("metrics", exist_ok=True)
        out_path = os.path.join("metrics", "tuned_children_eval.json")
        with open(out_path, "w") as f:
            json.dump(results, f, indent=2)
        print("Saved tuned children eval metrics to", out_path)

        # Log metrics to MLflow
        for k, v in results.items():
            try:
                mlflow.log_metric(k, float(v))
            except Exception:
                pass

        # Log the tuned .h5 model file as an artifact so you SEE it in MLflow
        if os.path.exists(CHILD_TUNED_MODEL_PATH):
            mlflow.log_artifact(CHILD_TUNED_MODEL_PATH, artifact_path="models")


if __name__ == "__main__":
    main()
