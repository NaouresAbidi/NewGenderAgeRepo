# src/data/make_dataset.py

import os
import pandas as pd

from src.config import PROJECT_ROOT
from src.data.dataset_utkface import load_full_dataset, train_test_split_utkface


def main(test_size: float = 0.3, random_state: int = 42) -> None:
    """
    Charge l'ensemble du dataset UTKFace, effectue un split train/test,
    filtre les chemins d'images invalides et enregistre les fichiers
    dans data/processed/train.csv et test.csv.
    """
    processed_dir = os.path.join(PROJECT_ROOT, "data", "processed")
    os.makedirs(processed_dir, exist_ok=True)

    print("[make_dataset] Loading full UTKFace dataset...")
    df = load_full_dataset()
    print(f"[make_dataset] Full dataset shape (raw): {df.shape}")

    # 1. Vérifier que tous les chemins d’images existent
    print("[make_dataset] Checking that all image paths exist on disk...")
    df["file_exists"] = df["image_path"].apply(os.path.exists)
    missing_df = df[~df["file_exists"]]

    print(f"[make_dataset] Missing files count: {len(missing_df)}")
    if len(missing_df) > 0:
        # Afficher quelques exemples pour debug
        print("[make_dataset] Example missing paths:")
        print(missing_df["image_path"].head(5).to_string(index=False))

        # 2. On garde seulement les lignes dont le fichier existe vraiment
        df = df[df["file_exists"]].drop(columns=["file_exists"]).reset_index(drop=True)
        print(f"[make_dataset] After dropping missing files, shape: {df.shape}")
    else:
        df = df.drop(columns=["file_exists"])
        print("[make_dataset] No missing files detected, all good ✅")

    # 3. Split train / test après nettoyage
    train_df, test_df = train_test_split_utkface(df, test_size=test_size, seed=random_state)

    train_path = os.path.join(processed_dir, "train.csv")
    test_path = os.path.join(processed_dir, "test.csv")

    train_df.to_csv(train_path, index=False)
    test_df.to_csv(test_path, index=False)

    print(f"[make_dataset] Saved train split to: {train_path} (shape={train_df.shape})")
    print(f"[make_dataset] Saved test split to:  {test_path} (shape={test_df.shape})")


if __name__ == "__main__":
    main()
