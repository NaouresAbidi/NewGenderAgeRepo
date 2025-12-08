# Age & Gender Detection – Deep Learning + MLOps

## Environment

- Python: **3.11.0**
- TensorFlow: **2.12.0**
- Keras: **2.12.0**
- OS: Windows 10/11

To recreate this environment:

```bash
python3.11 -m pip install -r requirements.txt


Ce projet implémente un pipeline complet pour prédire **l’âge** et le **genre** à partir d’images de visages (dataset UTKFace), avec une approche orientée **MLOps** :

- Préparation et versionning des données
- Entraînement d’un modèle CNN (TensorFlow/Keras)
- Fine-tuning spécifique sur les enfants (0–17 ans)
- Pipeline reproductible (DVC, scripts Python)
- API d’inférence (FastAPI) – à venir
- CI/CD et monitoring – à venir

---

## 1. Structure du projet

```bash
.
├── data/
│   ├── raw/          # données brutes (UTKFace, crop_part1) – non versionnées dans Git
│   └── processed/    # splits train/test
├── notebooks/
│   └── age-gender-detection-deepl-tuned-on-children.ipynb
├── src/
│   ├── config.py
│   ├── data/
│   │   ├── dataset_utkface.py
│   │   └── make_dataset.py
│   ├── features/
│   │   └── build_features.py
│   ├── training/
│   │   ├── train_base.py
│   │   └── fine_tune_children.py
│   └── inference/
│       └── predict.py
├── docs/
│   └── problem_definition.md
├── requirements.txt
└── README.md
