# Définition du problème métier

## 1. Contexte métier

L’objectif de ce projet est de développer un système capable d’estimer l’âge et le genre d’un individu à partir d’une image de visage.  
Ce type de modèle peut être utilisé dans plusieurs contextes applicatifs :

- Personnalisation de contenus ou d’offres (marketing, UX)
- Statistiques anonymisées sur la répartition d’âge/genre
- Pré-tri ou pré-analyse dans des systèmes plus complexes (par exemple, avant un module de reconnaissance d’émotions)

Dans ce projet, le but n’est PAS d’identifier des personnes, mais uniquement de prédire deux informations globales :

- L’âge estimé (en années)
- Le genre (binaire dans le dataset UTKFace : 0 = homme, 1 = femme)

Le projet s’inscrit dans une démarche MLOps :  
on veut non seulement entraîner un modèle performant, mais aussi mettre en place tout le pipeline :

- Préparation & versionning des données
- Entraînement & suivi des expériences (MLflow)
- API d’inférence (FastAPI)
- Tests, CI/CD, monitoring

---

## 2. Variables cibles

Il y a deux cibles :

1. **Âge**  
   - Type : variable numérique continue (entier, 0 à 116 ans dans UTKFace)  
   - Tâche : régression  
   - On prédira un âge réel, puis on arrondira à l’entier le plus proche pour l’interprétation.

2. **Genre**  
   - Type : variable catégorielle binaire  
   - Encodage :  
     - 0 = Male  
     - 1 = Female  
   - Tâche : classification binaire (sortie sigmoïde, puis seuil 0.5).

---

## 3. Features principales

Les features viennent exclusivement de l’image de visage :

- Image en niveaux de gris (1 canal)
- Taille d’entrée normalisée : 360 x 360 x 1
- Pré-traitements appliqués :
  - Redimensionnement
  - Normalisation des pixels dans l’intervalle [-1, 1]
  - (optionnel) Égalisation d’histogramme pour améliorer le contraste

Le modèle est un réseau de neurones convolutionnel (CNN) multi-sorties :

- Un “tronc” convolutif partagé (extraction de features)
- Une tête de régression pour l’âge
- Une tête de classification binaire pour le genre

---

## 4. Métriques de succès

On suit au minimum deux métriques séparées, en plus de la loss globale :

1. **Pour l’âge (régression)**  
   - Métrique principale : MAE (Mean Absolute Error) en années  
   - Interprétation : plus la MAE est basse, meilleures sont les prédictions.  
   - Objectif indicatif : MAE ≤ 7–8 ans sur le groupe enfants/adolescents et sur la population globale.

2. **Pour le genre (classification)**  
   - Métrique principale : Accuracy (taux de bonne classification)  
   - Métriques secondaires (plus tard si besoin) : F1-score, AUC  
   - Objectif indicatif : Accuracy ≥ 90 % sur le set de test global, tout en surveillant les éventuels déséquilibres.

---

## 5. Données

- **Dataset** : UTKFace (https://www.kaggle.com ou sources publiques équivalentes)
- **Format des fichiers** : images nommées `[age]_[gender]_[race]_[date&time].jpg`
- **Exemples** :
  - `25_0_2_20170117174525125.jpg`
  - `4_1_0_20170109150557335.jpg`
- **Variables extraites du nom de fichier** :
  - âge (int)
  - genre (0/1)

Organisation dans le projet :

- `data/raw/UTKFace/` : images brutes
- `data/raw/crop_part1/` : sous-ensemble d’images recadrées (enfants 0–17 ans) pour le fine-tuning
- `data/processed/train.csv` : chemins d’images + labels pour l’entraînement
- `data/processed/test.csv` : chemins d’images + labels pour le test

Les données **ne sont pas versionnées dans Git**, mais seront gérées via DVC (à partir d’une étape ultérieure).

---

## 6. Résumé

- **Type de problème** : multi-sorties  
  - Régression (âge) + classification binaire (genre)
- **Entrées** : images de visages (360×360×1, normalisées)
- **Cibles** :  
  - âge (entier en années)  
  - genre (0/1)
- **Métriques** :  
  - âge : MAE  
  - genre : accuracy  
- **Objectif MLOps** :  
  - pipeline de données  
  - entraînement reproductible  
  - expérimentation trackée (MLflow)  
  - API d’inférence déployable (FastAPI + Docker)  
  - tests et CI/CD
