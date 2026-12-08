# OTTO – Multi-Event Recommender System

![Python](https://img.shields.io/badge/Python-3.10%2B-blue)
![Platform](https://img.shields.io/badge/Platform-Kaggle-20BEFF)
![Task](https://img.shields.io/badge/Task-Recommendation%20System-success)
![Status](https://img.shields.io/badge/Status-In%20Development-orange)

> Projet de recommandation de produits basé sur les interactions des utilisateurs avec une plateforme e-commerce, réalisé dans le cadre de la compétition **OTTO – Multi-Objective Recommender System** sur Kaggle.

---

## Sommaire

- [1. Présentation du projet](#1-présentation-du-projet)
- [2. Problématique et objectifs](#2-problématique-et-objectifs)
- [3. Données](#3-données)
- [4. Métrique d'évaluation](#4-métrique-dévaluation)
- [5. Architecture globale](#5-architecture-globale)
- [6. Organisation du dépôt](#6-organisation-du-dépôt)
- [7. Notebooks du projet](#7-notebooks-du-projet)
- [8. Algorithmes étudiés](#8-algorithmes-étudiés)
- [9. Méthodologie expérimentale](#9-méthodologie-expérimentale)
- [10. Environnement et dépendances](#10-environnement-et-dépendances)
- [11. Exécution sur Kaggle](#11-exécution-sur-kaggle)
- [12. Résultats et suivi des expériences](#12-résultats-et-suivi-des-expériences)
- [13. Génération de la soumission](#13-génération-de-la-soumission)
- [14. Limites et bonnes pratiques](#14-limites-et-bonnes-pratiques)
- [15. Livrables attendus](#15-livrables-attendus)
- [16. Références](#16-références)

---

## 1. Présentation du projet

L'objectif de ce projet est de construire un système de recommandation capable de prédire les articles susceptibles d'intéresser un utilisateur à partir de son historique d'interactions au sein d'une session.

Le projet s'appuie sur les données de la compétition Kaggle **OTTO – Multi-Objective Recommender System**. Les interactions observées sont de trois types :

- **Click** : consultation d'un article ;
- **Cart** : ajout d'un article au panier ;
- **Order** : achat d'un article.

Le système doit produire, pour chaque session du jeu de test, une liste de recommandations adaptée à chacun de ces trois objectifs.

Le développement est organisé sous forme de notebooks Kaggle, avec du code réutilisable regroupé dans `src/`.

### En bref

| Élément                      | Description                                     |
|------------------------------| ------------------------------------------------|
| Domaine                      | Systèmes de recommandation                      |
| Problème                     | Recommandation multi-événements et séquentielle |
| Plateforme d'expérimentation | Kaggle Notebooks                                |
| Langage principal            | Python                                          |
| Données                      | Interactions de sessions e-commerce             |
| Sortie                       | Fichier `submission.csv`                        |
| Évaluation                   | Weighted Recall@20                              |

## 2. Problématique et objectifs

### Problématique

Comment recommander efficacement les articles les plus pertinents à partir des interactions précédentes d'une session, alors que les comportements « consulter », « ajouter au panier » et « acheter » ne représentent pas le même niveau d'intention ?

### Objectifs techniques

1. Comprendre la structure et les caractéristiques du jeu de données.
2. Préparer les séquences d'interactions sans introduire de fuite de données.
3. Construire des méthodes de référence simples.
4. Explorer des méthodes de co-visitation pour découvrir les associations entre articles.
5. Tester des modèles de Machine Learning et de Deep Learning séquentiel.
6. Générer un ensemble de candidats complémentaire.
7. Apprendre à classer et combiner les candidats.
8. Évaluer les modèles avec une implémentation cohérente de la métrique officielle.
9. Produire un fichier de soumission conforme au format Kaggle.

## 3. Données

Les fichiers sont fournis par la compétition Kaggle. Les noms exacts et les colonnes doivent être vérifiés dans l'interface Kaggle et dans le notebook d'exploration avant toute hypothèse de traitement.

### Fichiers principaux

| Fichier | Utilisation |
|---|---|
| `train.jsonl` | Historique d'interactions utilisé pour l'entraînement |
| `test.jsonl` | Sessions pour lesquelles il faut produire des recommandations |
| `sample_submission.csv` | Exemple du format de soumission attendu |

Selon les ressources disponibles dans la compétition, des fichiers ou embeddings additionnels peuvent également être proposés. Ils ne doivent être utilisés qu'après vérification de leur disponibilité et de leur format.

### Structure conceptuelle d'une interaction

Une interaction contient généralement des informations permettant d'identifier :

- la session ;
- l'article consulté ou manipulé ;
- l'horodatage de l'interaction ;
- le type d'événement.

**Important :** le notebook `01_data_exploration.ipynb` doit confirmer les noms de champs, les types, les valeurs manquantes, les distributions et le nombre réel d'enregistrements. Ne pas supposer qu'un schéma non vérifié est exact.

### Analyses exploratoires recommandées

- Nombre de sessions et d'interactions ;
- Nombre d'articles distincts ;
- Répartition des événements `clicks`, `carts` et `orders` ;
- Longueur des sessions ;
- Distribution temporelle ;
- Popularité des articles ;
- Répétitions d'articles dans une session ;
- Différences entre train et test.

## 4. Métrique d'évaluation

La compétition utilise une métrique de **Recall@20 pondéré** pour les trois types d'événements.

| Événement | Poids |
|---|---:|
| Clicks | 0,10 |
| Carts | 0,30 |
| Orders | 0,60 |

Pour chaque type d'événement, le système doit proposer au maximum 20 articles. Le score final combine les rappels des trois tâches avec les poids officiels.

Une implémentation locale de l'évaluation doit être testée sur de petits exemples contrôlés, puis comparée aux règles de la compétition. Les découpages d'entraînement et de validation doivent respecter la chronologie et le protocole retenu afin d'éviter la fuite de données.

## 5. Architecture globale

L'architecture suit une chaîne allant des données brutes jusqu'au fichier de soumission.

```mermaid
flowchart TD
    A["Données Kaggle<br/>train.jsonl / test.jsonl"] --> B["Exploration et validation du schéma"]
    B --> C["Prétraitement<br/>sessions et événements"]
    C --> D["Découpage train / validation<br/>sans fuite temporelle"]
    D --> E["Génération de candidats"]
    E --> F1["Popularité et récence"]
    E --> F2["Co-visitation"]
    E --> F3["Machine Learning"]
    E --> F4["Deep Learning séquentiel"]
    F1 --> G["Fusion des candidats et des scores"]
    F2 --> G
    F3 --> G
    F4 --> G
    G --> H["Ranking / Ensemble"]
    H --> I["Évaluation Weighted Recall@20"]
    I --> J["Inférence sur test"]
    J --> K["Vérification du format"]
    K --> L["submission.csv"]
```

### Image d'architecture

Lorsque l'image créée pour le projet est ajoutée au dépôt, placez-la à cet emplacement :

`presentation/OTTO_Architecture.png`

Le bloc suivant l'affichera automatiquement sur GitHub si le fichier existe :

![Architecture globale du projet](presentation/OTTO_Architecture.png)

Si l'image n'est pas encore disponible dans le dépôt, le diagramme Mermaid ci-dessus fournit une représentation autonome de l'architecture.

## 6. Organisation du dépôt

```text
OTTO_Competition/
│
├── README.md
├── requirements.txt
├── PROJECT_LOG.md
│
├── data/
│   ├── raw/                 # Données originales (non versionnées)
│   ├── processed/           # Données préparées et features
│   └── external/            # Ressources externes autorisées
│
├── notebooks/
│   ├── 01_data_exploration.ipynb
│   ├── 02_data_preprocessing.ipynb
│   ├── 03_train_validation_split.ipynb
│   ├── 04_popularity_baseline.ipynb
│   ├── 05_covisit_models.ipynb
│   ├── 06_feature_engineering.ipynb
│   ├── 07_ml_models.ipynb
│   ├── 08_lstm_model.ipynb
│   ├── 09_sasrec_model.ipynb
│   ├── 10_candidate_generation.ipynb
│   ├── 11_ranking_ensemble.ipynb
│   ├── 12_model_evaluation.ipynb
│   ├── 13_final_inference.ipynb
│   └── 14_submission_generation.ipynb
│
├── src/
│   ├── data/
│   ├── features/
│   ├── models/
│   ├── recommendation/
│   └── evaluation/
│
├── models/
│   ├── checkpoints/
│   └── trained/
│
├── results/
│   ├── metrics/
│   ├── comparisons/
│   └── figures/
│
├── submissions/
│   └── submission_history/
│
├── presentation/
│   ├── OTTO_Project_Presentation.pptx
│   ├── OTTO_Project_Presentation.pdf
│   ├── OTTO_Architecture.png
│   └── Oral_Presentation_4min.md
│
└── docs/
    ├── competition_overview.md
    ├── dataset_description.md
    ├── methodology.md
    ├── algorithms_comparison.md
    ├── evaluation_protocol.md
    └── installation_and_execution.md
```

Les dossiers peuvent être créés progressivement. Les données originales, checkpoints volumineux et fichiers générés ne doivent pas être ajoutés automatiquement à Git : vérifier les règles de la compétition et la taille des fichiers avant publication.

## 7. Notebooks du projet

| N° | Notebook | Objectif principal |
|---:|---|---|
| 01 | `01_data_exploration.ipynb` | Explorer les fichiers, le schéma et les distributions |
| 02 | `02_data_preprocessing.ipynb` | Préparer les sessions et les événements |
| 03 | `03_train_validation_split.ipynb` | Construire une validation réaliste et sans fuite |
| 04 | `04_popularity_baseline.ipynb` | Établir une première référence |
| 05 | `05_covisit_models.ipynb` | Construire les associations entre articles |
| 06 | `06_feature_engineering.ipynb` | Créer les caractéristiques des sessions et candidats |
| 07 | `07_ml_models.ipynb` | Tester les modèles de Machine Learning |
| 08 | `08_lstm_model.ipynb` | Étudier une architecture LSTM séquentielle |
| 09 | `09_sasrec_model.ipynb` | Étudier SASRec et l'attention causale |
| 10 | `10_candidate_generation.ipynb` | Combiner les sources de candidats |
| 11 | `11_ranking_ensemble.ipynb` | Classer et fusionner les candidats |
| 12 | `12_model_evaluation.ipynb` | Comparer les approches et analyser les erreurs |
| 13 | `13_final_inference.ipynb` | Générer les prédictions du jeu de test |
| 14 | `14_submission_generation.ipynb` | Vérifier et exporter la soumission finale |

Chaque notebook devrait inclure : objectif, hypothèses, configuration, code, contrôles, résultats réellement obtenus et conclusion.

## 8. Algorithmes étudiés

### 8.1 Méthodes de référence

- **Popularity** : recommande les articles les plus fréquents.
- **Recent Items** : exploite les articles récents ou les événements récents d'une session.

Ces méthodes sont rapides et servent de références pour mesurer l'intérêt des approches plus complexes.

### 8.2 Co-visitation

La co-visitation mesure les associations entre articles observés dans des sessions communes. Plusieurs variantes peuvent être étudiées :

- click-to-click ;
- cart-to-cart ;
- order-to-order ;
- associations entre types d'événements ;
- pondération par récence et distance temporelle.

Elle peut être efficace pour générer des candidats, mais nécessite une construction attentive des matrices et une gestion de la mémoire.

### 8.3 Machine Learning

Modèles envisageables :

- Logistic Regression ;
- Random Forest ;
- LightGBM ;
- XGBoost ;
- CatBoost, si les ressources et le temps le permettent.

Ils peuvent estimer la pertinence d'un couple session–article à partir de caractéristiques conçues à cet effet. Un modèle de ranking peut ensuite ordonner les candidats.

### 8.4 Deep Learning séquentiel

- **LSTM** : apprend des dépendances séquentielles dans les interactions.
- **GRU** : variante récurrente plus légère à comparer au LSTM.
- **SASRec** : modèle de recommandation séquentielle basé sur l'auto-attention.
- **Transformer** : famille d'architectures à explorer si le budget de calcul le permet.

Les modèles profonds peuvent nécessiter davantage de mémoire, de temps d'entraînement et de réglage. Leur intérêt doit être démontré par une validation fiable.

### 8.5 Ranking et ensemble

Les candidats issus de plusieurs méthodes peuvent être fusionnés puis classés :

- fusion pondérée de scores ;
- Reciprocal Rank Fusion (RRF) ;
- LightGBM Ranker ;
- stacking, si les données de validation sont construites correctement.

La complexité supplémentaire n'est justifiée que si elle améliore les performances de validation de manière reproductible.

## 9. Méthodologie expérimentale

Pour rendre les résultats crédibles et reproductibles :

1. Définir un protocole de validation avant de comparer les modèles.
2. Respecter l'ordre temporel des événements.
3. Ne jamais utiliser les cibles de validation dans la génération des features.
4. Fixer les graines aléatoires lorsque cela est pertinent.
5. Enregistrer les paramètres, versions, temps d'exécution et scores.
6. Comparer chaque modèle à une baseline.
7. Conserver les prédictions de validation utiles à l'analyse.
8. Réentraîner la solution retenue selon le protocole final.

### Tableau de suivi conseillé

| Expérience | Modèle | Validation | Weighted Recall@20 | Temps | Commentaire |
|---|---|---|---:|---:|---|
| EXP-001 | Popularity | À définir | À mesurer | À mesurer | Baseline |
| EXP-002 | Co-visitation | À définir | À mesurer | À mesurer | Associations |
| EXP-003 | LightGBM | À définir | À mesurer | À mesurer | Ranking / scoring |
| EXP-004 | LSTM | À définir | À mesurer | À mesurer | Séquentiel |
| EXP-005 | SASRec | À définir | À mesurer | À mesurer | Attention |
| EXP-006 | Ensemble | À définir | À mesurer | À mesurer | Fusion |

Les cellules « à mesurer » doivent être remplacées uniquement par des résultats issus d'exécutions réelles.

## 10. Environnement et dépendances

Le projet est conçu pour être exécuté principalement dans **Kaggle Notebooks**.

- Activer l'accélérateur GPU uniquement pour les expériences qui en bénéficient.
- Vérifier les versions des bibliothèques déjà installées dans l'image Kaggle.
- Éviter de réinstaller toutes les dépendances sans nécessité.
- Sauvegarder les artefacts importants dans `/kaggle/working/` puis les télécharger ou les enregistrer comme Kaggle Dataset / Model selon le besoin.

Le fichier `requirements.txt` fourni avec ce dépôt constitue une base pour un environnement Python compatible. Les versions peuvent être ajustées après vérification de l'environnement Kaggle réellement utilisé.

## 11. Exécution sur Kaggle

### Étape 1 – Ouvrir la compétition

Accéder à la page officielle :

https://www.kaggle.com/competitions/otto-recommender-system

Vérifier l'accès à la compétition et accepter ses règles si cela n'a pas déjà été fait.

### Étape 2 – Créer un notebook

Créer un notebook Kaggle, sélectionner les données de la compétition dans **Add Input**, puis vérifier les chemins disponibles.

Exemple de vérification :

```python
from pathlib import Path

for path in Path("/kaggle/input").rglob("*"):
    if path.is_file():
        print(path)
```

Ne pas coder les chemins des fichiers avant d'avoir vérifié leur emplacement réel.

### Étape 3 – Exécuter les notebooks dans l'ordre

Commencer par l'exploration, puis suivre l'ordre indiqué dans la section des notebooks. Les notebooks dépendants doivent utiliser des artefacts sauvegardés et des chemins documentés.

### Étape 4 – Sauvegarder les résultats

Les fichiers produits pendant une session Kaggle doivent être placés dans `/kaggle/working/`. Pour les réutiliser dans d'autres notebooks ou sessions, les exporter comme artefacts ou les enregistrer dans un Kaggle Dataset privé.

## 12. Résultats et suivi des expériences

Les résultats doivent être centralisés dans `results/` :

- scores de validation ;
- tableaux comparatifs ;
- courbes d'entraînement ;
- analyses des erreurs ;
- temps d'exécution et consommation mémoire.

Ne pas présenter un score local comme un score public Kaggle. Distinguer clairement validation locale, score public et score privé lorsqu'ils sont disponibles.

## 13. Génération de la soumission

Le notebook final doit :

1. Charger les sessions de test.
2. Charger les artefacts nécessaires.
3. Générer les candidats pour chaque session.
4. Produire les recommandations pour les trois événements.
5. Limiter chaque liste au nombre d'articles autorisé par la compétition.
6. Respecter exactement le schéma du fichier `sample_submission.csv`.
7. Vérifier les valeurs manquantes, doublons, types et nombre de lignes.
8. Enregistrer le résultat dans `/kaggle/working/submission.csv`.

Exemple de contrôle générique à adapter au format réel :

```python
import pandas as pd
from pathlib import Path

submission_path = Path("/kaggle/working/submission.csv")
assert submission_path.exists(), "Le fichier de soumission n'existe pas."

submission = pd.read_csv(submission_path)
print(submission.head())
print(submission.shape)
print(submission.isna().sum())
```

Toujours comparer les colonnes et le format avec `sample_submission.csv` avant de soumettre.

## 14. Limites et bonnes pratiques

- **Mémoire** : les données et matrices de co-visitation peuvent être volumineuses. Utiliser des types adaptés, des traitements par blocs et des formats efficaces comme Parquet lorsque cela est utile.
- **Temps de calcul** : commencer par des baselines rapides avant les architectures profondes.
- **Fuite de données** : séparer correctement les interactions utilisées pour construire les features et celles utilisées comme cibles.
- **Surapprentissage** : comparer les performances sur une validation indépendante.
- **Reproductibilité** : consigner les graines, paramètres et versions.
- **Complexité** : ne retenir que les modèles dont le gain est mesuré.
- **Conformité** : respecter les règles de la compétition et les limites de ressources Kaggle.



## 15. Références

- [Compétition OTTO – Kaggle](https://www.kaggle.com/competitions/otto-recommender-system)
- [Documentation Kaggle Notebooks](https://www.kaggle.com/docs/notebooks)
- [Documentation pandas](https://pandas.pydata.org/docs/)
- [Documentation PyTorch](https://pytorch.org/docs/stable/index.html)
- [Documentation LightGBM](https://lightgbm.readthedocs.io/)
- [Documentation XGBoost](https://xgboost.readthedocs.io/)

---

## État du projet

**Statut :** architecture et plan de travail définis. Les expériences, scores, modèles entraînés et résultats de soumission doivent être renseignés au fur et à mesure des exécutions réelles.

Pour suivre les changements, utiliser `PROJECT_LOG.md` et noter pour chaque étape : date, notebook, modification, résultat, problème rencontré et prochaine action.
