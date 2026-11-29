# Détection et classification d'avions militaires sur images satellites

Projet du module « Introduction à l'IA » (IPSA Toulouse) : localiser les avions dans
une image satellite et déterminer leur modèle (20 classes, A1 à A20).

**Pour découvrir le projet : [le notebook de visite guidée](notebooks/projet_avions.ipynb)**
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Paul-locatelli/reconnaissance-avions-militaires/blob/main/notebooks/projet_avions.ipynb)
(données, pipeline, résultats recalculés et démo, résultats déjà affichés).

- Dépôt : https://github.com/Paul-locatelli/reconnaissance-avions-militaires
- Corpus de test annoté par le modèle : [corpus_test_annote.zip](https://github.com/Paul-locatelli/reconnaissance-avions-militaires/releases/download/v1.0/corpus_test_annote.zip)
- Poids des modèles entraînés : [poids_modeles.zip](https://github.com/Paul-locatelli/reconnaissance-avions-militaires/releases/download/v1.0/poids_modeles.zip)
  (release [v1.0](https://github.com/Paul-locatelli/reconnaissance-avions-militaires/releases/tag/v1.0))
- Notebook dans Colab : placer `student-dataset 2` à la racine de son Google Drive, choisir un GPU,
  puis *Exécution → Tout exécuter*

## Installation

Python 3.12 et [uv](https://docs.astral.sh/uv/) :

```bash
uv venv --python 3.12 .venv
uv pip install --python .venv/Scripts/python.exe -r requirements.txt --torch-backend=auto
```

`--torch-backend=auto` installe la version de PyTorch adaptée au GPU NVIDIA de la machine.
`requirements-lock.txt` fige les versions exactes testées (PyTorch 2.14 + CUDA 13.0, Ultralytics 8.4).
Le dataset fourni doit se trouver dans `student-dataset 2/` (`images/` et `annotations/`).

Pour utiliser les modèles sans les réentraîner, télécharger
[poids_modeles.zip](https://github.com/Paul-locatelli/reconnaissance-avions-militaires/releases/download/v1.0/poids_modeles.zip)
à la racine du projet, puis l'extraire (il recrée `runs/<modèle>/.../best.pt`) :

```bash
.venv/Scripts/python -m zipfile -e poids_modeles.zip .
```

## Préparation des données

À lancer dans l'ordre, depuis la racine du projet :

```bash
.venv/Scripts/python -m src.analyze_dataset   # contrôles, statistiques, figures
.venv/Scripts/python -m src.split_dataset     # split train/val/test par image
.venv/Scripts/python -m src.voc_to_yolo       # dataset au format YOLO
.venv/Scripts/python -m src.make_crops        # vignettes pour le classifieur
```

| Étape | Sortie |
|---|---|
| Analyse | `reports/class_stats.csv`, `reports/figures/*.png` |
| Split | `data/splits/{train,val,test}.txt` (versionné), `reports/split_summary.csv` |
| YOLO | `data/yolo/images/`, `data/yolo/labels/`, `data/yolo/data.yaml` |
| Vignettes | `data/crops/{split}/{classe}/*.jpg`, `data/crops/crops.csv` |

## Choix de préparation

- **Split 70/15/15 par image, stratifié sur la classe dominante.** 79 % des images ne
  contiennent qu'un type d'avion : découper par vignette mettrait des copies du même
  avion en train et en test (fuite de données).
- **Un seul dataset YOLO pour les deux détecteurs.** Le modèle 20 classes l'utilise tel
  quel ; le détecteur « avion » l'utilise avec `single_cls=True`.
- **Vignettes carrées avec 10 % de marge par côté.** Le carré conserve les proportions
  au redimensionnement ; la même fonction (`src/crops.py`) servira à l'inférence.

## Entraînement et évaluation

Deux approches sont comparées :

1. **YOLO 20 classes** (baseline) : un seul modèle localise et reconnaît le type d'avion.
2. **Détecteur + classifieur** : un YOLO 1 classe trouve les avions, puis un CNN reconnaît le
   type sur chaque vignette. Score final = confiance de détection × probabilité de la classe.
   Deux classifieurs ont été essayés (ResNet50, ConvNeXt-Tiny), chacun sans et avec TTA
   (*test-time augmentation* : probabilités moyennées sur les 8 orientations de la vignette,
   4 rotations d'un quart de tour avec et sans symétrie ; vu de dessus, un avion tourné reste
   le même avion).

**Modèle retenu : détecteur + ConvNeXt-Tiny + TTA**, la configuration au meilleur F1 de validation.

```bash
.venv/Scripts/python -m src.train_yolo --name yolo11s_20cls                  # baseline 20 classes
.venv/Scripts/python -m src.evaluate_yolo --name yolo11s_20cls               # score Ultralytics sur le test
.venv/Scripts/python -m src.train_yolo --name yolo11s_avion --single-cls     # détecteur 1 classe
.venv/Scripts/python -m src.evaluate_yolo --name yolo11s_avion --single-cls
.venv/Scripts/python -m src.train_classifier --name resnet50                 # classifieurs de vignettes
.venv/Scripts/python -m src.train_classifier --name convnext_tiny --model convnext_tiny
.venv/Scripts/python -m src.compare_models                                   # comparaison des configurations
```

Après un plantage, `python -m src.train_yolo --name <nom> --resume` reprend depuis le dernier
checkpoint, et `python -m src.train_classifier --name <nom> --eval-only` refait seulement le test.

Les poids sont écrits dans `runs/` (non versionné, publié dans la release v1.0), les scores dans `reports/`.
Pour lire les scores dans Excel, ouvrir `reports/resultats.xlsx` (un onglet par tableau), régénéré par
`python -m src.export_excel` : les CSV, ouverts directement, tiennent dans une seule colonne sous un Excel
réglé en français.

### Résultats sur le test (200 images, 1287 avions)

Comparaison avec le même code de métriques (`src/detection_metrics.py`, style COCO). Pour chaque
configuration, le seuil de confiance est choisi sur la validation (meilleur F1), puis appliqué au
test. La configuration retenue est celle au meilleur F1 de **validation** : le test ne sert pas à choisir.

| Configuration | F1 val | mAP50 | mAP50-95 | Précision | Rappel | F1 | Temps / image |
|---|---|---|---|---|---|---|---|
| YOLO 20 classes | 0,950 | 0,967 | 0,793 | 0,971 | 0,950 | 0,960 | 46 ms |
| Détecteur + ResNet50 | 0,952 | 0,969 | 0,793 | 0,984 | 0,944 | 0,964 | 79 ms |
| Détecteur + ResNet50 + TTA | 0,958 | 0,975 | 0,801 | 0,985 | 0,970 | 0,978 | 199 ms |
| Détecteur + ConvNeXt-Tiny | 0,970 | 0,967 | 0,794 | 0,976 | 0,968 | 0,972 | 86 ms |
| **Détecteur + ConvNeXt-Tiny + TTA** | **0,973** | 0,976 | 0,802 | 0,976 | 0,973 | 0,974 | 217 ms |

(F1 val : validation ; autres colonnes : test. Temps mesurés sur GPU RTX 4060 Laptop.)

- **Le pipeline retenu dépasse la baseline** : F1 0,974 contre 0,960, rappel 0,973 contre 0,950,
  mAP50-95 0,802 contre 0,793, au prix d'une inférence 4 à 5 fois plus lente.
- **Le classifieur était le goulot d'étranglement** : seul, le détecteur 1 classe trouve 99,5 % des
  avions (précision 0,993, AP50 0,994, AP50-95 0,810, `reports/yolo11s_avion_test.csv`). Les avions
  perdus par le premier pipeline étaient mal classés, pas mal détectés. Un essai sur la validation
  l'a confirmé : changer la règle de score (détection seule, moyenne géométrique) n'apporte rien.
- **Deux leviers sans nouvelles données** : le TTA (+0,6 point de F1 de validation pour ResNet50,
  sans réentraînement) et un réseau plus récent, ConvNeXt-Tiny (+1,8 point). Combinés : +2,1 points.
- **Sur le test, ResNet50 + TTA passe devant** (F1 0,978 contre 0,974) : un écart de 0,4 point sur
  200 images est du bruit, d'où la règle de choisir sur la validation.
- **Classes difficiles** (F1 test, retenu contre baseline) : A5 0,94 contre 0,79 ; A11 0,88 contre 0,81 ;
  A13 1,00 contre 0,96 ; A15 0,96 contre 0,89. La baseline reste meilleure sur A12 (0,99 contre 0,96)
  et A20 (0,98 contre 0,97). Détail : `reports/comparaison_test.csv`.
- **Erreur résiduelle principale** : 26 % des vignettes A11 classées A14 par ConvNeXt
  (`reports/figures/cls_convnext_tiny_confusion_matrix.png`) ; A11 est une classe rare (27 avions au test).

Entraînements :

- **YOLO11s 20 classes** : pré-entraîné COCO, 800 px, 100 époques (1 h), meilleure époque 78.
  Principale erreur : 29 % des A5 prédits A13, presque tous dans une seule image (539, ombres
  très marquées), voir `reports/figures/yolo11s_20cls_erreur_image539.jpg`.
- **YOLO11s 1 classe** : mêmes réglages avec `single_cls`, 100 époques, meilleure époque 100.
- **Classifieurs** : vignettes 224 px, perte pondérée par classe, mêmes réglages pour les deux.
  ResNet50 (pré-entraîné ImageNet-1k) : meilleure époque 16, F1 macro de validation 0,955.
  ConvNeXt-Tiny (pré-entraîné ImageNet-12k puis 1k) : meilleure époque 9, F1 macro de validation
  0,976 ; sur les vignettes du test, 98,6 % d'exactitude (ResNet50 : 97,8 %).

Ultralytics annonce un mAP50 plus élevé pour la baseline (0,989 contre 0,967 ici), pour deux raisons :
son évaluation garde plusieurs classes candidates par boîte, ce qui gonfle le mAP d'un modèle
multi-classes, et son AP interpole la courbe précision/rappel au lieu de la lire en marches comme COCO.
Sur le détecteur 1 classe, où la première raison ne joue pas, les deux calculs ne diffèrent que de
0,009 en AP50 et de 0,006 en AP50-95.

## Interface de démonstration

```bash
.venv/Scripts/python -m src.app        # puis ouvrir http://127.0.0.1:7860
```

- Déposer une image satellite, choisir un des 6 exemples, ou cliquer sur « Image du test au hasard »
  (une des 200 images du test, jamais vues à l'entraînement ni utilisées pour les réglages).
- Choisir l'approche ; le seuil de confiance prend la valeur choisie sur la validation, et reste réglable.
- Si l'image vient du dataset, chaque prédiction est comparée à la vérité terrain : vert = correct,
  orange = mauvaise classe, rouge = fausse détection, pointillés rouges = avion manqué.
- Le tableau liste chaque détection (classe, score, verdict, coordonnées de la boîte).
- « Scores en direct » tire au hasard 10 à 200 images du test et recalcule précision, rappel et F1 de
  chaque approche, à son seuil de validation, avec `src/detection_metrics.py`. Sur les 200 images, on
  retrouve exactement les scores du tableau ci-dessus (environ 1 min sur GPU).

Les modèles sont chargés une fois au démarrage, avec un premier passage à vide pour que la
première analyse de la démo soit rapide. Options `--host 0.0.0.0` (accès depuis un autre poste),
`--no-tta` (plus rapide, utile sur CPU) et `--baseline / --detector / --classifier` (autres poids).

## Corpus de test annoté

```bash
.venv/Scripts/python -m src.annotate_corpus --images <dossier du corpus de test> --zip
.venv/Scripts/python -m src.annotate_corpus          # sans --images : les 200 images de notre split de test
```

Le modèle retenu (détecteur + ConvNeXt-Tiny + TTA, seuil de validation 0,45) annote chaque image :

- `outputs/corpus_test_annote/annotations/*.xml` : Pascal VOC, même format que les annotations
  fournies, avec en plus une balise `<score>` (confiance du modèle) par avion ;
- `outputs/corpus_test_annote/images/*.jpg` : images avec les boîtes et les classes dessinées ;
- `outputs/corpus_test_annote/detections.csv` : toutes les détections dans un seul tableau ;
- `outputs/corpus_test_annote.zip` (option `--zip`) : l'ensemble, à partager
  ([téléchargement](https://github.com/Paul-locatelli/reconnaissance-avions-militaires/releases/download/v1.0/corpus_test_annote.zip)
  pour notre split de test).

Contrôle : relus comme des annotations et comparés à la vérité terrain, les XML de notre split de
test redonnent exactement les scores de la comparaison (précision 0,976, rappel 0,973, F1 0,974).
Les XML et le CSV de ce split sont versionnés ; les images et le zip, trop lourds, ne le sont pas.

## Docker

L'image contient le code et les poids des 3 modèles, et fait l'inférence sur CPU : elle tourne
sur n'importe quelle machine, sans GPU. Les poids doivent être présents dans `runs/` avant la
construction (ils ne sont pas versionnés : les extraire de `poids_modeles.zip`, voir Installation).

```bash
docker build -t avions-militaires .
docker run --rm -p 7860:7860 avions-militaires          # puis ouvrir http://localhost:7860
```

Avec le dataset monté, l'interface propose les exemples et la comparaison à la vérité terrain
(sous PowerShell, remplacer `$(pwd)` par `${PWD}`) :

```bash
docker run --rm -p 7860:7860 -v "$(pwd)/student-dataset 2:/app/student-dataset 2:ro" avions-militaires
```

Annoter un corpus avec le conteneur :

```bash
docker run --rm -v "<dossier du corpus>:/corpus:ro" -v "$(pwd)/outputs:/app/outputs" avions-militaires \
    python -m src.annotate_corpus --images /corpus --zip
```

Choix : PyTorch en version CPU (image bien plus légère que la version CUDA), versions exactes
reprises de `requirements-lock.txt`, et `.dockerignore` en liste blanche pour ne copier que le
nécessaire. L'interface du conteneur démarre sans TTA : sur CPU, le pipeline prend 1,4 à 2,4 s
par image sans TTA, contre 8 à 17 s avec (F1 de validation 0,970 contre 0,973). L'annotation
d'un corpus garde le TTA par défaut ; ajouter `--no-tta` pour aller plus vite.

Vérifié avec Docker Desktop 4.99 (moteur 29.9, Windows 11 + WSL 2) : image de 3,3 Go, interface
prête en 35 s environ, 800 Mo de mémoire au repos, 2,4 s pour l'image 539 (17 avions) sans TTA.
Sur 3 images du test, l'annotation dans le conteneur (CPU) redonne les mêmes 85 avions que sur
GPU : mêmes classes, mêmes boîtes, mêmes scores.

## Structure

```
src/
├── config.py           chemins et liste des classes
├── voc.py              lecture des annotations Pascal VOC
├── images.py           lecture/écriture d'images
├── crops.py            découpe d'une vignette autour d'une boîte
├── plotting.py         style commun des figures
├── analyze_dataset.py
├── split_dataset.py
├── voc_to_yolo.py
├── make_crops.py
├── train_yolo.py       entraînement YOLO (20 classes ou 1 classe)
├── evaluate_yolo.py    métriques Ultralytics par classe sur le test
├── classifier.py       CNN de vignettes : modèle, transformations, chargement
├── train_classifier.py entraînement et test du classifieur
├── pipeline.py         les deux approches derrière la même interface predict(image)
├── detection_metrics.py  AP, mAP, précision, rappel, F1 codés à la main (style COCO)
├── compare_models.py   comparaison des deux approches sur le test
├── export_excel.py     classeur Excel des scores (reports/resultats.xlsx)
├── drawing.py          dessin des boîtes et des verdicts
├── app.py              interface de démonstration (Gradio)
└── annotate_corpus.py  annotation d'un corpus d'images (XML Pascal VOC + images annotées)

notebooks/
└── projet_avions.ipynb visite guidée du projet, exécutable dans Google Colab
```
