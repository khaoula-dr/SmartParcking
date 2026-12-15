# Smart Parking — Détection et comptage intelligent des places de stationnement

## 1. Présentation du projet

**Smart Parking** est un projet académique réalisé dans le cadre du module Big Data et Intelligence Artificielle à l'ENSA Marrakech, durant l'année universitaire 2026–2027.

Il vise à concevoir et développer un système intelligent capable de détecter les places de stationnement libres et occupées à partir d'images et de vidéos, de calculer le taux d'occupation d'un parking et de présenter les résultats à travers une interface de visualisation.

Le projet repose sur l'étude et la mise en œuvre de deux approches complémentaires :

- **Approche CNN (Convolutional Neural Network)** : classification des images de places de stationnement à partir du dataset PKLot, avec exploitation des annotations XML pour localiser les places sur des images complètes.
- **Approche SVM (Support Vector Machine)** : classification des places extraites d'une vidéo à l'aide d'un modèle SVM entraîné sur un dataset Kaggle, puis intégration dans un système de détection vidéo et un dashboard Web développé avec Flask.

Les deux approches sont développées dans des dossiers distincts afin de séparer les données, les modèles, les scripts et les résultats expérimentaux.

## 2. Architecture générale

```mermaid
flowchart TD
    A["Smart Parking"] --> B["Approche CNN"]
    A --> C["Approche SVM"]

    B --> D["Dataset PKLot"]
    D --> E["Prétraitement des images"]
    E --> F["Entraînement CNN"]
    F --> G["Classification des places"]
    G --> H["Évaluation et résultats"]

    C --> I["Dataset Kaggle"]
    I --> J["Prétraitement des images"]
    J --> K["Entraînement SVM"]
    K --> L["Modèle SVM sauvegardé"]
    L --> M["Détection sur vidéo"]
    M --> N["Calcul des statistiques"]
    N --> O["Dashboard Flask"]
    N --> P["Export CSV"]
```

## 3. Structure du dépôt

```text
Smart-Parking/
│
├── CNN/
│   ├── dashboard/
│   │   └── app.py
│   │
│   ├── data/
│   │   ├── test.csv
│   │   ├── train.csv
│   │   └── validation.csv
│   │
│   ├── dataset/
│   │   └── PKLot/
│   │       ├── PKLot/
│   │       └── PKLotSegmented/
│   │
│   ├── models/
│   │   ├── best_model.keras
│   │   ├── best_model_bn.keras
│   │   └── cnn_baseline.keras
│   │
│   ├── notebooks/
│   │   ├── 01_exploration.ipynb
│   │   ├── 02_cnn_training.ipynb
│   │   └── 03_parking_detection.ipynb
│   │
│   ├── results/
│   │   ├── accuracy_par_parking_meteo.png
│   │   ├── baseline_metrics.json
│   │   ├── comparaison_modeles.csv
│   │   ├── erreurs_par_parking_meteo.csv
│   │   ├── performance_par_parking_meteo.csv
│   │   └── predictions_test.csv
│   │
│   ├── src/
│   │
│   ├── video/
│   │   ├── masque_parking.png
│   │   └── video_parking.mp4
│   │
│   ├── parking_cnn_prediction.png
│   └── README.md
│
├── SVM/
│   ├── dataset/
│   │   ├── empty/
│   │   └── occupied/
│   │
│   ├── videos/
│   │   └── video_parking.mp4
│   │
│   ├── templates/
│   │   └── dashboard.html
│   │
│   ├── train.py
│   ├── fonctions.py
│   ├── detection.py
│   ├── visualisation.py
│   ├── app.py
│   ├── masque_parking.png
│   ├── model_parking.p
│   ├── statistiques_parking.csv
│   ├── graphe_distribution.png
│   ├── graphe_confusion.png
│   ├── graphe_apprentissage.png
│   └── graphe_precision.png
│
├── docs/
│
├── requirements.txt
├── .gitignore
└── README.md
```

## 4. Approche CNN

### 4.1 Objectif

L'approche CNN vise à apprendre automatiquement les caractéristiques visuelles permettant de distinguer une place libre d'une place occupée.

Elle repose sur le dataset **PKLot**, qui contient des images de parkings dans différentes conditions météorologiques ainsi que des annotations XML décrivant les emplacements et leur état d'occupation.
### 4.2 Architecture du modèle

```mermaid
flowchart LR
    A["Image RGB"] --> B["Prétraitement<br/>64 × 64<br/>Padding et normalisation"]
    B --> C["3 blocs convolutifs<br/>32 → 64 → 128 filtres<br/>Conv2D + MaxPooling"]
    C --> D["Global Average Pooling"]
    D --> E["Dense 64<br/>Dropout 0.5"]
    E --> F["Sigmoid"]
    F --> G["Libre / Occupée"]
```

Une variante du réseau intègre la Batch Normalization après les couches convolutives afin d'étudier son influence sur les performances.

### 4.3 Détection sur image complète

Les annotations XML du dataset PKLot permettent de localiser les places de stationnement dans une image complète et d'associer chaque région à son état d'occupation.

```mermaid
flowchart LR
    A["Image complète du parking"] --> B["Lecture du fichier XML"] --> C["Localisation des places"] --> D["Extraction des régions"]
    D --> E["Classification CNN"] --> F["État de chaque place"] --> G["Comptage des places libres et occupées"]
```
### 4.4 Dataset PKLot

Le dataset PKLot doit être téléchargé séparément et placé dans le dossier `dataset/` à la racine du dossier `CNN/`.

Chemin attendu :

```text
CNN/dataset/PKLot/
```

Il contient notamment :

- `PKLot/` : images complètes des parkings et fichiers XML d'annotation.
- `PKLotSegmented/` : images individuelles des places de stationnement classées selon leur état d'occupation.

**Important :** le dataset PKLot n'est pas inclus dans le dépôt GitHub en raison de sa taille. Il doit être ajouté localement avant d'exécuter les notebooks ou scripts qui utilisent les données d'origine.

### 4.5 Notebooks

| Notebook | Description |
|---|---|
| `01_exploration.ipynb` | Exploration et analyse du dataset |
| `02_cnn_training.ipynb` | Préparation des données et entraînement des modèles CNN |
| `03_parking_detection.ipynb` | Détection et classification des places sur les images de parking |

### 4.6 Modèles

| Fichier | Description |
|---|---|
| `cnn_baseline.keras` | Modèle CNN de référence |
| `best_model.keras` | Meilleur modèle CNN retenu |
| `best_model_bn.keras` | Meilleur modèle CNN avec Batch Normalization |

Les modèles sont sauvegardés au format Keras pour permettre leur réutilisation lors des phases de prédiction et d'évaluation.

## 5. Approche SVM

### 5.1 Objectif

L'approche SVM vise à détecter les places libres et occupées dans une vidéo de parking.

Elle combine un modèle de classification entraîné sur des images de places individuelles avec un système de traitement vidéo utilisant OpenCV et un masque défini manuellement.

### 5.2 Architecture du système

```mermaid
flowchart TD
    A["Dataset Kaggle"] --> B["Prétraitement des images"]
    B --> C["Redimensionnement 15 × 15"]
    C --> D["Aplatissement : 675 caractéristiques"]
    D --> E["Entraînement SVM RBF"]
    E --> F["Évaluation du modèle"]
    F --> G["Sauvegarde : model_parking.p"]

    H["Vidéo du parking"] --> I["Lecture des frames avec OpenCV"]
    I --> J["Application du masque manuel"]
    J --> K["Extraction des places"]
    K --> L["Détection des changements"]
    L --> M["Classification SVM"]
    G --> M

    M --> N["Places libres et occupées"]
    N --> O["Calcul des statistiques"]
    O --> P["Affichage vidéo"]
    O --> Q["Dashboard Flask"]
    O --> R["Export CSV"]
```

### 5.3 Dataset et entraînement

Le modèle est entraîné sur le dataset Kaggle `Parking_Lot_Detection_Counter`. Les images sont organisées dans `SVM/dataset/` en deux sous-dossiers : `empty/` (places libres) et `occupied/` (places occupées).

| Caractéristique | Valeur |
|---|---|
| Nombre total d'images | 6 090 |
| Images de places libres | 3 045 |
| Images de places occupées | 3 045 |
| Taille des images | 15 × 15 × 3 |
| Nombre de caractéristiques | 675 |
| Algorithme | SVM |
| Noyau | RBF |
| Paramètre C | 1.0 |
| Paramètre gamma | scale |
| Modèle sauvegardé | `model_parking.p` (généré par `train.py`) |

La répartition des données est stratifiée :

- Entraînement : 70 %
- Validation : 15 %
- Test : 15 %

### 5.4 Détection vidéo

Le système vidéo suit les étapes suivantes :

1. Lecture des frames à partir de la vidéo.
2. Application du masque pour identifier les régions de stationnement.
3. Extraction des régions correspondant aux places.
4. Comparaison périodique des frames afin de détecter les changements.
5. Classification des régions modifiées à l'aide du modèle SVM.
6. Mise à jour de l'état des places.
7. Calcul du nombre de places libres, occupées et du taux d'occupation.
8. Affichage des résultats et enregistrement des statistiques.

Le traitement des changements est effectué périodiquement, toutes les 30 frames dans la configuration développée.

### 5.5 Masque de parking

Le masque est créé manuellement avec le logiciel Inkscape à partir d'une image de référence extraite de la vidéo. Des rectangles blancs sont dessinés sur chaque place, sur un fond noir, puis l'image est exportée au format PNG en 1920 × 1080 pixels (`masque_parking.png`).

- Les régions blanches correspondent aux places à analyser.
- Les régions noires correspondent aux zones ignorées.
- Chaque région définie représente un emplacement de stationnement.

Le masque est lu avec OpenCV (`connectedComponentsWithStats`), qui extrait automatiquement les coordonnées de chaque rectangle blanc.

Cette méthode suppose une caméra fixe. Un changement de position ou d'angle de vue peut nécessiter la création d'un nouveau masque.

### 5.6 Dashboard Flask

Le dashboard permet de visualiser les résultats de la détection vidéo.

Il présente notamment :

- Le nombre de places libres.
- Le nombre de places occupées.
- Le nombre total de places.
- Le taux d'occupation.
- Le statut général du parking.
- Le flux vidéo annoté.
- L'heure de la dernière mise à jour.
- L'évolution de l'occupation.
- L'historique récent des statistiques.
- Les notifications signalant les places qui se libèrent.

Les statistiques sont également enregistrées dans le fichier `statistiques_parking.csv` (toutes les 30 frames).

### 5.7 Indicateurs d'occupation

| Taux d'occupation | Statut |
|---|---|
| Inférieur à 50 % | OUVERT |
| De 50 % à moins de 80 % | MOYEN |
| Supérieur ou égal à 80 % | COMPLET |

## 6. Technologies utilisées

| Technologie | Utilisation |
|---|---|
| Python | Développement du système |
| TensorFlow / Keras | Construction et entraînement du CNN |
| OpenCV | Traitement d'images et de vidéos |
| NumPy | Manipulation des données numériques |
| scikit-learn | Entraînement et prédiction SVM |
| scikit-image | Prétraitement et redimensionnement des images |
| Flask | Développement du dashboard Web |
| Matplotlib | Visualisation des résultats |
| Seaborn | Visualisation des métriques |
| Pickle | Sauvegarde et chargement du modèle SVM |

## 7. Installation

### 7.1 Cloner le dépôt

```bash
git clone <URL_DU_DEPOT>
cd Smart-Parking
```

### 7.2 Installer les dépendances

Si un fichier `requirements.txt` est présent à la racine :

```bash
pip install -r requirements.txt
```

Sinon, installer les dépendances nécessaires à chaque approche selon les environnements utilisés.

### 7.3 Préparer les données CNN

Télécharger le dataset PKLot puis le placer dans :

```text
CNN/dataset/PKLot/
```

Vérifier que les dossiers `PKLot/` et `PKLotSegmented/` sont présents.

### 7.4 Exécuter l'approche CNN

Ouvrir les notebooks du dossier `CNN/notebooks/` dans Jupyter Notebook ou JupyterLab.

Commencer par :

```text
01_exploration.ipynb
```

Puis poursuivre avec l'entraînement :

```text
02_cnn_training.ipynb
```

Enfin, exécuter :

```text
03_parking_detection.ipynb
```

### 7.5 Exécuter l'approche SVM

Les données sont déjà incluses dans le dépôt :

- le dataset (issu du dataset Kaggle `Parking_Lot_Detection_Counter`) dans `SVM/dataset/empty/` et `SVM/dataset/occupied/` ;
- la vidéo du parking dans `SVM/videos/video_parking.mp4`, stockée avec Git LFS (cloner le dépôt avec Git LFS installé, ou télécharger la vidéo depuis sa page GitHub).

Installer les dépendances nécessaires :

```bash
pip install opencv-python scikit-learn scikit-image numpy matplotlib seaborn flask
```

Se placer dans le dossier SVM :

```bash
cd SVM
```

Lancer l'entraînement du modèle (génère `model_parking.p`) :

```bash
python train.py
```

Générer les graphiques d'évaluation (`graphe_distribution.png`, `graphe_confusion.png`, `graphe_apprentissage.png`, `graphe_precision.png`) :

```bash
python visualisation.py
```

Lancer la détection vidéo (appuyer sur `q` pour quitter) :

```bash
python detection.py
```

Lancer le dashboard Flask :

```bash
python app.py
```

Puis ouvrir dans le navigateur :

```text
http://127.0.0.1:5000
```

## 8. Résultats expérimentaux

### 8.1 CNN

Les expérimentations CNN ont permis de comparer un modèle de référence et une variante intégrant la Batch Normalization.

| Modèle | Accuracy | AUC | Loss |
|---|---:|---:|---:|
| CNN classique | 99,00 % | 0,9976 | 0,0357 |
| CNN avec Batch Normalization | 99,43 % | 0,9983 | 0,0233 |

Ces résultats concernent la classification sur le dataset expérimental PKLot. Ils ne représentent pas une garantie de performance sur des vidéos réelles.

### 8.2 SVM

Les métriques de validation et de test rapportées pour le modèle SVM sont de 100 % pour la précision, le recall et le F1-score.

Ces résultats correspondent à l'évaluation sur le dataset utilisé pour l'entraînement et le test. Ils ne doivent pas être interprétés comme une précision garantie en conditions réelles.

## 9. Limites du projet

Le système présente plusieurs limites :

- Le CNN a principalement été évalué sur des images statiques.
- L'exploitation du CNN sur les vidéos disponibles a rencontré des difficultés de localisation et d'extraction des places.
- La détection vidéo SVM repose sur un masque manuel.
- La méthode du masque suppose une caméra fixe et une perspective stable.
- Les performances en conditions réelles restent à approfondir.
- Les variations d'éclairage, les occultations et les changements de perspective peuvent affecter la détection.

## 10. Perspectives

Les améliorations envisagées comprennent :

- Tester les approches sur des vidéos plus variées.
- Automatiser la localisation des places de stationnement.
- Renforcer la robustesse face aux variations d'éclairage.
- Comparer les approches CNN et SVM sur un protocole expérimental commun.
- Évaluer les modèles sur des données indépendantes.
- Étudier une solution adaptée à des flux provenant de caméras réelles.

## 11. Auteurs

Projet académique réalisé à l'ENSA Marrakech dans le cadre du module Big Data et Intelligence Artificielle.

- Driouich Khaoula
- Batrah Hakima
- Farah Hiba
- Hssaini Wissal

**Encadrant :** Pr. El Kabtane Hamada

**Année universitaire :** 2026–2027
