import os
import pickle
import numpy as np
from skimage.transform import resize
from skimage.io import imread
from sklearn.svm import SVC
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

# ============================================================
# CONFIGURATION
# ============================================================
DATASET_DIR = './dataset'
CATEGORIES = ['empty', 'occupied']
IMAGE_SIZE = (15, 15, 3)
MODEL_PATH = './model_parking.p'

TRAIN_SIZE = 0.70   # 70% entrainement
VAL_SIZE   = 0.15   # 15% validation
TEST_SIZE  = 0.15   # 15% test

# ============================================================
# CHARGEMENT DES IMAGES
# ============================================================
print("=" * 50)
print("  SMART PARKING - ENTRAINEMENT DU MODELE SVM")
print("=" * 50)
print("\n[1] Chargement des images...")

data = []
labels = []

for categorie_indx, categorie in enumerate(CATEGORIES):
    chemin = os.path.join(DATASET_DIR, categorie)
    images = os.listdir(chemin)
    print("    - {} : {} images".format(categorie, len(images)))
    for img_name in images:
        img_path = os.path.join(chemin, img_name)
        img = imread(img_path)
        img_resized = resize(img, IMAGE_SIZE)
        data.append(img_resized.flatten())
        labels.append(categorie_indx)

data = np.array(data)
labels = np.array(labels)
print("    Total : {} images chargees".format(len(data)))

# ============================================================
# DIVISION DU DATASET (Train / Validation / Test)
# ============================================================
print("\n[2] Division du dataset...")

# Etape 1 : Train (70%) + Reste (30%)
x_train, x_reste, y_train, y_reste = train_test_split(
    data, labels,
    test_size=(VAL_SIZE + TEST_SIZE),
    shuffle=True,
    stratify=labels,
    random_state=42
)

# Etape 2 : Validation (15%) + Test (15%)
x_val, x_test, y_val, y_test = train_test_split(
    x_reste, y_reste,
    test_size=0.5,
    shuffle=True,
    stratify=y_reste,
    random_state=42
)

print("    - Train      : {} images (70%)".format(len(x_train)))
print("    - Validation : {} images (15%)".format(len(x_val)))
print("    - Test       : {} images (15%)".format(len(x_test)))

# ============================================================
# ENTRAINEMENT DU MODELE SVM
# ============================================================
print("\n[3] Entrainement du modele SVM...")
modele = SVC(kernel='rbf', C=1.0, gamma='scale')
modele.fit(x_train, y_train)
print("    Entrainement termine !")

# ============================================================
# EVALUATION SUR VALIDATION
# ============================================================
print("\n[4] Evaluation sur Validation...")
y_pred_val = modele.predict(x_val)
score_val = accuracy_score(y_val, y_pred_val)
print("    Precision Validation : {}%".format(round(score_val * 100, 2)))

# ============================================================
# EVALUATION FINALE SUR TEST
# ============================================================
print("\n[5] Evaluation finale sur Test...")
y_pred_test = modele.predict(x_test)
score_test = accuracy_score(y_test, y_pred_test)
print("    Precision Test : {}%".format(round(score_test * 100, 2)))

print("\n    Rapport de classification :")
print(classification_report(y_test, y_pred_test,
      target_names=CATEGORIES))

print("    Matrice de confusion :")
print(confusion_matrix(y_test, y_pred_test))

# ============================================================
# SAUVEGARDE DU MODELE
# ============================================================
print("\n[6] Sauvegarde du modele...")
with open(MODEL_PATH, 'wb') as f:
    pickle.dump(modele, f)
print("    Modele sauvegarde -> {}".format(MODEL_PATH))

print("\n" + "=" * 50)
print("  ENTRAINEMENT TERMINE AVEC SUCCES !")
print("=" * 50)