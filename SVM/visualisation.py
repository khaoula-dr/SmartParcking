import os
import pickle
import numpy as np
import matplotlib.pyplot as plt
from skimage.transform import resize
from skimage.io import imread
from sklearn.svm import SVC
from sklearn.model_selection import train_test_split, learning_curve
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import seaborn as sns

# ============================================================
# CONFIGURATION
# ============================================================
DATASET_DIR = './dataset'
CATEGORIES = ['empty', 'occupied']
IMAGE_SIZE = (15, 15, 3)
MODEL_PATH = './model_parking.p'

# ============================================================
# CHARGEMENT DES IMAGES
# ============================================================
data = []
labels = []

for categorie_indx, categorie in enumerate(CATEGORIES):
    chemin = os.path.join(DATASET_DIR, categorie)
    images = os.listdir(chemin)
    for img_name in images:
        img_path = os.path.join(chemin, img_name)
        img = imread(img_path)
        img_resized = resize(img, IMAGE_SIZE)
        data.append(img_resized.flatten())
        labels.append(categorie_indx)

data = np.array(data)
labels = np.array(labels)

# ============================================================
# DIVISION DU DATASET
# ============================================================
x_train, x_reste, y_train, y_reste = train_test_split(
    data, labels, test_size=0.30,
    shuffle=True, stratify=labels, random_state=42)

x_val, x_test, y_val, y_test = train_test_split(
    x_reste, y_reste, test_size=0.5,
    shuffle=True, stratify=y_reste, random_state=42)

# Chargement du modele
with open(MODEL_PATH, 'rb') as f:
    modele = pickle.load(f)

y_pred_test = modele.predict(x_test)

# ============================================================
# GRAPHE 1 - Distribution du dataset
# ============================================================
plt.figure(figsize=(6, 5))
counts = [np.sum(labels == 0), np.sum(labels == 1)]
plt.bar(CATEGORIES, counts, color=['#2ecc71', '#e74c3c'], width=0.5)
plt.title('Distribution du Dataset', fontsize=14, fontweight='bold')
plt.xlabel('Categorie')
plt.ylabel('Nombre d images')
for i, v in enumerate(counts):
    plt.text(i, v + 20, str(v), ha='center', fontweight='bold')
plt.tight_layout()
plt.savefig('graphe_distribution.png', dpi=150)
plt.show()
print("✅ graphe_distribution.png sauvegarde")

# ============================================================
# GRAPHE 2 - Matrice de confusion
# ============================================================
plt.figure(figsize=(6, 5))
cm = confusion_matrix(y_test, y_pred_test)
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
            xticklabels=CATEGORIES,
            yticklabels=CATEGORIES)
plt.title('Matrice de Confusion', fontsize=14, fontweight='bold')
plt.ylabel('Valeur Reelle')
plt.xlabel('Valeur Predite')
plt.tight_layout()
plt.savefig('graphe_confusion.png', dpi=150)
plt.show()
print("✅ graphe_confusion.png sauvegarde")

# ============================================================
# GRAPHE 3 - Courbe d apprentissage
# ============================================================
print("Generation courbe apprentissage (patience...)...")

train_sizes_manual = [500, 1000, 1500, 2000, 2500, 3000, 3500, 4263]
train_scores_list = []
val_scores_list = []

for size in train_sizes_manual:
    x_t = x_train[:size]
    y_t = y_train[:size]
    
    clf = SVC(kernel='rbf', C=1.0, gamma='scale')
    clf.fit(x_t, y_t)
    
    train_scores_list.append(accuracy_score(y_t, clf.predict(x_t)) * 100)
    val_scores_list.append(accuracy_score(y_val, clf.predict(x_val)) * 100)

plt.figure(figsize=(8, 5))
plt.plot(train_sizes_manual, train_scores_list, 'o-',
         color='#2ecc71', label='Train', linewidth=2)
plt.plot(train_sizes_manual, val_scores_list, 'o--',
         color='#e74c3c', label='Validation', linewidth=2)
plt.title('Courbe d Apprentissage', fontsize=14, fontweight='bold')
plt.xlabel('Nombre d images d entrainement')
plt.ylabel('Precision (%)')
plt.ylim([95, 101])
plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig('graphe_apprentissage.png', dpi=150)
plt.show()
print("✅ graphe_apprentissage.png sauvegarde")

# ============================================================
# GRAPHE 4 - Precision Train / Validation / Test
# ============================================================
plt.figure(figsize=(6, 5))
scores = [
    accuracy_score(y_train, modele.predict(x_train)) * 100,
    accuracy_score(y_val, modele.predict(x_val)) * 100,
    accuracy_score(y_test, y_pred_test) * 100
]
barres = plt.bar(['Train', 'Validation', 'Test'],
                 scores,
                 color=['#3498db', '#f39c12', '#2ecc71'],
                 width=0.5)
plt.title('Precision par Split', fontsize=14, fontweight='bold')
plt.xlabel('Split')
plt.ylabel('Precision (%)')
plt.ylim([95, 101])
for barre, score in zip(barres, scores):
    plt.text(barre.get_x() + barre.get_width() / 2,
             barre.get_height() + 0.1,
             '{}%'.format(round(score, 2)),
             ha='center', fontweight='bold')
plt.tight_layout()
plt.savefig('graphe_precision.png', dpi=150)
plt.show()
print("✅ graphe_precision.png sauvegarde")

print("\n✅ Tous les graphes sont sauvegardes dans le dossier smart-parking !")