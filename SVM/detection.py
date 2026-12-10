import cv2
import numpy as np
import csv
import os
from datetime import datetime
from fonctions import get_places_parking, vide_ou_occupe

# ============================================================
# FONCTIONS UTILITAIRES
# ============================================================
def calc_difference(im1, im2):
    return np.abs(np.mean(im1) - np.mean(im2))

def get_couleur_status(pourcentage_occupe):
    if pourcentage_occupe >= 80:
        return (0, 0, 255)      # Rouge  → parking presque plein
    elif pourcentage_occupe >= 50:
        return (0, 165, 255)    # Orange → parking moyennement plein
    else:
        return (0, 255, 0)      # Vert   → parking disponible

def sauvegarder_csv(fichier_csv, heure, libres, occupees, pourcentage):
    fichier_existe = os.path.exists(fichier_csv)
    with open(fichier_csv, 'a', newline='') as f:
        writer = csv.writer(f)
        if not fichier_existe:
            writer.writerow(['heure', 'places_libres',
                           'places_occupees', 'pourcentage_occupation'])
        writer.writerow([heure, libres, occupees, pourcentage])

# ============================================================
# CONFIGURATION
# ============================================================
masque_path = './masque_parking.png'
video_path  = './videos/video_parking.mp4'
csv_path    = './statistiques_parking.csv'

# ============================================================
# INITIALISATION
# ============================================================
masque = cv2.imread(masque_path, 0)
cap    = cv2.VideoCapture(video_path)

connected_components = cv2.connectedComponentsWithStats(masque, 4, cv2.CV_32S)
places               = get_places_parking(connected_components)

places_status = [None for j in places]
differences   = [None for j in places]

frame_precedente = None
frame_nmr        = 0
ret              = True
step             = 30

print("=" * 50)
print("  SMART PARKING - DETECTION EN TEMPS REEL")
print("=" * 50)

# ============================================================
# BOUCLE PRINCIPALE
# ============================================================
while ret:
    ret, frame = cap.read()

    if not ret:
        break

    # Calcul des differences entre frames
    if frame_nmr % step == 0 and frame_precedente is not None:
        for place_indx, place in enumerate(places):
            x1, y1, w, h = place
            place_crop = frame[y1:y1 + h, x1:x1 + w, :]
            differences[place_indx] = calc_difference(
                place_crop,
                frame_precedente[y1:y1 + h, x1:x1 + w, :])

    # Classification des places
    if frame_nmr % step == 0:
        if frame_precedente is None:
            arr_ = range(len(places))
        else:
            arr_ = [j for j in np.argsort(differences)
                    if differences[j] / np.amax(differences) > 0.4]
        for place_indx in arr_:
            place = places[place_indx]
            x1, y1, w, h = place
            place_crop   = frame[y1:y1 + h, x1:x1 + w, :]
            place_status = vide_ou_occupe(place_crop)
            places_status[place_indx] = place_status

    if frame_nmr % step == 0:
        frame_precedente = frame.copy()

    # ============================================================
    # CALCUL DES STATISTIQUES
    # ============================================================
    total_places   = len(places_status)
    places_libres  = sum(1 for s in places_status if s == True)
    places_occup   = sum(1 for s in places_status if s == False)

    if total_places > 0:
        pourcentage_occupe = round((places_occup / total_places) * 100, 1)
        pourcentage_libre  = round((places_libres / total_places) * 100, 1)
    else:
        pourcentage_occupe = 0
        pourcentage_libre  = 0

    # Couleur selon occupation
    couleur_status = get_couleur_status(pourcentage_occupe)

    # ============================================================
    # DESSIN DES RECTANGLES SUR LES PLACES
    # ============================================================
    for place_indx, place in enumerate(places):
        place_status = places_status[place_indx]
        x1, y1, w, h = places[place_indx]
        if place_status:
            frame = cv2.rectangle(frame, (x1, y1),
                                  (x1 + w, y1 + h), (0, 255, 0), 2)
        else:
            frame = cv2.rectangle(frame, (x1, y1),
                                  (x1 + w, y1 + h), (0, 0, 255), 2)

    # ============================================================
    # AFFICHAGE DES INFORMATIONS
    # ============================================================
    heure_actuelle = datetime.now().strftime("%d/%m/%Y %H:%M:%S")

    # Fond noir pour les infos
    cv2.rectangle(frame, (0, 0), (700, 130), (0, 0, 0), -1)

    # Ligne 1 - Places disponibles
    cv2.putText(frame,
                'Places libres : {} / {}'.format(places_libres, total_places),
                (10, 35), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)

    # Ligne 2 - Pourcentage avec couleur
    cv2.putText(frame,
                'Occupation : {}%'.format(pourcentage_occupe),
                (10, 75), cv2.FONT_HERSHEY_SIMPLEX, 1, couleur_status, 2)

    # Ligne 3 - Timestamp
    cv2.putText(frame,
                heure_actuelle,
                (10, 115), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (200, 200, 200), 1)

    # Bordure rouge clignotante si parking plein à 80%
    if pourcentage_occupe >= 80:
        cv2.rectangle(frame, (0, 0),
                      (frame.shape[1], frame.shape[0]),
                      (0, 0, 255), 8)

    # ============================================================
    # SAUVEGARDE CSV (toutes les 30 frames)
    # ============================================================
    if frame_nmr % step == 0 and None not in places_status:
        sauvegarder_csv(csv_path, heure_actuelle,
                        places_libres, places_occup, pourcentage_occupe)

    # Affichage
    cv2.namedWindow('Smart Parking', cv2.WINDOW_NORMAL)
    cv2.imshow('Smart Parking', frame)

    if cv2.waitKey(25) & 0xFF == ord('q'):
        break

    frame_nmr += 1

cap.release()
cv2.destroyAllWindows()
print("\n✅ Detection terminee !")
print("✅ Statistiques sauvegardees dans : {}".format(csv_path))