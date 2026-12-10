from flask import Flask, render_template, Response, jsonify
import cv2
import numpy as np
import csv
import os
from datetime import datetime
from fonctions import get_places_parking, vide_ou_occupe

app = Flask(__name__)

# ============================================================
# CONFIGURATION
# ============================================================
masque_path = './masque_parking.png'
video_path  = './videos/video_parking.mp4'
csv_path    = './statistiques_parking.csv'

# Variables globales
stats_globales = {
    'places_libres': 0,
    'places_occupees': 0,
    'total_places': 0,
    'pourcentage_occupe': 0,
    'heure': '',
    'notifications': []
}

# ============================================================
# FONCTIONS UTILITAIRES
# ============================================================
def calc_difference(im1, im2):
    return np.abs(np.mean(im1) - np.mean(im2))

def get_couleur_status(pourcentage_occupe):
    if pourcentage_occupe >= 80:
        return (0, 0, 255)
    elif pourcentage_occupe >= 50:
        return (0, 165, 255)
    else:
        return (0, 255, 0)

def sauvegarder_csv(fichier_csv, heure, libres, occupees, pourcentage):
    fichier_existe = os.path.exists(fichier_csv)
    with open(fichier_csv, 'a', newline='') as f:
        writer = csv.writer(f)
        if not fichier_existe:
            writer.writerow(['heure', 'places_libres',
                           'places_occupees', 'pourcentage_occupation'])
        writer.writerow([heure, libres, occupees, pourcentage])

# ============================================================
# GENERATION DU FLUX VIDEO
# ============================================================
def generer_frames():
    global stats_globales

    masque = cv2.imread(masque_path, 0)
    cap    = cv2.VideoCapture(video_path)

    connected_components = cv2.connectedComponentsWithStats(masque, 4, cv2.CV_32S)
    places               = get_places_parking(connected_components)

    places_status      = [None for j in places]
    places_status_prev = [None for j in places]
    differences        = [None for j in places]

    frame_precedente = None
    frame_nmr        = 0
    step             = 30

    while True:
        ret, frame = cap.read()
        if not ret:
            cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            continue

        if frame_nmr % step == 0 and frame_precedente is not None:
            for place_indx, place in enumerate(places):
                x1, y1, w, h = place
                place_crop = frame[y1:y1 + h, x1:x1 + w, :]
                differences[place_indx] = calc_difference(
                    place_crop,
                    frame_precedente[y1:y1 + h, x1:x1 + w, :])

        if frame_nmr % step == 0:
            places_status_prev = places_status.copy()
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

        # Statistiques
        total_places  = len(places_status)
        places_libres = sum(1 for s in places_status if s == True)
        places_occup  = sum(1 for s in places_status if s == False)

        if total_places > 0:
            pourcentage_occupe = round((places_occup / total_places) * 100, 1)
        else:
            pourcentage_occupe = 0

        heure_actuelle = datetime.now().strftime("%d/%m/%Y %H:%M:%S")
        couleur_status = get_couleur_status(pourcentage_occupe)

        # Notifications
        if frame_nmr % step == 0 and None not in places_status_prev:
            for i in range(len(places_status)):
                if places_status_prev[i] == False and places_status[i] == True:
                    notif = "Place {} libérée à {}".format(i+1, heure_actuelle)
                    stats_globales['notifications'].insert(0, notif)
                    if len(stats_globales['notifications']) > 10:
                        stats_globales['notifications'].pop()

        # Mise a jour stats globales
        stats_globales.update({
            'places_libres': places_libres,
            'places_occupees': places_occup,
            'total_places': total_places,
            'pourcentage_occupe': pourcentage_occupe,
            'heure': heure_actuelle
        })

        # Dessin rectangles
        for place_indx, place in enumerate(places):
            place_status = places_status[place_indx]
            x1, y1, w, h = places[place_indx]
            if place_status:
                frame = cv2.rectangle(frame, (x1, y1),
                                      (x1 + w, y1 + h), (0, 255, 0), 2)
            else:
                frame = cv2.rectangle(frame, (x1, y1),
                                      (x1 + w, y1 + h), (0, 0, 255), 2)

        # Infos sur la video
        cv2.rectangle(frame, (0, 0), (700, 130), (0, 0, 0), -1)
        cv2.putText(frame,
                    'Places libres : {} / {}'.format(places_libres, total_places),
                    (10, 35), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
        cv2.putText(frame,
                    'Occupation : {}%'.format(pourcentage_occupe),
                    (10, 75), cv2.FONT_HERSHEY_SIMPLEX, 1, couleur_status, 2)
        cv2.putText(frame,
                    heure_actuelle,
                    (10, 115), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (200, 200, 200), 1)

        if pourcentage_occupe >= 80:
            cv2.rectangle(frame, (0, 0),
                          (frame.shape[1], frame.shape[0]),
                          (0, 0, 255), 8)

        # Sauvegarde CSV
        if frame_nmr % step == 0 and None not in places_status:
            sauvegarder_csv(csv_path, heure_actuelle,
                            places_libres, places_occup, pourcentage_occupe)

        # Encodage frame
        ret, buffer = cv2.imencode('.jpg', frame)
        frame_bytes = buffer.tobytes()
        yield (b'--frame\r\n'
               b'Content-Type: image/jpeg\r\n\r\n' + frame_bytes + b'\r\n')

        frame_nmr += 1

# ============================================================
# ROUTES FLASK
# ============================================================
@app.route('/')
def index():
    return render_template('dashboard.html')

@app.route('/video')
def video():
    return Response(generer_frames(),
                    mimetype='multipart/x-mixed-replace; boundary=frame')

@app.route('/stats')
def stats():
    return jsonify(stats_globales)

# ============================================================
# LANCEMENT
# ============================================================
if __name__ == '__main__':
    print("=" * 50)
    print("  SMART PARKING - DASHBOARD WEB")
    print("  Ouvre ton navigateur sur :")
    print("  http://127.0.0.1:5000")
    print("=" * 50)
    app.run(debug=False, threaded=True)