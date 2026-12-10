import pickle
from skimage.transform import resize
import numpy as np
import cv2

VIDE = True
OCCUPE = False

MODEL = pickle.load(open("model_parking.p", "rb"))

def vide_ou_occupe(place_bgr):
    flat_data = []
    img_resized = resize(place_bgr, (15, 15, 3))
    flat_data.append(img_resized.flatten())
    flat_data = np.array(flat_data)
    resultat = MODEL.predict(flat_data)
    if resultat == 0:
        return VIDE
    else:
        return OCCUPE

def get_places_parking(connected_components):
    (totalLabels, label_ids, values, centroid) = connected_components
    places = []
    for i in range(1, totalLabels):
        x1 = int(values[i, cv2.CC_STAT_LEFT])
        y1 = int(values[i, cv2.CC_STAT_TOP])
        w = int(values[i, cv2.CC_STAT_WIDTH])
        h = int(values[i, cv2.CC_STAT_HEIGHT])
        places.append([x1, y1, w, h])
    return places