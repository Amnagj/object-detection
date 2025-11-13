import cv2
import numpy as np
from tensorflow import keras
import json
from collections import deque

# Paramètres
IMG_SIZE = 128
CONFIDENCE_THRESHOLD = 0.7  # Seuil de confiance minimum

def load_model_and_categories():
    """Charger le modèle et les catégories"""
    print("📥 Chargement du modèle...")
    
    # Essayer de charger le meilleur modèle d'abord
    try:
        model = keras.models.load_model("best_model.h5")
        print("✅ Meilleur modèle chargé (best_model.h5)")
    except:
        try:
            model = keras.models.load_model("object_detection_model.keras")
            print("✅ Modèle chargé (object_detection_model.keras)")
        except:
            model = keras.models.load_model("object_detection_model.h5")
            print("✅ Modèle chargé (object_detection_model.h5)")
    
    print("📥 Chargement des catégories...")
    with open("categories.json", "r") as f:
        categories = json.load(f)
    
    print(f"✅ Modèle chargé avec {len(categories)} catégories")
    return model, categories

def preprocess_frame(frame):
    """Prétraiter une image pour le modèle"""
    img_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    img_resized = cv2.resize(img_rgb, (IMG_SIZE, IMG_SIZE))
    img_normalized = img_resized / 255.0
    img_batch = np.expand_dims(img_normalized, axis=0)
    return img_batch

def detect_object_region(frame):
    """Détecter la région de l'objet en utilisant la détection de contours"""
    # Convertir en niveaux de gris
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    
    # Appliquer un flou pour réduire le bruit
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    
    # Détection de contours avec Canny
    edges = cv2.Canny(blurred, 50, 150)
    
    # Dilater pour connecter les contours
    kernel = np.ones((5, 5), np.uint8)
    dilated = cv2.dilate(edges, kernel, iterations=2)
    
    # Trouver les contours
    contours, _ = cv2.findContours(dilated, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    if not contours:
        return None
    
    # Trouver le plus grand contour (supposé être l'objet principal)
    largest_contour = max(contours, key=cv2.contourArea)
    
    # Obtenir le rectangle englobant
    x, y, w, h = cv2.boundingRect(largest_contour)
    
    # Filtrer les contours trop petits ou trop grands
    frame_area = frame.shape[0] * frame.shape[1]
    contour_area = w * h
    
    if contour_area < frame_area * 0.05 or contour_area > frame_area * 0.95:
        return None
    
    return (x, y, w, h)

class PredictionSmoother:
    """Lisser les prédictions pour éviter les scintillements"""
    def __init__(self, buffer_size=5):
        self.buffer_size = buffer_size
        self.predictions = deque(maxlen=buffer_size)
    
    def add_prediction(self, category, confidence):
        self.predictions.append((category, confidence))
    
    def get_smoothed_prediction(self):
        if not self.predictions:
            return None, 0.0
        
        # Compter les occurrences de chaque catégorie
        category_counts = {}
        category_confidences = {}
        
        for cat, conf in self.predictions:
            if cat not in category_counts:
                category_counts[cat] = 0
                category_confidences[cat] = []
            category_counts[cat] += 1
            category_confidences[cat].append(conf)
        
        # Trouver la catégorie la plus fréquente
        most_common = max(category_counts, key=category_counts.get)
        avg_confidence = np.mean(category_confidences[most_common])
        
        return most_common, avg_confidence

def detect_object():
    """Démarrer la détection d'objets en temps réel"""
    model, categories = load_model_and_categories()
    
    print("\n📹 Ouverture de la caméra...")
    cap = cv2.VideoCapture(0)
    
    if not cap.isOpened():
        print("❌ Erreur: Impossible d'ouvrir la caméra")
        return
    
    # Augmenter la résolution de la caméra
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
    
    print("✅ Caméra ouverte avec succès!")
    print("\n🎯 Instructions:")
    print("  - Montrez un objet devant la caméra")
    print("  - L'objet sera détecté automatiquement")
    print("  - Appuyez sur 'q' pour quitter")
    print("  - Appuyez sur 's' pour prendre une capture")
    print("  - Appuyez sur 'd' pour activer/désactiver la détection de contours\n")
    
    frame_count = 0
    smoother = PredictionSmoother(buffer_size=5)
    show_detection = True
    
    while True:
        ret, frame = cap.read()
        
        if not ret:
            print("❌ Erreur de lecture de la caméra")
            break
        
        h, w = frame.shape[:2]
        detection_box = None
        prediction_text = "Aucun objet détecté"
        confidence = 0.0
        box_color = (0, 0, 255)  # Rouge par défaut
        
        # Détecter la région de l'objet
        if show_detection:
            detection_box = detect_object_region(frame)
        
        # Prédire toutes les 3 frames pour optimiser
        if frame_count % 3 == 0:
            if detection_box:
                x, y, w_box, h_box = detection_box
                
                # Extraire la région détectée avec une marge
                margin = 20
                x1 = max(0, x - margin)
                y1 = max(0, y - margin)
                x2 = min(w, x + w_box + margin)
                y2 = min(h, y + h_box + margin)
                
                roi = frame[y1:y2, x1:x2]
                
                if roi.size > 0:
                    # Prétraiter et prédire
                    processed_frame = preprocess_frame(roi)
                    predictions = model.predict(processed_frame, verbose=0)
                    
                    predicted_class = np.argmax(predictions[0])
                    raw_confidence = predictions[0][predicted_class] * 100
                    
                    # Ajouter à l'historique pour lisser
                    smoother.add_prediction(categories[predicted_class], raw_confidence)
            else:
                # Prédire sur toute l'image si pas de détection
                processed_frame = preprocess_frame(frame)
                predictions = model.predict(processed_frame, verbose=0)
                
                predicted_class = np.argmax(predictions[0])
                raw_confidence = predictions[0][predicted_class] * 100
                
                smoother.add_prediction(categories[predicted_class], raw_confidence)
        
        # Obtenir la prédiction lissée
        smoothed_category, confidence = smoother.get_smoothed_prediction()
        
        if smoothed_category and confidence >= CONFIDENCE_THRESHOLD * 100:
            prediction_text = smoothed_category
            box_color = (0, 255, 0)  # Vert pour bonne détection
        
        frame_count += 1
        
        # Dessiner le rectangle autour de l'objet détecté
        if detection_box and show_detection:
            x, y, w_box, h_box = detection_box
            cv2.rectangle(frame, (x, y), (x + w_box, y + h_box), box_color, 3)
            
            # Ajouter un label au-dessus du rectangle
            if confidence >= CONFIDENCE_THRESHOLD * 100:
                label = f"{prediction_text} {confidence:.1f}%"
                label_size = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.7, 2)[0]
                
                # Fond pour le label
                cv2.rectangle(frame, 
                            (x, y - label_size[1] - 10), 
                            (x + label_size[0] + 10, y), 
                            box_color, -1)
                
                cv2.putText(frame, label, (x + 5, y - 5),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        
        # Afficher les informations générales en haut
        info_bg_height = 80
        overlay = frame.copy()
        cv2.rectangle(overlay, (0, 0), (w, info_bg_height), (0, 0, 0), -1)
        cv2.addWeighted(overlay, 0.6, frame, 0.4, 0, frame)
        
        # Texte de prédiction principal
        main_text = f"Objet: {prediction_text}"
        cv2.putText(frame, main_text, (20, 35),
                   cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
        
        # Confiance
        conf_color = (0, 255, 0) if confidence >= CONFIDENCE_THRESHOLD * 100 else (0, 165, 255)
        conf_text = f"Confiance: {confidence:.1f}%"
        cv2.putText(frame, conf_text, (20, 65),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, conf_color, 2)
        
        # Instructions en bas
        instructions = "Q: Quitter | S: Capture | D: Detection ON/OFF"
        cv2.putText(frame, instructions, (20, h - 20),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        
        # Afficher
        cv2.imshow('Detection d\'objets - Amelioree', frame)
        
        # Gestion des touches
        key = cv2.waitKey(1) & 0xFF
        
        if key == ord('q'):
            print("\n👋 Fermeture...")
            break
        elif key == ord('s'):
            filename = f"capture_{prediction_text}_{frame_count}.jpg"
            cv2.imwrite(filename, frame)
            print(f"📸 Capture sauvegardée: {filename}")
        elif key == ord('d'):
            show_detection = not show_detection
            status = "activée" if show_detection else "désactivée"
            print(f"🔍 Détection de contours {status}")
    
    cap.release()
    cv2.destroyAllWindows()
    print("✅ Caméra fermée")

if __name__ == "__main__":
    print("🚀 Démarrage de la détection d'objets améliorée...\n")
    try:
        detect_object()
    except FileNotFoundError:
        print("\n❌ Erreur: Modèle non trouvé!")
        print("📝 Veuillez d'abord exécuter:")
        print("   1. python 1_prepare_data.py")
        print("   2. python 2_train_model.py")
    except Exception as e:
        print(f"\n❌ Erreur: {e}")