import pymongo
import numpy as np
from PIL import Image
import base64
import io
from tensorflow import keras
from tensorflow.keras import layers
from sklearn.model_selection import train_test_split
import json

# Configuration MongoDB
client = pymongo.MongoClient("mongodb://localhost:27017/")
db = client["object_detection"]
collection = db["images"]

# Paramètres
IMG_SIZE = 128
BATCH_SIZE = 32
EPOCHS = 20

def load_data_from_mongodb():
    """Charger les données depuis MongoDB"""
    print("📥 Chargement des données depuis MongoDB...")
    
    images = []
    labels = []
    categories = []
    
    for document in collection.find():
        # Décoder l'image base64
        img_data = base64.b64decode(document["image_data"])
        img = Image.open(io.BytesIO(img_data))
        
        # Redimensionner et convertir en RGB
        img = img.convert('RGB')
        img = img.resize((IMG_SIZE, IMG_SIZE))
        img_array = np.array(img) / 255.0  # Normalisation
        
        images.append(img_array)
        
        category = document["category"]
        if category not in categories:
            categories.append(category)
        
        labels.append(categories.index(category))
    
    print(f"✅ {len(images)} images chargées")
    print(f"📋 Catégories: {categories}")
    
    return np.array(images), np.array(labels), categories

def create_model(num_classes):
    """Créer un modèle CNN simple"""
    model = keras.Sequential([
        layers.Input(shape=(IMG_SIZE, IMG_SIZE, 3)),
        
        # Premier bloc convolutionnel
        layers.Conv2D(32, (3, 3), activation='relu'),
        layers.MaxPooling2D((2, 2)),
        
        # Deuxième bloc convolutionnel
        layers.Conv2D(64, (3, 3), activation='relu'),
        layers.MaxPooling2D((2, 2)),
        
        # Troisième bloc convolutionnel
        layers.Conv2D(128, (3, 3), activation='relu'),
        layers.MaxPooling2D((2, 2)),
        
        # Couches denses
        layers.Flatten(),
        layers.Dropout(0.5),
        layers.Dense(128, activation='relu'),
        layers.Dropout(0.3),
        layers.Dense(num_classes, activation='softmax')
    ])
    
    model.compile(
        optimizer='adam',
        loss='sparse_categorical_crossentropy',
        metrics=['accuracy']
    )
    
    return model

def train_model():
    """Entraîner le modèle"""
    # Charger les données
    X, y, categories = load_data_from_mongodb()
    
    # Diviser en train/test
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )
    
    print(f"\n📊 Données d'entraînement: {len(X_train)}")
    print(f"📊 Données de test: {len(X_test)}")
    
    # Créer le modèle
    num_classes = len(categories)
    model = create_model(num_classes)
    
    print("\n🏗️ Architecture du modèle:")
    model.summary()
    
    # Entraîner
    print(f"\n🚀 Début de l'entraînement ({EPOCHS} epochs)...\n")
    
    history = model.fit(
        X_train, y_train,
        batch_size=BATCH_SIZE,
        epochs=EPOCHS,
        validation_data=(X_test, y_test),
        verbose=1
    )
    
    # Évaluer
    print("\n📈 Évaluation finale:")
    test_loss, test_acc = model.evaluate(X_test, y_test, verbose=0)
    print(f"Précision sur test: {test_acc*100:.2f}%")
    
    # Sauvegarder le modèle
    model.save("object_detection_model.h5")
    print("\n💾 Modèle sauvegardé: object_detection_model.h5")
    
    # Sauvegarder les catégories
    with open("categories.json", "w") as f:
        json.dump(categories, f)
    print("💾 Catégories sauvegardées: categories.json")
    
    return model, categories, history

if __name__ == "__main__":
    print("🚀 Démarrage de l'entraînement du modèle...\n")
    model, categories, history = train_model()
    print("\n✅ Entraînement terminé avec succès!")