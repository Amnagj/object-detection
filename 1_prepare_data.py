import os
import pymongo
from PIL import Image
import io
import base64

# Configuration MongoDB
client = pymongo.MongoClient("mongodb://localhost:27017/")
db = client["object_detection"]
collection = db["images"]

# Effacer les données existantes
collection.delete_many({})

# Chemin du dossier images
images_folder = "images"

def image_to_base64(image_path):
    """Convertir une image en base64 pour MongoDB"""
    with open(image_path, "rb") as img_file:
        return base64.b64encode(img_file.read()).decode('utf-8')

def prepare_and_store_images():
    """Parcourir les dossiers et stocker les images dans MongoDB"""
    total_images = 0
    
    for category in os.listdir(images_folder):
        category_path = os.path.join(images_folder, category)
        
        if not os.path.isdir(category_path):
            continue
        
        print(f"\n📁 Traitement de la catégorie: {category}")
        count = 0
        
        for image_name in os.listdir(category_path):
            image_path = os.path.join(category_path, image_name)
            
            # Vérifier si c'est une image
            if image_name.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp', '.gif')):
                try:
                    # Convertir l'image en base64
                    img_base64 = image_to_base64(image_path)
                    
                    # Créer le document
                    document = {
                        "category": category,
                        "image_name": image_name,
                        "image_path": image_path,
                        "image_data": img_base64
                    }
                    
                    # Insérer dans MongoDB
                    collection.insert_one(document)
                    count += 1
                    total_images += 1
                    
                except Exception as e:
                    print(f"❌ Erreur avec {image_name}: {e}")
        
        print(f"✅ {count} images ajoutées pour {category}")
    
    print(f"\n🎉 Total: {total_images} images stockées dans MongoDB")
    
    # Afficher les statistiques
    print("\n📊 Statistiques par catégorie:")
    for category in collection.distinct("category"):
        count = collection.count_documents({"category": category})
        print(f"  - {category}: {count} images")

if __name__ == "__main__":
    print("🚀 Démarrage de la préparation des données...\n")
    prepare_and_store_images()
    print("\n✅ Préparation terminée!")