from flask import Flask, render_template, request, jsonify
import tensorflow as tf
from tensorflow import keras
import numpy as np
from PIL import Image
import io
import base64
import os
import requests

app = Flask(__name__)

# Configuration
MODEL_PATH = "cat_dog_model.keras"
IMG_SIZE = (150, 150)
CLASS_NAMES = ["cat", "dog"]  # Must match alphabetical order of training folders

# Load model
model = None

def load_model():
    global model
    if os.path.exists(MODEL_PATH):
        model = keras.models.load_model(MODEL_PATH)
        print(f"✓ Model loaded from {MODEL_PATH}")
    else:
        print(f"⚠ Model not found at {MODEL_PATH}")

def preprocess_image(image_bytes):
    """Preprocess image for prediction"""
    img = Image.open(io.BytesIO(image_bytes))
    img = img.convert("RGB")
    img = img.resize(IMG_SIZE)
    # Don't normalize here - the model has a Rescaling layer built-in
    img_array = np.array(img, dtype=np.float32)
    img_array = np.expand_dims(img_array, axis=0)  # Add batch dimension
    return img_array

def make_prediction(image_bytes):
    """Common prediction logic"""
    img_array = preprocess_image(image_bytes)
    predictions = model.predict(img_array, verbose=0)
    predicted_index = np.argmax(predictions[0])
    confidence = float(predictions[0][predicted_index])
    predicted_class = CLASS_NAMES[predicted_index]
    img_base64 = base64.b64encode(image_bytes).decode("utf-8")
    return {
        "success": True,
        "prediction": predicted_class,
        "confidence": round(confidence * 100, 2),
        "image": f"data:image/jpeg;base64,{img_base64}"
    }

@app.route("/")
def index():
    return render_template("index.html")

@app.route("/predict", methods=["POST"])
def predict():
    if model is None:
        return jsonify({"error": "Model not loaded"}), 500
    
    if "file" not in request.files:
        return jsonify({"error": "No file uploaded"}), 400
    
    file = request.files["file"]
    if file.filename == "":
        return jsonify({"error": "No file selected"}), 400
    
    try:
        image_bytes = file.read()
        result = make_prediction(image_bytes)
        return jsonify(result)
    except Exception as e:
        return jsonify({"error": str(e)}), 500

@app.route("/predict-url", methods=["POST"])
def predict_url():
    """Classify image from URL"""
    if model is None:
        return jsonify({"error": "Model not loaded"}), 500
    
    data = request.get_json()
    if not data or "url" not in data:
        return jsonify({"error": "No URL provided"}), 400
    
    url = data["url"]
    
    try:
        # Download image from URL
        headers = {"User-Agent": "Mozilla/5.0"}
        response = requests.get(url, headers=headers, timeout=10)
        response.raise_for_status()
        
        image_bytes = response.content
        result = make_prediction(image_bytes)
        return jsonify(result)
    except requests.RequestException as e:
        return jsonify({"error": f"Failed to download image: {str(e)}"}), 400
    except Exception as e:
        return jsonify({"error": str(e)}), 500

if __name__ == "__main__":
    load_model()
    print("\n🚀 Starting server at http://localhost:5000")
    app.run(debug=True, host="0.0.0.0", port=5000)
