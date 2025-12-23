# 🐱🐶 Cat vs Dog Image Classifier

AI-powered image classification app that can distinguish between cats and dogs with **99%+ accuracy** using deep learning.

![Python](https://img.shields.io/badge/Python-3.10-blue)
![TensorFlow](https://img.shields.io/badge/TensorFlow-2.15-orange)
![Flask](https://img.shields.io/badge/Flask-2.0-green)

## ✨ Features

- 🧠 **Transfer Learning** with MobileNetV2 for high accuracy
- 📁 **Drag & Drop** image upload
- 🔗 **URL Input** - classify images from any URL
- 🎨 **Modern Dark UI** with smooth animations
- ⚡ **Real-time** predictions with confidence scores

## 🖼️ Screenshots

*Coming soon*

## 🚀 Quick Start

### 1. Clone the repository
```bash
git clone https://github.com/gargigupta285-cell/cat-dog-classifier.git
cd cat-dog-classifier
```

### 2. Download the trained model
📥 **[Download cat_dog_model.keras](https://drive.google.com/file/d/1M4vp202KvFiXHZyRppza9LdX_o-miJ-Y/view?usp=drive_link)** (31.5 MB)

Place it in the project root folder.

### 3. Install dependencies
```bash
pip install -r requirements.txt
```

### 4. Run the app
```bash
python app.py
```

### 5. Open in browser
Go to: **http://localhost:5000**

## 📁 Project Structure

```
cat-dog-classifier/
├── app.py              # Flask backend server
├── idk2.py             # Model training script
├── requirements.txt    # Python dependencies
├── index.html          # Frontend UI
├── style.css           # Styling
└── cat_dog_model.keras # Trained model (download separately)
```

## 🧠 How It Works

1. **Training**: Uses MobileNetV2 (pre-trained on ImageNet) with transfer learning
2. **Data Augmentation**: Random flips, rotations, and zooms for better generalization
3. **Fine-tuning**: Two-phase training for optimal accuracy
4. **Inference**: Preprocesses images to 150x150 and runs through the model

## 🛠️ Tech Stack

- **Backend**: Flask, TensorFlow, Keras
- **Frontend**: HTML, CSS, JavaScript
- **Model**: MobileNetV2 + Custom Dense layers
- **Training Data**: 1000 cat/dog images

## 📊 Model Performance

| Metric | Value |
|--------|-------|
| Training Accuracy | 99.62% |
| Validation Accuracy | ~100% |
| Model Size | 31.5 MB |

## 🤝 Contributing

Feel free to open issues or submit pull requests!

## 📄 License

This project is open source and available under the MIT License.

---

Made with ❤️ using TensorFlow and Flask
