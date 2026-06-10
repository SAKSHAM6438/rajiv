# 🔍 DeepFake Detection System

> **Rajiv Intra-Bhawan Hackathon 2026** · Domain: Cybersecurity + AI

A real-time deepfake detection system powered by **EfficientNet-B4**, capable of analysing
both images and videos with face-level attention, Grad-CAM heatmaps, and frame-by-frame
forensic timelines — all served through a sleek Streamlit dashboard.

---

## 🎯 Problem Statement

Manipulated media (face-swaps, AI-generated faces, GAN synthesis) is becoming
increasingly indistinguishable from authentic content. This system provides an
automated, explainable forensic tool to flag such content.

---

## ✨ Features

| Feature | Details |
|---------|---------|
| **Model** | EfficientNet-B4 pretrained on ImageNet, fine-tuned for binary classification |
| **Face Detection** | OpenCV Haar Cascade — crops and analyses each detected face |
| **Grad-CAM** | Visual attention heatmap showing *where* the model looks |
| **Video Analysis** | Frame-by-frame sampling with timeline chart and verdict strip |
| **Confidence Gauge** | Plotly gauge showing fake probability |
| **Adjustable Threshold** | Slider-controlled detection sensitivity |
| **Explainability** | Forensic interpretation text per prediction |

---

## 🗂️ Project Structure

```
deepfake-detector/
├── app.py                          # Streamlit web app (main entry point)
├── train.py                        # Fine-tuning pipeline
├── evaluate.py                     # Metrics, ROC, confusion matrix
├── requirements.txt
├── DeepFake_Detection_System.ipynb # Full notebook walkthrough ← YOU ARE HERE
├── models/
│   └── detector.py                 # EfficientNet-B4 model + inference helpers
├── utils/
│   └── visualize.py                # GradCAM, charts, frame grid
├── checkpoints/                    # Saved model weights (after training)
└── reports/                        # Evaluation plots
```

---

## ⚙️ Setup

```bash
# Clone the repo
git clone https://github.com/<your-username>/deepfake-detector.git
cd deepfake-detector

# Install dependencies
pip install -r requirements.txt

# Launch the app (no training required — uses pretrained ImageNet backbone)
streamlit run app.py
```

---

## 🏋️ Training

Prepare your dataset in this layout:
```
data/
  train/
    real/   ← authentic face images
    fake/   ← deepfake / manipulated images
  val/
    real/
    fake/
```

Then run:
```bash
python train.py --data_dir data/ --epochs 20 --batch_size 32 --lr 2e-4
```

Best checkpoint saved to `checkpoints/best_model.pt`.

### Recommended Datasets

| Dataset | Size | Link |
|---------|------|------|
| 140k Real & Fake Faces | ~2.5 GB | [Kaggle](https://www.kaggle.com/datasets/xhlulu/140k-real-and-fake-faces) |
| Celeb-DF | ~2.1 GB | [GitHub](https://github.com/yuezunli/celeb-deepfakeforensics) |
| FaceForensics++ | Large | [GitHub](https://github.com/ondyari/FaceForensics) |

---

## 📊 Evaluation

```bash
python evaluate.py --data_dir data/val/ --weights checkpoints/best_model.pt
```

Generates:
- `reports/confusion_matrix.png`
- `reports/roc_curve.png`
- `reports/score_distribution.png`
- `reports/eval_summary.txt`

---

## 🖥️ Streamlit App — Screenshots

### Image Mode
- Upload any face image
- Detects faces via Haar Cascade
- Outputs **REAL / FAKE** verdict with confidence
- Shows annotated image + probability gauge

### Video Mode
- Upload MP4/AVI/MOV
- Samples frames at configurable FPS
- Interactive timeline chart (Plotly)
- Frame grid showing sample verdicts
- Overall forensic interpretation

---

## 🧪 Tech Stack

| Component | Library |
|-----------|---------|
| Deep Learning | PyTorch + timm |
| Backbone | EfficientNet-B4 |
| Face Detection | OpenCV Haar Cascade |
| Explainability | Grad-CAM (hook-based) |
| Web App | Streamlit |
| Charts | Plotly |
| Metrics | scikit-learn |

---

## 📓 Notebook

Open `DeepFake_Detection_System.ipynb` for a full walkthrough:
1. Model architecture
2. Dataset prep & augmentation
3. Training loop
4. Evaluation (ROC, AUC, confusion matrix)
5. Single image inference
6. Video frame-by-frame analysis
7. Grad-CAM visualisation
8. Threshold sensitivity analysis

---

*Built for Rajiv Intra-Bhawan Hackathon 2026 · IIT Roorkee*
