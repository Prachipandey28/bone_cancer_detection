<div align="center">

# 🦴 OsteoScan — AI-Powered Bone Cancer Detection System

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.10+-blue?style=for-the-badge&logo=python"/>
  <img src="https://img.shields.io/badge/Flask-Web%20Framework-black?style=for-the-badge&logo=flask"/>
  <img src="https://img.shields.io/badge/YOLOv8-Deep%20Learning-red?style=for-the-badge"/>
  <img src="https://img.shields.io/badge/AI-Healthcare-green?style=for-the-badge"/>
  <img src="https://img.shields.io/badge/Open%20Source-Project-orange?style=for-the-badge"/>
</p>

### 🧠 Intelligent Bone Cancer Detection using Deep Learning & Medical Imaging

Built with **YOLOv8**, **Flask**, and **AI-powered Medical Imaging** to assist in bone cancer prediction from X-ray scans.

</div>

---

## 📌 Overview

**OsteoScan** is an AI-powered healthcare application designed to analyze bone X-ray images and classify them into:

- ✅ Cancer Detected
- ✅ Normal Bone Condition

The system leverages a custom-trained **YOLOv8 Deep Learning Model** integrated with a **Flask-based web application** for real-time prediction and visualization.

This project demonstrates the practical application of Artificial Intelligence in healthcare diagnostics, enabling intelligent medical image analysis with confidence scoring and user-friendly interaction.

---

## ✨ Key Features

### 🔬 AI-Based Medical Imaging
- Detects bone cancer patterns from X-ray scans
- Uses trained YOLOv8 model (`best.pt`)
- Provides prediction confidence percentage
- Fast and lightweight inference pipeline

### 🌐 Full Stack Web Application
- Flask backend server
- Interactive frontend UI
- Real-time image upload & prediction

### 📷 Smart Image Processing

Supported image formats:

- JPG
- JPEG
- PNG
- BMP
- WEBP

### 📊 Prediction Analytics

The application displays:

- Prediction Label
- Confidence Score
- Class Probabilities
- Uploaded Image Preview

### ⚡ Optimized Workflow
- Automatic upload handling
- Runtime upload directory creation
- Lightweight REST API pipeline

### 🛡️ Health Monitoring
- `/health` endpoint checks server & model status

---

## 🏗️ System Architecture

<img width="274" height="401" alt="Screenshot 2026-05-25 at 6 25 30 PM" src="https://github.com/user-attachments/assets/2ca86a57-9dbb-4c78-8678-831796a2e2d7" />

---

## 🔄 Application Workflow

<img width="550" height="600" alt="mermaid-diagram" src="https://github.com/user-attachments/assets/6f292791-d4a9-4582-b63e-28c5d2b6fe74" />

---

## 🧠 AI Model Workflow

<img width="3458" height="130" alt="mermaid-diagram (1)" src="https://github.com/user-attachments/assets/6c3f1a29-3316-439f-b5fc-66048be875b7" />

---

## ⚙️ Technology Stack

| Technology | Purpose |
|---|---|
| Python | Core Programming |
| Flask | Backend Framework |
| YOLOv8 | Deep Learning Model |
| HTML / CSS / JavaScript | Frontend UI |
| Pillow | Image Processing |
| Ultralytics | YOLOv8 Implementation |

---

## 🚀 Installation Guide

### 1️⃣ Clone Repository

```bash
git clone https://github.com/Prachipandey28/bone_cancer_detection.git
cd bone_cancer_detection
```

### 2️⃣ Create Virtual Environment & Install Dependencies

```bash
python3 -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install --upgrade pip
pip install -r requirements.txt
```

### 3️⃣ Configure Environment Variables (Optional)

```bash
cp .env.example .env
```

Edit `.env` to set `SECRET_KEY` and optionally `GEMINI_API_KEY` (without a key, clinical insights and chatbot run in simulation fallback mode).

### 4️⃣ Add Model Weights

Ensure your trained model is inside:

```
weights/best.pt
```

### 5️⃣ Run Application

```bash
python app.py
```

Server will start at: **http://127.0.0.1:8080**

### Production / Live Deployment

This repo includes `Procfile`, `render.yaml`, `Dockerfile`, and `.python-version` ready for live hosting (Render, Railway, Fly.io, Cloud Run, etc.):

- Uses `opencv-python-headless` (fixes Linux `libGL.so.1` crashes)
- Includes `requests` in `requirements.txt`
- Installs CPU-only PyTorch wheels on Linux cloud builds to avoid OOM/timeouts
- Reads `PORT` from environment variables and runs with Gunicorn:
  ```bash
  gunicorn app:app --bind 0.0.0.0:$PORT --workers 1 --threads 2 --timeout 120
  ```
- Remember to set `SECRET_KEY` (and optionally `GEMINI_API_KEY`) in your host's environment variables.

---

## 🌐 REST API Endpoints

| Method | Endpoint | Description |
|---|---|---|
| GET | `/` | Load Frontend UI (requires login) |
| GET/POST | `/login` | Sign in page & endpoint |
| GET/POST | `/register` | Create account page & endpoint |
| GET | `/logout` | Clear session and sign out |
| POST | `/predict` | Upload Image & Get Prediction + Grad-CAM |
| POST | `/gemini_analysis` | Generate bilingual clinical insights |
| POST | `/chat` | Contextual AI Co-Pilot chat |
| GET | `/history` | Get current user's scan history |
| POST | `/history/notes` | Save clinician notes for a case |
| POST | `/history/delete` | Delete a case record |
| GET | `/case/<case_id>/insights` | Dedicated clinical insights workspace |
| GET | `/health` | Check server & model status |

### 📤 Prediction API Example

**Request:**
```
POST /predict
Content-Type: multipart/form-data
```

**Form Data:**
```
file=<image_file>
```

**Response:**
```json
{
  "status": "success",
  "prediction": "cancer",
  "confidence": 94.37,
  "class_probabilities": {
    "cancer": 0.9437,
    "normal": 0.0563
  }
}
```

---

## 📸 Prediction Flow Diagram

<img width="2178" height="894" alt="mermaid-diagram (2)" src="https://github.com/user-attachments/assets/f11fb251-6aa9-48c2-9dbd-2200b58b046c" />

---

## 📸 UI Screenshots

### 🏠 Home Page
<img width="1423" height="807" alt="Screenshot 2026-05-25 at 6 39 43 PM" src="https://github.com/user-attachments/assets/dcdd9cb8-2fce-42cc-b640-c25e113864f1" />

### 📤 Upload & Predict
<img width="1388" height="622" alt="Screenshot 2026-05-25 at 6 41 59 PM" src="https://github.com/user-attachments/assets/e403cffc-4898-4626-8c3a-7ee499b45af9" />

### ✅ Prediction Result
<img width="1433" height="801" alt="Screenshot 2026-05-25 at 6 40 35 PM" src="https://github.com/user-attachments/assets/a9b1d751-fc2e-4693-b241-c2bfd413ed91" />


## 📊 Supported File Formats

| Format | Supported |
|---|---|
| JPG | ✅ |
| JPEG | ✅ |
| PNG | ✅ |
| BMP | ✅ |
| WEBP | ✅ |

---

## 🔒 Disclaimer

> ⚠️ **This project is intended for educational and research purposes only.**
>
> It should **NOT** be used as a substitute for:
> - Professional medical diagnosis
> - Clinical decision-making
> - Healthcare consultation

---

## 🚀 Future Enhancements

- 📈 Improve model accuracy with larger datasets
- 🩺 Multi-class tumor detection
- ☁️ Cloud deployment
- 👤 Authentication system
- 📊 Prediction history dashboard
- 🧠 Explainable AI visualization
- 📱 Better mobile responsiveness

---

## 👩‍💻 Developer

**Prachi Pandey**

🎓 B.Tech — Artificial Intelligence & Data Science

💡 Passionate about:

- Artificial Intelligence
- Healthcare Technology
- Deep Learning
- Medical Imaging

---

## Special Thanks

Special thanks to **Mohit Sharma** for helping in the model training process and supporting the development of this project.

🔗 [Mohit Sharma — GitHub](https://github.com/mohitsharmas97)

---

## 🤝 Contributing

Contributions, feature suggestions, and improvements are welcome!

**Steps to Contribute:**

1. Fork the repository
2. Create a new branch
3. Make changes
4. Commit your updates
5. Push the branch
6. Open a Pull Request

---

## ⭐ Support This Project

If you found this project useful:

- ⭐ Star the repository
- 🍴 Fork the project
- 📢 Share with others

---

## 📜 License

This project is open-source and available under the **MIT License**.

---

## 💙 Connect With Me

🔗 [OsteoScan Repository](https://github.com/Prachipandey28/bone_cancer_detection)

---

<div align="center">

**🦴 AI for Healthcare • Deep Learning • Medical Imaging • Innovation 🚀**

</div>
