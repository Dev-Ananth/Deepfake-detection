# 🧠 Deepfake Detection System

A simple, clean, and practical deepfake detection pipeline built using **Python**, **OpenCV**, **MTCNN**, and a **TensorFlow Xception model**.

This project takes a video → extracts frames → crops faces → trains a deepfake classifier → and finally predicts whether a new video is real or fake.

Perfect for learning ML, building a college/hackathon project, or extending into a larger detection system.

---

## 🚀 Features

* Extract frames from any video
* Detect & crop faces automatically
* Train an Xception-based deepfake classifier
* Predict deepfake probability on new videos
* Lightweight, modular code
* Runs on Windows, Linux, macOS

---

## 📁 Project Structure

```
deepfake-detection/
│
├── extract_frames.py       # Extract frames from videos
├── extract_faces.py        # Detect & crop faces
├── train.py                # Train the deepfake model
├── inference.py            # Predict on new videos
├── requirements.txt        
├── README.md
└── .gitignore
```

Folders you will create (ignored from Git):

```
data/
    frames/
    crops/
    train/
    val/

models/
```

---

## ⚙️ Installation

### 1️⃣ Clone the repo

```bash
git clone https://github.com/Dev-Ananth/Deepfake-detection.git
cd Deepfake-detection
```

### 2️⃣ Create & activate virtual environment

```bash
python -m venv venv
venv\Scripts\activate
```

### 3️⃣ Install dependencies

```bash
pip install -r requirements.txt
```

If TensorFlow gives issues:

```bash
pip install tensorflow-cpu==2.15.0
```

---

## 🎞️ Extracting Frames

Take frames from any video:

```bash
python extract_frames.py input.mp4 data/frames 5
```

* `5` = extract every 5th frame
* frames saved in `data/frames`

---

## 👤 Face Detection & Cropping

```bash
python extract_faces.py data/frames data/crops
```

This uses MTCNN to find faces and resize them to 224×224.

---

## 🧠 Training the Model

Organize data like:

```
data/train/real/
data/train/fake/
data/val/real/
data/val/fake/
```

Then train:

```bash
python train.py
```

This will create:

```
xception_deepfake.h5
```

---

## 🎯 Running Inference

Predict deepfake probability on any video:

```bash
python inference.py test.mp4
```

Output:

* A score between **0 and 1**
* **Closer to 0 → real**
* **Closer to 1 → deepfake**

---

## 📚 Recommended Datasets

* FaceForensics++
* DFDC (Kaggle)
* Celeb-DF
* Your own real/fake clips

Place them inside `data/` before training.


🛠️ Tech Stack

* Python 3.10+
* OpenCV
* MTCNN
* TensorFlow / Keras
* Xception CNN
* NumPy, Pillow, scikit-learn

🪪 License

MIT License — free to use and modify.

🤝 Contributions

Feel free to open issues or suggest new features!

