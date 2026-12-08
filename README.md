# Emotion Detection From Facial Expressions

A deep learning project that recognizes human emotions from facial expressions in real time, using a CNN model built with Python, Keras/TensorFlow and OpenCV.

## Features
- Detects 7 emotions: **angry, disgust, fear, happy, neutral, sad, surprise**
- Real-time detection using webcam
- CNN model trained on a Kaggle facial expression dataset
- Model accuracy: **~76%**

## Dataset
The model is trained on a facial expression dataset from Kaggle.
Download link: [ADD KAGGLE DATASET LINK HERE]

## Project Structure
| File | Description |
|------|-------------|
| `trainmodel.ipynb` | Notebook to train the CNN model |
| `realtimedetection.py` | Real-time emotion detection using webcam |
| `emotiondetector.json` | Model architecture |
| `emotiondetector.h5` | Trained model weights |
| `confusion_matrix.png` | Confusion matrix of the model |
| `confusion_matrix_normalized.png` | Normalized confusion matrix |
| `requirements.txt` | Python dependencies |

## Pre-trained Model
Download the trained model weights: [emotiondetector.h5](https://drive.google.com/file/d/1DzrTSAWynRgW3H7Vh0IJIxS7bOp0WL9p/view?usp=sharing)

Place `emotiondetector.h5` in the root project folder (`face_recognition/`) alongside `realtimedetection.py` and `emotiondetector.json`.

## Installation
```bash
git clone [https://github.com/sameerambastha9abcd-rgb/Emotion-Detection-From-Facial-Expressions.git](https://github.com/sameerambastha9abcd-rgb/Emotion-Detection-From-Facial-Expressions.git)
cd Emotion-Detection-From-Facial-Expressions
pip install -r requirements.txt
