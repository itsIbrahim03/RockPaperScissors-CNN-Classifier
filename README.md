# RockPaperScissors-CNN-Classifier: Deep Computer Vision Model

[![Python 3.8+](https://img.shields.io/badge/Python-3.8%2B-blue.svg?style=flat-square&logo=python)](https://www.python.org/)
[![TensorFlow](https://img.shields.io/badge/TensorFlow-2.10%2B-FF6F00.svg?style=flat-square&logo=tensorflow)](https://tensorflow.org/)

A Deep Convolutional Neural Network (CNN) built in **TensorFlow / Keras** that classifies hand gesture images into three distinct categories: `Rock`, `Paper`, and `Scissors`.

---

## 🧠 Model Architecture

The network consists of feature extraction convolutional blocks followed by dense classification layers with dropout regularization:

```mermaid
graph LR
    A[Input: 150x150x3] --> B[Conv2D: 32 + MaxPool]
    B --> C[Conv2D: 64 + MaxPool]
    C --> D[Conv2D: 128 + MaxPool]
    D --> E[Flatten + Dropout 0.5]
    E --> F[Dense: 512 ReLU]
    F --> G[Dense: 3 Softmax Output]
```

---

## 📁 Repository Organization

```
RockPaperScissors-CNN-Classifier/
├── data/                              # Dataset split into class directories
│   ├── paper/                         # Paper gesture images
│   ├── rock/                          # Rock gesture images
│   └── scissors/                      # Scissors gesture images
├── src/                               # Model architecture definition
│   ├── __init__.py
│   └── model.py                       # CNN architecture with Conv2D and Dropout
├── train.py                           # Training pipeline with data normalization
├── requirements.txt                   # Dependency specifications
├── .gitignore                         # Exclusions
└── README.md                          # Documentation
```

---

## 🚀 Quickstart

### 1. Installation
```bash
git clone https://github.com/itsIbrahim03/RockPaperScissors-CNN-Classifier.git
cd RockPaperScissors-CNN-Classifier
pip install -r requirements.txt
```

### 2. Train the CNN Model
```bash
python train.py
```
