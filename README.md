# Comparative Study: End-to-End Deep Learning vs. DL-Based Feature Learning

**Course:** CAI3103 - Deep Learning  
**Department:** Artificial Intelligence  
**Institution:** Arab Academy for Science, Technology and Maritime Transport (AASTMT) - Smart Village Campus  
**Instructor:** Prof. Nashwa El-Bendary  
**Student:** Abdelrahman Mohamed Ahmed (Reg. No. 231007937)  
**Semester:** Fall 2026

---

## Overview

This project implements a comparative study between two deep learning paradigms for image classification on the CIFAR-10 dataset:

- **Approach 1:** DL-Based Feature Extraction + SVM Classifier — ResNet50 as a frozen feature extractor with an SVM (linear kernel) classifier
- **Approach 2:** End-to-End Deep Learning — ResNet50 fine-tuned on CIFAR-10 with a custom classification head

## Results Summary

| Metric | Approach 1 (Feature Ext. + SVM) | Approach 2 (End-to-End) |
|--------|---:|---:|
| Accuracy | 80.83% | **85.00%** |
| Precision | 81.11% | **85.32%** |
| Recall | 80.83% | **85.00%** |
| F1-Score | 80.90% | **84.96%** |
| Training Time | **34.9s** | 398.1s |

## Dataset

**CIFAR-10** — 60,000 color images (32x32 RGB) across 10 classes, loaded directly from TensorFlow/Keras built-in datasets.

- Dataset URL: https://www.cs.toronto.edu/~kriz/cifar.html
- Also available via: `tensorflow.keras.datasets.cifar10`

## Project Structure

```
.
├── README.md
├── requirements.txt
├── run.py                  # Quick-run version (CPU-friendly, uses subset)
├── src/
│   └── main.py             # Full version (GPU recommended, full dataset)
├── results/
│   ├── results.json
│   ├── confusion_matrix_approach1.png
│   ├── confusion_matrix_approach2.png
│   ├── performance_comparison.png
│   ├── learning_curves.png
│   └── training_time_comparison.png
└── notebooks/
```

## How to Run

### Quick Run (CPU, ~10 minutes)

```bash
pip install -r requirements.txt
python run.py
```

This uses a subset of 3,000 training images and 96x96 resolution for faster execution on CPU.

### Full Run (GPU recommended)

```bash
pip install -r requirements.txt
python src/main.py
```

Uses the complete CIFAR-10 dataset at 128x128 resolution with 15 epochs.

## Dependencies

- Python 3.10+
- TensorFlow 2.x
- scikit-learn
- NumPy
- Matplotlib
- Seaborn
- Pandas

## Key Technical Details

- **CNN Architecture:** ResNet50 pre-trained on ImageNet
- **Feature Extraction:** 2,048-dimensional vectors via GlobalAveragePooling
- **SVM:** Linear kernel with StandardScaler normalization
- **Fine-tuning:** Last 20 layers unfrozen, Adam optimizer (lr=0.0001)
- **Classification Head:** GAP → Dropout(0.5) → Dense(256, ReLU) → Dropout(0.3) → Dense(10, Softmax)
- **Callbacks:** EarlyStopping (patience=5), ReduceLROnPlateau (patience=3)

## License

This project is submitted as coursework for CAI3103 Deep Learning at AASTMT.
