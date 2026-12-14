"""
Quick-run script for CPU execution with subset of CIFAR-10.
"""
import os
import sys
import time
import json
import warnings
warnings.filterwarnings('ignore')
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, models
from tensorflow.keras.applications import ResNet50
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau

from sklearn.svm import SVC
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, classification_report
)
from sklearn.preprocessing import StandardScaler

# Config
CIFAR10_CLASSES = ['airplane', 'automobile', 'bird', 'cat', 'deer',
                   'dog', 'frog', 'horse', 'ship', 'truck']
IMG_SIZE = 96
BATCH_SIZE = 32
EPOCHS = 10
LR = 0.0001
SAMPLE_TRAIN = 3000
SAMPLE_TEST = 600
RESULTS_DIR = 'results'
os.makedirs(RESULTS_DIR, exist_ok=True)

# ---- Load Data ----
print("Loading CIFAR-10...")
(x_train_full, y_train_full), (x_test_full, y_test_full) = keras.datasets.cifar10.load_data()
y_train_full = y_train_full.flatten()
y_test_full = y_test_full.flatten()

np.random.seed(42)
tr_idx = np.random.choice(len(x_train_full), SAMPLE_TRAIN, replace=False)
te_idx = np.random.choice(len(x_test_full), SAMPLE_TEST, replace=False)
x_train_raw, y_train = x_train_full[tr_idx], y_train_full[tr_idx]
x_test_raw, y_test = x_test_full[te_idx], y_test_full[te_idx]

print(f"Dataset: CIFAR-10 — {len(x_train_full)+len(x_test_full)} total images, 10 classes")
print(f"Using subset: {SAMPLE_TRAIN} train, {SAMPLE_TEST} test")
print(f"Original: 32x32 RGB → Resized to {IMG_SIZE}x{IMG_SIZE}")

# Resize
x_train_resized = tf.image.resize(x_train_raw, [IMG_SIZE, IMG_SIZE]).numpy()
x_test_resized = tf.image.resize(x_test_raw, [IMG_SIZE, IMG_SIZE]).numpy()

# Preprocess for ResNet50
x_train_proc = tf.keras.applications.resnet50.preprocess_input(x_train_resized.copy())
x_test_proc = tf.keras.applications.resnet50.preprocess_input(x_test_resized.copy())

# Split train → 80% train / 20% val
split = int(0.8 * len(x_train_proc))
x_tr, y_tr = x_train_proc[:split], y_train[:split]
x_val, y_val = x_train_proc[split:], y_train[split:]
print(f"Split: {len(x_tr)} train / {len(x_val)} val / {len(x_test_proc)} test")

# ---- APPROACH 1: Feature Extraction + SVM ----
print("\n" + "="*50)
print("APPROACH 1: ResNet50 Feature Extraction + SVM")
print("="*50)

base = ResNet50(weights='imagenet', include_top=False,
                input_shape=(IMG_SIZE, IMG_SIZE, 3), pooling='avg')
base.trainable = False

t0 = time.time()
print("Extracting features (train)...")
feat_tr = base.predict(x_tr, batch_size=BATCH_SIZE, verbose=1)
print("Extracting features (val)...")
feat_val = base.predict(x_val, batch_size=BATCH_SIZE, verbose=0)
print("Extracting features (test)...")
feat_te = base.predict(x_test_proc, batch_size=BATCH_SIZE, verbose=0)
t_extract = time.time() - t0

scaler = StandardScaler()
feat_tr_s = scaler.fit_transform(feat_tr)
feat_val_s = scaler.transform(feat_val)
feat_te_s = scaler.transform(feat_te)

print("Training SVM (linear kernel)...")
t0 = time.time()
svm = SVC(kernel='linear', C=1.0, random_state=42, max_iter=10000)
svm.fit(feat_tr_s, y_tr)
t_svm = time.time() - t0

y_pred1 = svm.predict(feat_te_s)
time1 = t_extract + t_svm

acc1 = accuracy_score(y_test, y_pred1)
prec1 = precision_score(y_test, y_pred1, average='weighted')
rec1 = recall_score(y_test, y_pred1, average='weighted')
f1_1 = f1_score(y_test, y_pred1, average='weighted')
cm1 = confusion_matrix(y_test, y_pred1)

print(f"\nResults — Approach 1:")
print(f"  Accuracy:  {acc1:.4f}")
print(f"  Precision: {prec1:.4f}")
print(f"  Recall:    {rec1:.4f}")
print(f"  F1-Score:  {f1_1:.4f}")
print(f"  Time:      {time1:.1f}s (extract: {t_extract:.1f}s + SVM: {t_svm:.1f}s)")
print(classification_report(y_test, y_pred1, target_names=CIFAR10_CLASSES))

del base
tf.keras.backend.clear_session()

# ---- APPROACH 2: End-to-End ----
print("="*50)
print("APPROACH 2: End-to-End ResNet50 Fine-Tuning")
print("="*50)

base2 = ResNet50(weights='imagenet', include_top=False,
                 input_shape=(IMG_SIZE, IMG_SIZE, 3), pooling='avg')
for layer in base2.layers[:-20]:
    layer.trainable = False

model = models.Sequential([
    base2,
    layers.Dropout(0.5),
    layers.Dense(256, activation='relu'),
    layers.Dropout(0.3),
    layers.Dense(10, activation='softmax')
])
model.compile(optimizer=keras.optimizers.Adam(learning_rate=LR),
              loss='sparse_categorical_crossentropy', metrics=['accuracy'])

datagen = ImageDataGenerator(horizontal_flip=True, rotation_range=15,
                             width_shift_range=0.1, height_shift_range=0.1, zoom_range=0.1)
datagen.fit(x_tr)

callbacks = [
    EarlyStopping(monitor='val_loss', patience=5, restore_best_weights=True),
    ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=3, min_lr=1e-6)
]

print(f"Training {EPOCHS} epochs...")
t0 = time.time()
history = model.fit(datagen.flow(x_tr, y_tr, batch_size=BATCH_SIZE),
                    validation_data=(x_val, y_val),
                    epochs=EPOCHS, callbacks=callbacks, verbose=1)
time2 = time.time() - t0

y_pred2 = np.argmax(model.predict(x_test_proc, batch_size=BATCH_SIZE, verbose=0), axis=1)

acc2 = accuracy_score(y_test, y_pred2)
prec2 = precision_score(y_test, y_pred2, average='weighted')
rec2 = recall_score(y_test, y_pred2, average='weighted')
f1_2 = f1_score(y_test, y_pred2, average='weighted')
cm2 = confusion_matrix(y_test, y_pred2)

print(f"\nResults — Approach 2:")
print(f"  Accuracy:  {acc2:.4f}")
print(f"  Precision: {prec2:.4f}")
print(f"  Recall:    {rec2:.4f}")
print(f"  F1-Score:  {f1_2:.4f}")
print(f"  Time:      {time2:.1f}s")
print(classification_report(y_test, y_pred2, target_names=CIFAR10_CLASSES))

# ---- VISUALIZATIONS ----
print("Generating charts...")
plt.style.use('seaborn-v0_8-whitegrid')

# Confusion matrices
for cm, name, cmap, label in [(cm1, 'approach1', 'Blues', 'Approach 1: ResNet50 + SVM'),
                               (cm2, 'approach2', 'Greens', 'Approach 2: End-to-End ResNet50')]:
    fig, ax = plt.subplots(figsize=(10, 8))
    sns.heatmap(cm, annot=True, fmt='d', cmap=cmap,
                xticklabels=CIFAR10_CLASSES, yticklabels=CIFAR10_CLASSES, ax=ax)
    ax.set_title(f'Confusion Matrix — {label}', fontsize=14, fontweight='bold')
    ax.set_xlabel('Predicted Label', fontsize=12)
    ax.set_ylabel('True Label', fontsize=12)
    plt.xticks(rotation=45, ha='right')
    plt.tight_layout()
    plt.savefig(f'{RESULTS_DIR}/confusion_matrix_{name}.png', dpi=150)
    plt.close()

# Bar chart comparison
metrics_names = ['Accuracy', 'Precision', 'Recall', 'F1-Score']
v1 = [acc1, prec1, rec1, f1_1]
v2 = [acc2, prec2, rec2, f1_2]
x = np.arange(len(metrics_names))
w = 0.35

fig, ax = plt.subplots(figsize=(10, 6))
b1 = ax.bar(x - w/2, v1, w, label='Approach 1: ResNet50 + SVM', color='#3498db', edgecolor='black', linewidth=0.5)
b2 = ax.bar(x + w/2, v2, w, label='Approach 2: End-to-End ResNet50', color='#2ecc71', edgecolor='black', linewidth=0.5)
ax.set_ylabel('Score', fontsize=12)
ax.set_title('Performance Comparison: Feature Extraction + SVM vs. End-to-End DL', fontsize=13, fontweight='bold')
ax.set_xticks(x); ax.set_xticklabels(metrics_names, fontsize=11)
ax.legend(fontsize=11); ax.set_ylim(0, 1.15)
for b in b1: ax.text(b.get_x()+b.get_width()/2., b.get_height()+0.01, f'{b.get_height():.3f}', ha='center', fontsize=9)
for b in b2: ax.text(b.get_x()+b.get_width()/2., b.get_height()+0.01, f'{b.get_height():.3f}', ha='center', fontsize=9)
plt.tight_layout()
plt.savefig(f'{RESULTS_DIR}/performance_comparison.png', dpi=150)
plt.close()

# Training time
fig, ax = plt.subplots(figsize=(8, 5))
bars = ax.bar(['Approach 1\n(Feature Extraction\n+ SVM)', 'Approach 2\n(End-to-End)'],
              [time1, time2], color=['#3498db', '#2ecc71'], edgecolor='black', width=0.5)
for b, t in zip(bars, [time1, time2]):
    ax.text(b.get_x()+b.get_width()/2., b.get_height()+1, f'{t:.1f}s', ha='center', fontsize=12, fontweight='bold')
ax.set_ylabel('Time (seconds)', fontsize=12)
ax.set_title('Training Time Comparison', fontsize=14, fontweight='bold')
plt.tight_layout()
plt.savefig(f'{RESULTS_DIR}/training_time_comparison.png', dpi=150)
plt.close()

# Learning curves
h = history.history
fig, (a1, a2) = plt.subplots(1, 2, figsize=(14, 5))
ep = range(1, len(h['accuracy'])+1)
a1.plot(ep, h['accuracy'], 'b-o', label='Train', ms=4); a1.plot(ep, h['val_accuracy'], 'r-o', label='Val', ms=4)
a1.set_xlabel('Epoch'); a1.set_ylabel('Accuracy'); a1.set_title('Accuracy Curves — End-to-End ResNet50', fontweight='bold')
a1.legend(); a1.grid(True, alpha=0.3)
a2.plot(ep, h['loss'], 'b-o', label='Train', ms=4); a2.plot(ep, h['val_loss'], 'r-o', label='Val', ms=4)
a2.set_xlabel('Epoch'); a2.set_ylabel('Loss'); a2.set_title('Loss Curves — End-to-End ResNet50', fontweight='bold')
a2.legend(); a2.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig(f'{RESULTS_DIR}/learning_curves.png', dpi=150)
plt.close()

# Save results JSON
results = {
    'approach1': {'accuracy': acc1, 'precision': prec1, 'recall': rec1, 'f1_score': f1_1,
                  'confusion_matrix': cm1.tolist(), 'train_time': time1,
                  'feature_extract_time': t_extract, 'svm_train_time': t_svm},
    'approach2': {'accuracy': acc2, 'precision': prec2, 'recall': rec2, 'f1_score': f1_2,
                  'confusion_matrix': cm2.tolist(), 'train_time': time2,
                  'history': {k: [float(v) for v in vals] for k, vals in h.items()}}
}
with open(f'{RESULTS_DIR}/results.json', 'w') as f:
    json.dump(results, f, indent=2)

print(f"\n{'='*55}")
print(f"{'FINAL SUMMARY':^55}")
print(f"{'='*55}")
print(f"{'Metric':<15} {'Approach 1 (SVM)':<20} {'Approach 2 (E2E)':<20}")
print(f"{'-'*55}")
print(f"{'Accuracy':<15} {acc1:<20.4f} {acc2:<20.4f}")
print(f"{'Precision':<15} {prec1:<20.4f} {prec2:<20.4f}")
print(f"{'Recall':<15} {rec1:<20.4f} {rec2:<20.4f}")
print(f"{'F1-Score':<15} {f1_1:<20.4f} {f1_2:<20.4f}")
print(f"{'Train Time':<15} {time1:<20.1f} {time2:<20.1f}")
print(f"\nAll results and charts saved to {RESULTS_DIR}/")
