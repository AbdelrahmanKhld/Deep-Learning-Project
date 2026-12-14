"""
Comparative Study: End-to-End Deep Learning vs. DL-Based Feature Learning
Course: CAI3103 - Deep Learning
Dataset: CIFAR-10
Model: ResNet50 (Pre-trained on ImageNet)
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
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, classification_report
)
from sklearn.preprocessing import StandardScaler

# ============================================================
# Configuration
# ============================================================
CIFAR10_CLASSES = ['airplane', 'automobile', 'bird', 'cat', 'deer',
                   'dog', 'frog', 'horse', 'ship', 'truck']
IMG_SIZE = 128  # Resize CIFAR-10 32x32 to 128x128 for ResNet50
BATCH_SIZE = 32
EPOCHS = 15
LEARNING_RATE = 0.0001
RESULTS_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), 'results')
os.makedirs(RESULTS_DIR, exist_ok=True)

SAMPLE_SIZE = None  # Set to int (e.g. 5000) for quick CPU run, None for full dataset

# ============================================================
# Requirement 1: Dataset Loading and Preprocessing
# ============================================================
def load_and_preprocess_data(sample_size=SAMPLE_SIZE):
    """Load CIFAR-10 and apply preprocessing."""
    print("=" * 60)
    print("REQUIREMENT 1: Dataset Selection & Technical Specifications")
    print("=" * 60)

    # Load CIFAR-10
    (x_train, y_train), (x_test, y_test) = keras.datasets.cifar10.load_data()
    y_train = y_train.flatten()
    y_test = y_test.flatten()

    print(f"\n--- Dataset Metadata ---")
    print(f"Dataset: CIFAR-10")
    print(f"Source: Canadian Institute For Advanced Research (via TensorFlow Datasets)")
    print(f"Domain: General Object Recognition")
    print(f"Total Samples: {len(x_train) + len(x_test)} ({len(x_train)} train + {len(x_test)} test)")
    print(f"Original Resolution: 32x32 pixels")
    print(f"Color Channels: RGB (3 channels)")
    print(f"Number of Classes: 10")
    print(f"Classes: {CIFAR10_CLASSES}")

    # Sample if needed (for CPU execution)
    if sample_size is not None:
        np.random.seed(42)
        train_idx = np.random.choice(len(x_train), min(sample_size, len(x_train)), replace=False)
        test_idx = np.random.choice(len(x_test), min(sample_size // 5, len(x_test)), replace=False)
        x_train, y_train = x_train[train_idx], y_train[train_idx]
        x_test, y_test = x_test[test_idx], y_test[test_idx]
        print(f"\n[Using subset: {len(x_train)} train, {len(x_test)} test for CPU execution]")

    # Data Preprocessing: Resize and Normalize
    print(f"\n--- Data Preprocessing ---")
    print(f"Resizing: 32x32 → {IMG_SIZE}x{IMG_SIZE} (bilinear interpolation)")
    print(f"Normalization: Pixel values scaled to [0, 1], then ImageNet standardization")

    # Resize images
    x_train_resized = tf.image.resize(x_train, [IMG_SIZE, IMG_SIZE]).numpy()
    x_test_resized = tf.image.resize(x_test, [IMG_SIZE, IMG_SIZE]).numpy()

    # Normalize to [0, 1]
    x_train_norm = x_train_resized / 255.0
    x_test_norm = x_test_resized / 255.0

    # Apply ImageNet preprocessing (mean subtraction)
    x_train_processed = tf.keras.applications.resnet50.preprocess_input(x_train_resized.copy())
    x_test_processed = tf.keras.applications.resnet50.preprocess_input(x_test_resized.copy())

    # Data splitting info
    # We use the original CIFAR-10 split: 50K train, 10K test
    # Then split train into 80% train / 20% validation
    val_split = int(0.8 * len(x_train_processed))
    x_val = x_train_processed[val_split:]
    y_val = y_train[val_split:]
    x_train_final = x_train_processed[:val_split]
    y_train_final = y_train[:val_split]

    print(f"\n--- Data Splitting ---")
    print(f"Training set: {len(x_train_final)} images")
    print(f"Validation set: {len(x_val)} images")
    print(f"Test set: {len(x_test_processed)} images")
    print(f"Split ratio: 80/20 (Train/Val) from original training set")

    # Data Augmentation description
    print(f"\n--- Data Augmentation ---")
    print(f"Techniques applied (during End-to-End training):")
    print(f"  - Random Horizontal Flip (p=0.5)")
    print(f"  - Random Rotation (±15 degrees)")
    print(f"  - Random Width/Height Shift (±10%)")
    print(f"  - Random Zoom (±10%)")
    print(f"Justification: CIFAR-10 objects can appear in various orientations")
    print(f"  and positions; augmentation improves generalization and reduces overfitting.")

    return (x_train_final, y_train_final, x_val, y_val,
            x_test_processed, y_test, x_train_processed, y_train)


# ============================================================
# Requirement 2 & 3 - Approach 1: Feature Extraction + SVM
# ============================================================
def approach1_feature_extraction_svm(x_train, y_train, x_val, y_val, x_test, y_test):
    """Approach 1: Use ResNet50 as fixed feature extractor → SVM classifier."""
    print("\n" + "=" * 60)
    print("APPROACH 1: DL-Based Feature Learning + SVM Classifier")
    print("=" * 60)

    # Build feature extractor (ResNet50 without top, frozen)
    base_model = ResNet50(
        weights='imagenet',
        include_top=False,
        input_shape=(IMG_SIZE, IMG_SIZE, 3),
        pooling='avg'  # Global average pooling → 2048-dim feature vector
    )
    base_model.trainable = False

    print(f"Feature Extractor: ResNet50 (pre-trained on ImageNet)")
    print(f"Output: 2048-dimensional feature vector per image")
    print(f"Layers frozen: All ({len(base_model.layers)} layers)")

    # Extract features
    print(f"\nExtracting features from training set ({len(x_train)} images)...")
    t0 = time.time()
    train_features = base_model.predict(x_train, batch_size=BATCH_SIZE, verbose=1)
    train_time_extract = time.time() - t0
    print(f"Train feature extraction time: {train_time_extract:.1f}s")

    print(f"Extracting features from validation set ({len(x_val)} images)...")
    val_features = base_model.predict(x_val, batch_size=BATCH_SIZE, verbose=0)

    print(f"Extracting features from test set ({len(x_test)} images)...")
    test_features = base_model.predict(x_test, batch_size=BATCH_SIZE, verbose=0)

    # Standardize features
    scaler = StandardScaler()
    train_features_scaled = scaler.fit_transform(train_features)
    val_features_scaled = scaler.transform(val_features)
    test_features_scaled = scaler.transform(test_features)

    # Train SVM with linear kernel
    print(f"\nTraining SVM classifier (linear kernel)...")
    t0 = time.time()
    svm_clf = SVC(kernel='linear', C=1.0, random_state=42, max_iter=5000)
    svm_clf.fit(train_features_scaled, y_train)
    train_time_svm = time.time() - t0
    print(f"SVM training time: {train_time_svm:.1f}s")

    total_train_time = train_time_extract + train_time_svm

    # Predictions
    y_pred = svm_clf.predict(test_features_scaled)

    # Metrics
    metrics = compute_metrics(y_test, y_pred, "Approach 1 (ResNet50 + SVM)")

    metrics['train_time'] = total_train_time
    metrics['feature_extract_time'] = train_time_extract
    metrics['classifier_train_time'] = train_time_svm

    # Cleanup
    del base_model
    tf.keras.backend.clear_session()

    return metrics


# ============================================================
# Requirement 2 & 3 - Approach 2: End-to-End Deep Learning
# ============================================================
def approach2_end_to_end(x_train, y_train, x_val, y_val, x_test, y_test):
    """Approach 2: ResNet50 End-to-End fine-tuning."""
    print("\n" + "=" * 60)
    print("APPROACH 2: End-to-End Deep Learning Model")
    print("=" * 60)

    # Build end-to-end model
    base_model = ResNet50(
        weights='imagenet',
        include_top=False,
        input_shape=(IMG_SIZE, IMG_SIZE, 3),
        pooling='avg'
    )

    # Freeze early layers, unfreeze later layers for fine-tuning
    for layer in base_model.layers[:-20]:
        layer.trainable = False
    for layer in base_model.layers[-20:]:
        layer.trainable = True

    trainable = sum(1 for l in base_model.layers if l.trainable)
    frozen = sum(1 for l in base_model.layers if not l.trainable)
    print(f"ResNet50 layers: {frozen} frozen + {trainable} trainable (fine-tuned)")

    # Add classification head
    model = models.Sequential([
        base_model,
        layers.Dropout(0.5),
        layers.Dense(256, activation='relu'),
        layers.Dropout(0.3),
        layers.Dense(10, activation='softmax')
    ])

    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=LEARNING_RATE),
        loss='sparse_categorical_crossentropy',
        metrics=['accuracy']
    )

    total_params = model.count_params()
    trainable_params = sum(tf.keras.backend.count_params(w) for w in model.trainable_weights)
    print(f"Total parameters: {total_params:,}")
    print(f"Trainable parameters: {trainable_params:,}")

    # Data augmentation for training
    datagen = ImageDataGenerator(
        horizontal_flip=True,
        rotation_range=15,
        width_shift_range=0.1,
        height_shift_range=0.1,
        zoom_range=0.1
    )
    datagen.fit(x_train)

    # Callbacks
    callbacks = [
        EarlyStopping(monitor='val_loss', patience=5, restore_best_weights=True),
        ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=3, min_lr=1e-6)
    ]

    # Train
    print(f"\nTraining End-to-End model...")
    print(f"Epochs: {EPOCHS}, Batch size: {BATCH_SIZE}, LR: {LEARNING_RATE}")
    t0 = time.time()
    history = model.fit(
        datagen.flow(x_train, y_train, batch_size=BATCH_SIZE),
        validation_data=(x_val, y_val),
        epochs=EPOCHS,
        callbacks=callbacks,
        verbose=1
    )
    train_time = time.time() - t0
    print(f"End-to-End training time: {train_time:.1f}s")

    # Predictions
    y_pred_probs = model.predict(x_test, batch_size=BATCH_SIZE, verbose=0)
    y_pred = np.argmax(y_pred_probs, axis=1)

    # Metrics
    metrics = compute_metrics(y_test, y_pred, "Approach 2 (End-to-End ResNet50)")
    metrics['train_time'] = train_time
    metrics['history'] = {
        'accuracy': [float(v) for v in history.history['accuracy']],
        'val_accuracy': [float(v) for v in history.history['val_accuracy']],
        'loss': [float(v) for v in history.history['loss']],
        'val_loss': [float(v) for v in history.history['val_loss']]
    }

    # Cleanup
    del model, base_model
    tf.keras.backend.clear_session()

    return metrics


# ============================================================
# Metrics Computation
# ============================================================
def compute_metrics(y_true, y_pred, approach_name):
    """Compute all required performance metrics."""
    print(f"\n--- Performance Metrics: {approach_name} ---")

    acc = accuracy_score(y_true, y_pred)
    prec = precision_score(y_true, y_pred, average='weighted')
    rec = recall_score(y_true, y_pred, average='weighted')
    f1 = f1_score(y_true, y_pred, average='weighted')
    cm = confusion_matrix(y_true, y_pred)

    print(f"Accuracy:  {acc:.4f} ({acc*100:.2f}%)")
    print(f"Precision: {prec:.4f}")
    print(f"Recall:    {rec:.4f}")
    print(f"F1-Score:  {f1:.4f}")
    print(f"\nClassification Report:")
    print(classification_report(y_true, y_pred, target_names=CIFAR10_CLASSES))

    return {
        'accuracy': float(acc),
        'precision': float(prec),
        'recall': float(rec),
        'f1_score': float(f1),
        'confusion_matrix': cm.tolist(),
        'y_true': y_true.tolist(),
        'y_pred': y_pred.tolist()
    }


# ============================================================
# Requirement 4: Visualization and Comparison
# ============================================================
def generate_visualizations(metrics1, metrics2):
    """Generate all comparison charts and confusion matrices."""
    print("\n" + "=" * 60)
    print("REQUIREMENT 4: Comparative Analysis & Visualizations")
    print("=" * 60)

    # Set style
    plt.style.use('seaborn-v0_8-whitegrid')
    sns.set_palette("husl")

    # 1. Confusion Matrix - Approach 1
    fig, ax = plt.subplots(figsize=(10, 8))
    sns.heatmap(np.array(metrics1['confusion_matrix']), annot=True, fmt='d',
                cmap='Blues', xticklabels=CIFAR10_CLASSES, yticklabels=CIFAR10_CLASSES, ax=ax)
    ax.set_title('Confusion Matrix — Approach 1: ResNet50 + SVM', fontsize=14, fontweight='bold')
    ax.set_xlabel('Predicted Label', fontsize=12)
    ax.set_ylabel('True Label', fontsize=12)
    plt.xticks(rotation=45, ha='right')
    plt.yticks(rotation=0)
    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_DIR, 'confusion_matrix_approach1.png'), dpi=150)
    plt.close()
    print("Saved: confusion_matrix_approach1.png")

    # 2. Confusion Matrix - Approach 2
    fig, ax = plt.subplots(figsize=(10, 8))
    sns.heatmap(np.array(metrics2['confusion_matrix']), annot=True, fmt='d',
                cmap='Greens', xticklabels=CIFAR10_CLASSES, yticklabels=CIFAR10_CLASSES, ax=ax)
    ax.set_title('Confusion Matrix — Approach 2: End-to-End ResNet50', fontsize=14, fontweight='bold')
    ax.set_xlabel('Predicted Label', fontsize=12)
    ax.set_ylabel('True Label', fontsize=12)
    plt.xticks(rotation=45, ha='right')
    plt.yticks(rotation=0)
    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_DIR, 'confusion_matrix_approach2.png'), dpi=150)
    plt.close()
    print("Saved: confusion_matrix_approach2.png")

    # 3. Performance Comparison Bar Chart
    metrics_names = ['Accuracy', 'Precision', 'Recall', 'F1-Score']
    approach1_vals = [metrics1['accuracy'], metrics1['precision'],
                      metrics1['recall'], metrics1['f1_score']]
    approach2_vals = [metrics2['accuracy'], metrics2['precision'],
                      metrics2['recall'], metrics2['f1_score']]

    x = np.arange(len(metrics_names))
    width = 0.35

    fig, ax = plt.subplots(figsize=(10, 6))
    bars1 = ax.bar(x - width/2, approach1_vals, width, label='Approach 1: ResNet50 + SVM',
                   color='#3498db', edgecolor='black', linewidth=0.5)
    bars2 = ax.bar(x + width/2, approach2_vals, width, label='Approach 2: End-to-End ResNet50',
                   color='#2ecc71', edgecolor='black', linewidth=0.5)

    ax.set_ylabel('Score', fontsize=12)
    ax.set_title('Performance Comparison: Feature Extraction + SVM vs. End-to-End DL',
                 fontsize=14, fontweight='bold')
    ax.set_xticks(x)
    ax.set_xticklabels(metrics_names, fontsize=11)
    ax.legend(fontsize=11)
    ax.set_ylim(0, 1.15)

    # Add value labels
    for bar in bars1:
        ax.text(bar.get_x() + bar.get_width()/2., bar.get_height() + 0.01,
                f'{bar.get_height():.3f}', ha='center', va='bottom', fontsize=9)
    for bar in bars2:
        ax.text(bar.get_x() + bar.get_width()/2., bar.get_height() + 0.01,
                f'{bar.get_height():.3f}', ha='center', va='bottom', fontsize=9)

    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_DIR, 'performance_comparison.png'), dpi=150)
    plt.close()
    print("Saved: performance_comparison.png")

    # 4. Training Time Comparison
    fig, ax = plt.subplots(figsize=(8, 5))
    times = [metrics1['train_time'], metrics2['train_time']]
    labels = ['Approach 1\n(Feature Extraction + SVM)', 'Approach 2\n(End-to-End)']
    colors = ['#3498db', '#2ecc71']
    bars = ax.bar(labels, times, color=colors, edgecolor='black', linewidth=0.5, width=0.5)
    for bar, t in zip(bars, times):
        ax.text(bar.get_x() + bar.get_width()/2., bar.get_height() + 1,
                f'{t:.1f}s', ha='center', va='bottom', fontsize=12, fontweight='bold')
    ax.set_ylabel('Time (seconds)', fontsize=12)
    ax.set_title('Training Time Comparison', fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_DIR, 'training_time_comparison.png'), dpi=150)
    plt.close()
    print("Saved: training_time_comparison.png")

    # 5. Learning Curves (Approach 2 only)
    if 'history' in metrics2:
        hist = metrics2['history']
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

        epochs_range = range(1, len(hist['accuracy']) + 1)

        ax1.plot(epochs_range, hist['accuracy'], 'b-o', label='Train Accuracy', markersize=4)
        ax1.plot(epochs_range, hist['val_accuracy'], 'r-o', label='Val Accuracy', markersize=4)
        ax1.set_xlabel('Epoch', fontsize=11)
        ax1.set_ylabel('Accuracy', fontsize=11)
        ax1.set_title('Accuracy Curves — End-to-End ResNet50', fontsize=13, fontweight='bold')
        ax1.legend(fontsize=10)
        ax1.grid(True, alpha=0.3)

        ax2.plot(epochs_range, hist['loss'], 'b-o', label='Train Loss', markersize=4)
        ax2.plot(epochs_range, hist['val_loss'], 'r-o', label='Val Loss', markersize=4)
        ax2.set_xlabel('Epoch', fontsize=11)
        ax2.set_ylabel('Loss', fontsize=11)
        ax2.set_title('Loss Curves — End-to-End ResNet50', fontsize=13, fontweight='bold')
        ax2.legend(fontsize=10)
        ax2.grid(True, alpha=0.3)

        plt.tight_layout()
        plt.savefig(os.path.join(RESULTS_DIR, 'learning_curves.png'), dpi=150)
        plt.close()
        print("Saved: learning_curves.png")

    print("\nAll visualizations saved to:", RESULTS_DIR)


# ============================================================
# Main Execution
# ============================================================
if __name__ == '__main__':
    print("=" * 60)
    print("COMPARATIVE STUDY: End-to-End DL vs. DL-Based Feature Learning")
    print("Course: CAI3103 - Deep Learning")
    print("Dataset: CIFAR-10 | Model: ResNet50 (ImageNet)")
    print("=" * 60)

    # Load and preprocess
    (x_train, y_train, x_val, y_val,
     x_test, y_test, x_train_full, y_train_full) = load_and_preprocess_data()

    # Approach 1: Feature Extraction + SVM
    metrics1 = approach1_feature_extraction_svm(
        x_train, y_train, x_val, y_val, x_test, y_test)

    # Approach 2: End-to-End
    metrics2 = approach2_end_to_end(
        x_train, y_train, x_val, y_val, x_test, y_test)

    # Generate visualizations
    generate_visualizations(metrics1, metrics2)

    # Save all results to JSON
    results = {
        'approach1': {k: v for k, v in metrics1.items() if k not in ['y_true', 'y_pred']},
        'approach2': {k: v for k, v in metrics2.items() if k not in ['y_true', 'y_pred']},
    }
    with open(os.path.join(RESULTS_DIR, 'results.json'), 'w') as f:
        json.dump(results, f, indent=2)
    print(f"\nResults saved to {os.path.join(RESULTS_DIR, 'results.json')}")

    # Summary
    print("\n" + "=" * 60)
    print("SUMMARY")
    print("=" * 60)
    print(f"{'Metric':<15} {'Approach 1 (SVM)':<20} {'Approach 2 (E2E)':<20}")
    print("-" * 55)
    for m in ['accuracy', 'precision', 'recall', 'f1_score']:
        print(f"{m:<15} {metrics1[m]:<20.4f} {metrics2[m]:<20.4f}")
    print(f"{'train_time':<15} {metrics1['train_time']:<20.1f} {metrics2['train_time']:<20.1f}")
