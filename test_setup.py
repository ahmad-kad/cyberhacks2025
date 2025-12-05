#!/usr/bin/env python3
"""
Quick test script to verify the membership inference attack setup works correctly.
"""

import os
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'

import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.datasets import load_breast_cancer
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
import warnings
warnings.filterwarnings('ignore')

def test_data_loading():
    """Test that dataset loading works correctly."""
    print("Testing dataset loading...")

    # Load data
    data = load_breast_cancer()
    X, y = data.data, data.target

    print(f"✓ Dataset loaded: {len(X)} samples, {X.shape[1]} features")
    print(f"✓ Classes: Benign ({np.sum(y==0)}), Malignant ({np.sum(y==1)})")

    # Test splitting
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=100, random_state=42, stratify=y
    )

    print(f"✓ Split: {len(X_train)} train, {len(X_test)} test samples")

    # Test normalization
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    print(f"✓ Normalization: train mean={X_train_scaled.mean():.3f}, std={X_train_scaled.std():.3f}")
    return X_train_scaled, y_train, X_test_scaled, y_test

def test_model_building(X_train):
    """Test that model building works."""
    print("\nTesting model building...")

    from tensorflow.keras import layers, models

    model = models.Sequential([
        layers.Dense(64, activation='relu', input_dim=X_train.shape[1]),
        layers.Dense(32, activation='relu'),
        layers.Dense(16, activation='relu', name='embedding'),
        layers.Dense(2, activation='softmax')
    ])

    model.compile(optimizer='adam', loss='sparse_categorical_crossentropy', metrics=['accuracy'])

    print(f"✓ Model built with architecture: {X_train.shape[1]} → 64 → 32 → 16 → 2")
    return model

def test_basic_training(model, X_train, y_train):
    """Test basic model training."""
    print("\nTesting model training (quick version)...")

    # Quick training with fewer epochs
    model.fit(X_train, y_train, epochs=3, batch_size=16, verbose=0)

    train_acc = model.evaluate(X_train, y_train, verbose=0)[1]
    print(f"✓ Model trained: {100*train_acc:.1f}% training accuracy")

    return model

def main():
    print("🔧 TESTING MEMBERSHIP INFERENCE ATTACK SETUP")
    print("="*50)

    try:
        # Test data loading
        X_train, y_train, X_test, y_test = test_data_loading()

        # Test model building
        model = test_model_building(X_train)

        # Test basic training
        model = test_basic_training(model, X_train, y_train)

        print("\n" + "="*50)
        print("✅ ALL TESTS PASSED!")
        print("The membership inference attack project is ready to run.")
        print("\nTo run the full demo:")
        print("  python membership_inference_attack.py")
        print("="*50)

    except Exception as e:
        print(f"\n❌ TEST FAILED: {e}")
        return False

    return True

if __name__ == "__main__":
    main()
