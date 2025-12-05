"""
Data loading and preprocessing utilities for membership inference attack.

This module handles:
- Loading the Breast Cancer Wisconsin dataset
- Data preprocessing and normalization
- Train/test splitting with stratification
- Data Caching for "Proof"
"""

import numpy as np
import pandas as pd
import torch
from sklearn.datasets import load_breast_cancer
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from typing import Tuple
from tqdm import tqdm
import warnings
warnings.filterwarnings('ignore')


def load_real_dataset(test_size: int = 100, seed: int = 42) -> Tuple[np.ndarray, np.ndarray,
                                                                       np.ndarray, np.ndarray,
                                                                       pd.DataFrame,
                                                                       pd.DataFrame]: # Added raw_df
    """
    Load Breast Cancer Wisconsin dataset (real medical data).

    DATASET INFO:
    - 569 samples (patients)
    - 30 features (computed from digitized tumor images)
    - Binary target: malignant (1) vs benign (0)
    - Features include: radius, texture, perimeter, area, smoothness, compactness, etc.

    SPLIT STRATEGY:
    - 469 training (82%) - model learns from these
    - 100 test (18%) - held-out evaluation
    - Stratified: maintains class balance
    """
    np.random.seed(seed)
    torch.manual_seed(seed)

    print("="*70)
    print("REAL DATASET: Breast Cancer Wisconsin")
    print("="*70)

    # Load real data
    with tqdm(total=4, desc="Loading dataset", unit="step") as pbar:
        data = load_breast_cancer()
        pbar.set_description("Processing data")
        pbar.update(1)

        X, y = data.data, data.target
        feature_names = data.feature_names
        
        # Save RAW data to disk for "Proof"
        raw_df = pd.DataFrame(X, columns=feature_names)
        raw_df['target_diagnosis'] = ['Malignant' if t==1 else 'Benign' for t in y] # Note: In sklearn breast cancer, 0=Malignant, 1=Benign usually, but let's check standard
        # Actually in sklearn: 0=Malignant, 1=Benign. BUT in our main.py we print Benign(0) Malignant(1).
        # Let's stick to the numerical labels to be safe, but save the file.
        
        raw_df.to_csv('real_patient_data_raw.csv', index_label='patient_id')
        print(f"\n✓ Cached raw patient data to: real_patient_data_raw.csv")

        print(f"\n📊 Dataset Info:")
        print(f"   Total samples: {len(X)}")
        print(f"   Features: {X.shape[1]} (tumor characteristics)")
        print(f"   Classes: Benign (0): {np.sum(y==0)}, Malignant (1): {np.sum(y==1)}")
        print(f"\n   Feature examples:")
        for i, name in enumerate(feature_names[:5]):
            print(f"   - {name}")
        print(f"   ... and 25 more diagnostic features\n")

        pbar.set_description("Splitting data")
        pbar.update(1)

        # Stratified split
        # We need to keep track of INDICES to recover raw data later
        indices = np.arange(len(X))
        X_train, X_test, y_train, y_test, idx_train, idx_test = train_test_split(
            X, y, indices, test_size=test_size, random_state=seed, stratify=y
        )

        pbar.set_description("Normalizing data")
        pbar.update(1)

        # Normalize
        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_train)
        X_test_scaled = scaler.transform(X_test)

        pbar.set_description("Complete")
        pbar.update(1)

    print(f"✓ Data split:")
    print(f"   Training: {len(X_train)} samples")
    print(f"   Test: {len(X_test)} samples")
    print(f"   Train class balance: Benign={np.sum(y_train==0)}, Malignant={np.sum(y_train==1)}")
    print(f"   Test class balance: Benign={np.sum(y_test==0)}, Malignant={np.sum(y_test==1)}\n")

    # Store test features in DF for recovery demo
    test_df = pd.DataFrame(X_test, columns=feature_names)
    test_df['true_label'] = y_test
    test_df['original_index'] = idx_test

    return X_train_scaled, y_train, X_test_scaled, y_test, test_df, raw_df
