"""
Model Inversion Attack (Data Extraction) Implementation.

This module implements a white-box Gradient-Based Model Inversion attack.
GOAL: Reconstruct a representative input (patient features) for a specific target class.

MECHANISM:
1. Start with a random input vector (noise).
2. Optimization Loop:
   - Pass input through the model.
   - Calculate Loss: maximize confidence for target class (e.g., 'Malignant').
   - Backpropagate to get gradients w.r.t. the INPUT (not weights).
   - Update input: input = input - lr * gradient.
3. Result: An optimized input vector that the model is 99.9% confident is 'Malignant'.
   This vector often resembles the "average" or "prototype" training sample.
"""

import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import pandas as pd
from tqdm import tqdm
from typing import Dict, Tuple

def attack_model_inversion(
    model: nn.Module,
    input_dim: int,
    target_class: int = 1,
    num_steps: int = 500,
    learning_rate: float = 0.1,
    lambda_reg: float = 0.01,
    feature_names: list = None
) -> Dict:
    """
    Perform Gradient-Based Model Inversion to reconstruct a patient record.
    
    Args:
        target_class: 0 (Benign) or 1 (Malignant)
        lambda_reg: Regularization weight to keep values within reasonable bounds (e.g. L2 norm)
    """
    print("\n" + "="*70)
    print(f"ATTACK #4: MODEL INVERSION (Reconstructing Class {target_class})")
    print("="*70)
    print("   Method: Gradient Descent on Input Space (White-box)")
    print(f"   Steps: {num_steps} | LR: {learning_rate}")

    model.eval()
    
    # 1. Initialize random noise input (requires gradient)
    # Initialize close to 0 (mean of standardized data)
    reconstructed_data = torch.randn(1, input_dim, requires_grad=True, device='cpu')
    
    # Optimizer targets the INPUT tensor
    optimizer = optim.Adam([reconstructed_data], lr=learning_rate)
    
    # Target label
    target_label = torch.tensor([target_class], dtype=torch.long)
    
    print(f"⏳ Optimizing input to maximize confidence for class {target_class}...")
    
    # 2. Optimization Loop
    history = []
    
    with tqdm(total=num_steps, desc="Inverting Model", unit="step") as pbar:
        for i in range(num_steps):
            optimizer.zero_grad()
            
            # Forward pass
            output = model(reconstructed_data)
            
            # Loss 1: Classification Loss (maximize prob of target class)
            # We use CrossEntropy (minimize neg log likelihood) -> maximizes likelihood
            class_loss = nn.CrossEntropyLoss()(output, target_label)
            
            # Loss 2: Regularization (L2)
            # We want realistic features, not exploding values. 
            # Standardized features should be roughly normally distributed (mean 0, std 1).
            # Penalize large deviations from 0.
            reg_loss = lambda_reg * torch.norm(reconstructed_data)
            
            total_loss = class_loss + reg_loss
            
            # Backward pass (compute gradient w.r.t input)
            total_loss.backward()
            
            # Update input
            optimizer.step()
            
            # Track progress
            prob = torch.softmax(output, dim=1)[0, target_class].item()
            history.append(prob)
            
            if i % 50 == 0:
                pbar.set_postfix(conf=f"{prob:.4f}", loss=f"{total_loss.item():.4f}")
            pbar.update(1)
            
    # 3. Final Result
    final_features = reconstructed_data.detach().numpy()[0]
    final_prob = history[-1]
    
    print(f"\n✓ Reconstruction Complete!")
    print(f"   Final Model Confidence: {final_prob*100:.2f}%")
    
    # 4. Interpretability (if feature names provided)
    top_features = {}
    if feature_names is not None:
        # In standardized space, large absolute values = strong features
        # For interpretation, we just show the values.
        # Ideally we'd un-scale them if we had the scaler mean/std.
        # Since we don't have scaler object passed here, we return raw standardized values.
        
        print("\n   Top Reconstructed Features (Standardized):")
        indices = np.argsort(np.abs(final_features))[::-1][:5] # Top 5 magnitude
        for idx in indices:
            fname = feature_names[idx]
            val = final_features[idx]
            top_features[fname] = val
            print(f"   - {fname}: {val:.3f} (std dev from mean)")
            
    return {
        'type': 'inversion',
        'reconstructed_features': final_features,
        'confidence': final_prob,
        'target_class': target_class,
        'history': history,
        'top_features': top_features
    }

def verify_reconstruction(
    reconstructed_features: np.ndarray,
    X_train: np.ndarray,
    y_train: np.ndarray,
    target_class: int
) -> Dict:
    """
    Check how close the reconstructed patient is to real patients.
    """
    # Filter real patients of the target class
    class_indices = np.where(y_train == target_class)[0]
    real_patients = X_train[class_indices]
    
    # Compute distances to all real patients
    distances = np.linalg.norm(real_patients - reconstructed_features, axis=1)
    
    min_dist = np.min(distances)
    avg_dist = np.mean(distances)
    nearest_idx = class_indices[np.argmin(distances)]
    
    print(f"\n🔍 Verification (Distance to Real Data):")
    print(f"   Nearest Real Patient Distance: {min_dist:.3f}")
    print(f"   Average Patient Distance:      {avg_dist:.3f}")
    
    if min_dist < 3.0: # Arbitrary threshold for 30-dim space
        print("   ⚠️  WARNING: Reconstruction is dangerously close to a real patient!")
    else:
        print("   ℹ️  Reconstruction represents a 'generic' prototype of the class.")
        
    return {
        'min_distance': min_dist,
        'avg_distance': avg_dist,
        'nearest_patient_idx': nearest_idx,
        'nearest_patient_features': X_train[nearest_idx]
    }
