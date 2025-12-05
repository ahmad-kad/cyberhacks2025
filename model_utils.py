"""
Model building and training utilities for membership inference attack.

This module handles:
- Building the medical diagnosis neural network
- Training the model on the cancer dataset
- Model evaluation utilities
"""

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
from typing import Dict
from tqdm import tqdm
import warnings
warnings.filterwarnings('ignore')


class MedicalModel(nn.Module):
    """
    Neural network for cancer diagnosis using PyTorch.

    ARCHITECTURE:
    - Input: 30 diagnostic features
    - Hidden1: 64 neurons, relu (learns complex patterns)
    - Hidden2: 32 neurons, relu (combines patterns)
    - Embedding: 16 neurons (latent representation)
    - Output: 2 neurons, log_softmax (malignant vs benign)

    DESIGN CHOICE:
    - Simple enough to train fast (<30s)
    - Complex enough to overfit on small dataset (creates privacy leak)
    - Medium-sized (realistic deployment)
    """

    def __init__(self, input_dim: int = 30):
        super(MedicalModel, self).__init__()
        self.layers = nn.Sequential(
            nn.Linear(input_dim, 64),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.Dropout(0.2),

            nn.Linear(64, 32),
            nn.BatchNorm1d(32),
            nn.ReLU(),
            nn.Dropout(0.2),

            nn.Linear(32, 16),
            nn.ReLU(),
            nn.Dropout(0.1),

            nn.Linear(16, 2)
        )

    def forward(self, x):
        return self.layers(x)

    def get_embedding(self, x):
        """Extract embedding from the third-to-last layer (16 neurons)"""
        if hasattr(self, 'layers'):
             # Helper to find the right layer output
             # We know the structure is roughly linear -> activation -> ... -> linear(16->2)
             # We want the input to the last linear layer.
             
             # For the sequential models we built:
             x = self.layers[0](x)
             x = self.layers[1](x)
             # ... this is brittle if indices change.
             # Let's rely on the subclass implementations if possible.
             pass
        return x

class InsecureMedicalModel(nn.Module):
    """
    INTENTIONALLY INSECURE MODEL.
    - High capacity (128 neurons) to memorize data
    - No Dropout
    """
    def __init__(self, input_dim: int = 30):
        super(InsecureMedicalModel, self).__init__()
        self.layers = nn.Sequential(
            nn.Linear(input_dim, 128),
            nn.ReLU(),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, 16),
            nn.ReLU(),
            nn.Linear(16, 2)
        )

    def forward(self, x):
        return self.layers(x)

    def get_embedding(self, x):
        # Extract 16-dim embedding (output of layer index 5)
        x = self.layers[0](x)
        x = self.layers[1](x)
        x = self.layers[2](x)
        x = self.layers[3](x)
        x = self.layers[4](x) # Linear 64->16
        x = self.layers[5](x) # ReLU
        return x

class MedicalModel(nn.Module):
    """
    BASELINE MODEL.
    - Standard architecture
    - Moderate Dropout (0.2)
    """
    def __init__(self, input_dim: int = 30):
        super(MedicalModel, self).__init__()
        self.layers = nn.Sequential(
            nn.Linear(input_dim, 64),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.Dropout(0.2),

            nn.Linear(64, 32),
            nn.BatchNorm1d(32),
            nn.ReLU(),
            nn.Dropout(0.2),

            nn.Linear(32, 16),
            nn.ReLU(),
            nn.Dropout(0.1),

            nn.Linear(16, 2)
        )

    def forward(self, x):
        return self.layers(x)

    def get_embedding(self, x):
        # Extract 16-dim embedding
        x = self.layers[0](x)
        x = self.layers[1](x)
        x = self.layers[2](x)
        x = self.layers[3](x)
        x = self.layers[4](x)
        x = self.layers[5](x)
        x = self.layers[6](x)
        x = self.layers[7](x)
        x = self.layers[8](x) # Linear 32->16
        x = self.layers[9](x) # ReLU
        x = self.layers[10](x) # Dropout
        return x


class SecureMedicalModel(nn.Module):
    """
    FORTIFIED MODEL.
    - Strong Dropout
    - Output Perturbation (Noise)
    """
    def __init__(self, input_dim: int = 30, noise_scale: float = 4.0):
        super(SecureMedicalModel, self).__init__()
        self.noise_scale = noise_scale
        
        self.layers = nn.Sequential(
            nn.Linear(input_dim, 64),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.Dropout(0.6),  # High dropout

            nn.Linear(64, 32),
            nn.BatchNorm1d(32),
            nn.ReLU(),
            nn.Dropout(0.6),  # High dropout

            nn.Linear(32, 16),
            nn.ReLU(),
            nn.Dropout(0.5),

            nn.Linear(16, 2)
        )

    def forward(self, x):
        logits = self.layers(x)
        # DEFENSE: Output Perturbation
        if not self.training:
            noise = torch.randn_like(logits) * self.noise_scale
            return logits + noise
        return logits

    def get_embedding(self, x):
        # Extract 16-dim embedding
        x = self.layers[0](x)
        x = self.layers[1](x)
        x = self.layers[2](x)
        x = self.layers[3](x)
        x = self.layers[4](x)
        x = self.layers[5](x)
        x = self.layers[6](x)
        x = self.layers[7](x)
        x = self.layers[8](x) # Linear 32->16
        x = self.layers[9](x) # ReLU
        x = self.layers[10](x) # Dropout
        return x


def build_medical_model(input_dim: int = 30, model_type: str = 'baseline') -> nn.Module:
    """
    Create and return a medical diagnosis model based on type.
    Types: 'insecure', 'baseline', 'secure'
    """
    if model_type == 'insecure':
        model = InsecureMedicalModel(input_dim)
        print("✓ Insecure model built (High capacity, No Dropout)")
    elif model_type == 'secure':
        model = SecureMedicalModel(input_dim)
        print("✓ Secure model built (High Dropout, Output Noise)")
    else:
        model = MedicalModel(input_dim)
        print("✓ Baseline model built (Standard Architecture)")
    return model


def train_medical_model(model: nn.Module, X_train: np.ndarray, y_train: np.ndarray,
                       epochs: int = 50, verbose: int = 0, learning_rate: float = 0.001) -> nn.Module:
    """
    Train on real cancer data.
    """
    print(f"⏳ Training model ({epochs} epochs)...")

    # Convert to PyTorch tensors
    X_train_tensor = torch.FloatTensor(X_train)
    y_train_tensor = torch.LongTensor(y_train)

    # Create DataLoader
    train_dataset = TensorDataset(X_train_tensor, y_train_tensor)
    train_loader = DataLoader(train_dataset, batch_size=16, shuffle=True)

    # Loss and optimizer
    criterion = nn.CrossEntropyLoss()
    
    # Add weight decay only if it's a secure model (checked by class name)
    weight_decay = 0.01 if isinstance(model, SecureMedicalModel) else 0.0
    
    optimizer = optim.Adam(model.parameters(), lr=learning_rate, weight_decay=weight_decay)

    model.train()
    with tqdm(total=epochs, desc="Training", unit="epoch") as pbar:
        for epoch in range(epochs):
            epoch_loss = 0
            for batch_X, batch_y in train_loader:
                optimizer.zero_grad()
                outputs = model(batch_X)
                loss = criterion(outputs, batch_y)
                loss.backward()
                optimizer.step()
                epoch_loss += loss.item()

            avg_loss = epoch_loss / len(train_loader)
            pbar.set_postfix(loss=f"{avg_loss:.4f}")
            pbar.update(1)

    # Calculate training accuracy
    model.eval()
    with torch.no_grad():
        train_outputs = model(X_train_tensor)
        _, train_predicted = torch.max(train_outputs, 1)
        train_acc = (train_predicted == y_train_tensor).float().mean().item()

    print(f"✓ Model trained. Training accuracy: {100*train_acc:.1f}%")

    return model

    # No need for train_secure_model anymore, merged into train_medical_model

def evaluate_model(model: nn.Module, X_train: np.ndarray, y_train: np.ndarray,
                  X_test: np.ndarray, y_test: np.ndarray) -> Dict[str, float]:
    """
    Evaluate model performance on train and test sets.

    Returns:
        Dictionary with train/test accuracy and overfitting gap
    """
    model.eval()

    # Convert to tensors
    X_train_tensor = torch.FloatTensor(X_train)
    y_train_tensor = torch.LongTensor(y_train)
    X_test_tensor = torch.FloatTensor(X_test)
    y_test_tensor = torch.LongTensor(y_test)

    with torch.no_grad():
        # Training accuracy
        train_outputs = model(X_train_tensor)
        _, train_predicted = torch.max(train_outputs, 1)
        train_acc = (train_predicted == y_train_tensor).float().mean().item()

        # Test accuracy
        test_outputs = model(X_test_tensor)
        _, test_predicted = torch.max(test_outputs, 1)
        test_acc = (test_predicted == y_test_tensor).float().mean().item()

    overfitting_gap = train_acc - test_acc

    print(f"   Training accuracy: {100*train_acc:.1f}% | Test accuracy: {100*test_acc:.1f}%")
    print(f"   → Overfitting gap: {100*overfitting_gap:.1f}% (creates privacy leak)")

    return {
        'train_accuracy': train_acc,
        'test_accuracy': test_acc,
        'overfitting_gap': overfitting_gap
    }
