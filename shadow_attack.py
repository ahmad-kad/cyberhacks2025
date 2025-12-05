import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score
from typing import Dict, List, Tuple
from tqdm import tqdm
from model_utils import MedicalModel

def train_shadow_model(X_shadow: np.ndarray, y_shadow: np.ndarray, epochs: int = 50) -> nn.Module:
    """
    Train a single shadow model on a subset of data.
    Mimics the target model's architecture and training process.
    """
    model = MedicalModel(input_dim=X_shadow.shape[1])
    
    # Convert to tensors
    X_tensor = torch.FloatTensor(X_shadow)
    y_tensor = torch.LongTensor(y_shadow)
    
    dataset = TensorDataset(X_tensor, y_tensor)
    loader = DataLoader(dataset, batch_size=16, shuffle=True)
    
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters())
    
    model.train()
    for _ in range(epochs):
        for batch_X, batch_y in loader:
            optimizer.zero_grad()
            outputs = model(batch_X)
            loss = criterion(outputs, batch_y)
            loss.backward()
            optimizer.step()
            
    return model

def attack_shadow_model(
    target_model: nn.Module,
    X_train: np.ndarray, y_train: np.ndarray,
    X_test: np.ndarray, y_test: np.ndarray,
    n_shadow_models: int = 3
) -> Dict:
    """
    ATTACK #3: Shadow Model Attack (State-of-the-art Black-box).
    
    MECHANISM:
    1. Split available data (or similar data) into "shadow training" and "shadow test" sets.
    2. Train 'n' shadow models that mimic the target model.
    3. Record the confidence scores (outputs) of shadow models on their train vs. test sets.
    4. Train an "Attack Model" (binary classifier) to distinguish Member vs. Non-Member
       based on these confidence scores.
    5. Use the Attack Model to predict membership on the Target Model's outputs.
    
    REALISM: Highest. Assumes attacker has data from the same distribution (e.g., public stats).
    """
    print("\n" + "="*70)
    print(f"ATTACK #3: SHADOW MODEL ATTACK (Training {n_shadow_models} shadow models)")
    print("="*70)
    
    # 1. Generate Shadow Data
    # In a real attack, we'd use a separate dataset. Here we split the test set to simulate "public data".
    # To make it work with limited data, we'll reuse X_test as our "public distribution"
    # and split it further for shadow models.
    
    shadow_data_X = X_test
    shadow_data_y = y_test
    
    # Store shadow datasets for attack training
    shadow_results = []  # (probability_vector, is_member)
    
    print(f"⏳ Training {n_shadow_models} shadow models...")
    
    for i in range(n_shadow_models):
        # Split "public" data into shadow_train and shadow_test
        # We use a 50/50 split for each shadow model
        s_X_train, s_X_test, s_y_train, s_y_test = train_test_split(
            shadow_data_X, shadow_data_y, test_size=0.5, random_state=i
        )
        
        # Train shadow model
        shadow_model = train_shadow_model(s_X_train, s_y_train)
        shadow_model.eval()
        
        with torch.no_grad():
            # Get predictions on shadow train (Members)
            pred_in = torch.softmax(shadow_model(torch.FloatTensor(s_X_train)), dim=1).numpy()
            for prob in pred_in:
                shadow_results.append((prob, 1)) # 1 = Member
                
            # Get predictions on shadow test (Non-Members)
            pred_out = torch.softmax(shadow_model(torch.FloatTensor(s_X_test)), dim=1).numpy()
            for prob in pred_out:
                shadow_results.append((prob, 0)) # 0 = Non-Member

    # 2. Prepare Attack Training Data
    X_attack = np.array([res[0] for res in shadow_results]) # Inputs: Probabilities (confidences)
    y_attack = np.array([res[1] for res in shadow_results]) # Labels: 1 (Member) or 0 (Non-Member)
    
    # 3. Train Attack Model (Simple MLP)
    # Input: 2 classes (benign/malignant probs) -> Output: Member/Non-Member
    print("⏳ Training Attack Model (meta-classifier)...")
    
    attack_model = nn.Sequential(
        nn.Linear(2, 16),
        nn.ReLU(),
        nn.Linear(16, 2) # Output: [Prob_Non_Member, Prob_Member]
    )
    
    att_criterion = nn.CrossEntropyLoss()
    att_optimizer = optim.Adam(attack_model.parameters(), lr=0.01)
    
    # Convert to tensor
    X_att_tensor = torch.FloatTensor(X_attack)
    y_att_tensor = torch.LongTensor(y_attack)
    
    dataset = TensorDataset(X_att_tensor, y_att_tensor)
    loader = DataLoader(dataset, batch_size=16, shuffle=True)
    
    attack_model.train()
    for _ in range(50):
        for bx, by in loader:
            att_optimizer.zero_grad()
            out = attack_model(bx)
            loss = att_criterion(out, by)
            loss.backward()
            att_optimizer.step()
            
    # 4. Attack the Target Model
    print("⚔️  Launching attack on Target Model...")
    target_model.eval()
    attack_model.eval()
    
    with torch.no_grad():
        # Get target model predictions
        target_train_probs = torch.softmax(target_model(torch.FloatTensor(X_train)), dim=1).numpy()
        target_test_probs = torch.softmax(target_model(torch.FloatTensor(X_test)), dim=1).numpy()
        
        # Feed into Attack Model
        # We want P(Member | Prediction) -> taking the second output of attack_model
        
        # On real training members
        att_pred_train = torch.softmax(attack_model(torch.FloatTensor(target_train_probs)), dim=1).numpy()
        train_member_prob = att_pred_train[:, 1] # Probability of being member
        
        # On real non-members
        att_pred_test = torch.softmax(attack_model(torch.FloatTensor(target_test_probs)), dim=1).numpy()
        test_member_prob = att_pred_test[:, 1] # Probability of being member
        
    # 5. Compute Metrics
    # Threshold is naturally 0.5 for the attack model
    train_pred_in = (train_member_prob >= 0.5).astype(int)
    test_pred_out = (test_member_prob < 0.5).astype(int)
    
    tpr = np.mean(train_pred_in)
    tnr = np.mean(test_pred_out)
    
    labels = np.concatenate([np.ones(len(train_member_prob)), np.zeros(len(test_member_prob))])
    scores = np.concatenate([train_member_prob, test_member_prob])
    auc = roc_auc_score(labels, scores)
    
    print(f"\n📊 Results (Shadow Attack):")
    print(f"   Attack accuracy:")
    print(f"   - Training samples correctly identified (TPR):  {100*tpr:.1f}%")
    print(f"   - Test samples correctly identified (TNR):      {100*tnr:.1f}%")
    print(f"   - Overall:  {100*(tpr+tnr)/2:.1f}%")
    print(f"   - ROC-AUC:  {auc:.3f}")
    print(f"\n   Privacy leakage: {100*((tpr+tnr)/2 - 0.5):.1f}% better than random")

    return {
        'type': 'shadow',
        'train_member_prob': train_member_prob,
        'test_member_prob': test_member_prob,
        'threshold': 0.5,
        'tpr': tpr,
        'tnr': tnr,
        'fpr': 1 - tnr,
        'auc': auc,
        'accuracy': (tpr + tnr) / 2
    }
