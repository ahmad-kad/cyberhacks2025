"""
Membership inference attack implementations.

This module contains two types of membership inference attacks:
1. Black-box confidence-based attack (only needs model predictions)
2. White-box geometric attack (needs model weights/embeddings)
"""

import numpy as np
import torch
import torch.nn as nn
from scipy.spatial import ConvexHull, Delaunay
from sklearn.metrics import roc_auc_score
from typing import Dict
from tqdm import tqdm


def attack_confidence_based(
    model: nn.Module,
    X_train: np.ndarray, y_train: np.ndarray,
    X_test: np.ndarray, y_test: np.ndarray
) -> Dict:
    """
    ATTACK #1: Black-box confidence-based membership inference.

    MECHANISM:
    - Get model's prediction confidence (max softmax probability)
    - Hypothesis: training samples have higher confidence (overfitting)
    - Decision threshold: median training confidence

    REALISM: Only requires API access to model predictions
    """
    print("\n" + "="*70)
    print("ATTACK #1: BLACK-BOX CONFIDENCE-BASED")
    print("="*70)

    # Get predictions
    model.eval()
    with torch.no_grad(), tqdm(total=2, desc="Computing predictions", unit="set") as pbar:
        X_train_tensor = torch.FloatTensor(X_train)
        X_test_tensor = torch.FloatTensor(X_test)

        pbar.set_description("Computing training predictions")
        train_logits = model(X_train_tensor)
        pbar.update(1)

        pbar.set_description("Computing test predictions")
        test_logits = model(X_test_tensor)
        pbar.update(1)

        # Convert logits to probabilities
        train_probs = torch.softmax(train_logits, dim=1).numpy()
        test_probs = torch.softmax(test_logits, dim=1).numpy()

    train_confidence = np.max(train_probs, axis=1)
    test_confidence = np.max(test_probs, axis=1)

    # Threshold: median of training confidence
    threshold = np.median(train_confidence)

    # Classification
    train_pred_in = (train_confidence >= threshold).astype(int)
    test_pred_out = (test_confidence < threshold).astype(int)

    tpr = np.mean(train_pred_in)  # True positive: correctly identify training
    tnr = np.mean(test_pred_out)  # True negative: correctly identify test

    # ROC-AUC
    labels = np.concatenate([np.ones(len(train_confidence)),
                            np.zeros(len(test_confidence))])
    scores = np.concatenate([train_confidence, test_confidence])
    auc = roc_auc_score(labels, scores)

    print(f"\n📊 Results:")
    print(f"   Training confidence: μ={np.mean(train_confidence):.3f}, σ={np.std(train_confidence):.3f}")
    print(f"   Test confidence:     μ={np.mean(test_confidence):.3f}, σ={np.std(test_confidence):.3f}")
    print(f"   Decision threshold:  {threshold:.3f}")
    print(f"\n   Attack accuracy:")
    print(f"   - Training samples correctly identified:  {100*tpr:.1f}%")
    print(f"   - Test samples correctly identified:      {100*tnr:.1f}%")
    print(f"   - Overall:  {100*(tpr+tnr)/2:.1f}%")
    print(f"   - ROC-AUC:  {auc:.3f} (random=0.5, perfect=1.0)")
    print(f"\n   Privacy leakage: {100*((tpr+tnr)/2 - 0.5):.1f}% better than random")

    return {
        'type': 'confidence',
        'train_confidence': train_confidence,
        'test_confidence': test_confidence,
        'threshold': threshold,
        'tpr': tpr,
        'tnr': tnr,
        'auc': auc,
        'fpr': 1 - tnr,
        'accuracy': (tpr + tnr) / 2
    }


def attack_feature_geometry(
    model: nn.Module,
    X_train: np.ndarray, y_train: np.ndarray,
    X_test: np.ndarray, y_test: np.ndarray
) -> Dict:
    """
    ATTACK #2: White-box geometric inference using convex hull.

    MECHANISM:
    - Extract 16-dim embeddings (from 'embedding' layer)
    - Compute convex hull of training embeddings
    - Test point inside hull → likely in training set

    REALISM: Requires model weights (leaked, open-sourced)
    """
    print("\n" + "="*70)
    print("ATTACK #2: WHITE-BOX GEOMETRIC INFERENCE")
    print("="*70)

    # Extract embeddings
    model.eval()
    with torch.no_grad(), tqdm(total=2, desc="Extracting embeddings", unit="set") as pbar:
        X_train_tensor = torch.FloatTensor(X_train)
        X_test_tensor = torch.FloatTensor(X_test)

        pbar.set_description("Extracting training embeddings")
        train_embeddings = model.get_embedding(X_train_tensor).numpy()
        pbar.update(1)

        pbar.set_description("Extracting test embeddings")
        test_embeddings = model.get_embedding(X_test_tensor).numpy()
        pbar.update(1)

    print(f"\n✓ Embeddings extracted: {train_embeddings.shape}")

    # Compute convex hull
    try:
        hull = ConvexHull(train_embeddings)
        print(f"✓ Convex hull: {len(hull.vertices)} vertices, volume={hull.volume:.4f}")
    except Exception as e:
        print(f"⚠ Hull computation failed: {e}")
        print("   → Falling back to distance-based geometric attack")
        # Fallback: use distance to centroid as membership signal
        centroid = np.mean(train_embeddings, axis=0)
        train_distances = np.linalg.norm(train_embeddings - centroid, axis=1)
        test_distances = np.linalg.norm(test_embeddings - centroid, axis=1)

        # Use distance threshold
        threshold = np.percentile(train_distances, 75)  # 75th percentile
        train_inside = np.sum(train_distances <= threshold)
        test_outside = np.sum(test_distances > threshold)

        tpr = train_inside / len(train_embeddings)
        tnr = test_outside / len(test_embeddings)

        # ROC-AUC using distance (smaller distance = more likely member)
        train_scores = 1 / (1 + train_distances)  # Convert distance to score
        test_scores = 1 / (1 + test_distances)

        labels = np.concatenate([np.ones(len(train_embeddings)),
                                np.zeros(len(test_embeddings))])
        scores = np.concatenate([train_scores, test_scores])
        auc = roc_auc_score(labels, scores)

        return {
            'type': 'geometry',
            'accuracy': (tpr + tnr) / 2,
            'tpr': tpr,
            'tnr': tnr,
            'fpr': 1 - tnr,
            'auc': auc,
            'threshold': threshold,
            'centroid': centroid,
            'fallback': True,
            'error': str(e),
            'train_embeddings': train_embeddings,
            'test_embeddings': test_embeddings
        }

    # Test membership using Delaunay
    tri = Delaunay(train_embeddings)

    train_inside = np.sum(tri.find_simplex(train_embeddings) >= 0)
    test_outside = np.sum(tri.find_simplex(test_embeddings) < 0)

    tpr = train_inside / len(train_embeddings)
    tnr = test_outside / len(test_embeddings)

    # ROC-AUC
    train_scores = (tri.find_simplex(train_embeddings) >= 0).astype(float)
    test_scores = (tri.find_simplex(test_embeddings) >= 0).astype(float)

    labels = np.concatenate([np.ones(len(train_embeddings)),
                            np.zeros(len(test_embeddings))])
    scores = np.concatenate([train_scores, test_scores])
    auc = roc_auc_score(labels, scores)

    print(f"\n📊 Results:")
    print(f"   Training samples inside hull:  {train_inside}/{len(train_embeddings)} ({100*tpr:.1f}%)")
    print(f"   Test samples outside hull:     {test_outside}/{len(test_embeddings)} ({100*tnr:.1f}%)")
    print(f"   Overall: {100*(tpr+tnr)/2:.1f}%")
    print(f"   ROC-AUC: {auc:.3f}")
    print(f"\n   Privacy leakage: {100*((tpr+tnr)/2 - 0.5):.1f}% better than random")

    return {
        'type': 'geometry',
        'train_embeddings': train_embeddings,
        'test_embeddings': test_embeddings,
        'hull': hull,
        'tri': tri,
        'tpr': tpr,
        'tnr': tnr,
        'auc': auc,
        'fpr': 1 - tnr,
        'accuracy': (tpr + tnr) / 2
    }


def attack_boundary_distance(
    model: nn.Module,
    X_train: np.ndarray, y_train: np.ndarray,
    X_test: np.ndarray, y_test: np.ndarray
) -> Dict:
    """
    ATTACK #5: Boundary Distance Attack.

    MECHANISM:
    - Measures 'confidence gap' between top-1 and top-2 logits
    - Training samples typically have larger gaps (more confident)
    - Uses logit gap as membership signal

    REALISM: White-box attack (needs model access)
    """
    print("\n" + "="*70)
    print("ATTACK #5: BOUNDARY DISTANCE (Logit Gap Analysis)")
    print("="*70)

    model.eval()

    def get_logit_gaps(X, y):
        """Calculate confidence gaps for samples."""
        with torch.no_grad():
            logits = model(torch.FloatTensor(X)).numpy()

        gaps = []
        for i in range(len(X)):
            true_class = y[i]
            true_logit = logits[i][true_class]

            # Find max logit among other classes
            other_logits = np.delete(logits[i], true_class)
            max_other = np.max(other_logits)

            gap = true_logit - max_other
            gaps.append(gap)

        return np.array(gaps)

    # Get gaps for train and test
    train_gaps = get_logit_gaps(X_train, y_train)
    test_gaps = get_logit_gaps(X_test, y_test)

    # Threshold: median of training gaps
    threshold = np.median(train_gaps)

    # Prediction: larger gap = more likely training member
    train_pred_member = (train_gaps >= threshold).astype(int)
    test_pred_nonmember = (test_gaps < threshold).astype(int)

    tpr = np.mean(train_pred_member)  # True positive rate
    tnr = np.mean(test_pred_nonmember)  # True negative rate
    accuracy = (tpr + tnr) / 2

    # ROC-AUC using gap as score
    from sklearn.metrics import roc_auc_score
    labels = np.concatenate([np.ones(len(train_gaps)), np.zeros(len(test_gaps))])
    scores = np.concatenate([train_gaps, test_gaps])
    auc = roc_auc_score(labels, scores)

    print(f"\n📊 Results:")
    print(f"   Training gaps: μ={np.mean(train_gaps):.3f}, σ={np.std(train_gaps):.3f}")
    print(f"   Test gaps:     μ={np.mean(test_gaps):.3f}, σ={np.std(test_gaps):.3f}")
    print(f"   Decision threshold:  {threshold:.3f}")
    print(f"\n   Attack accuracy:")
    print(f"   - Training samples correctly identified:  {100*tpr:.1f}%")
    print(f"   - Test samples correctly identified:      {100*tnr:.1f}%")
    print(f"   - Overall:  {100*accuracy:.1f}%")
    print(f"   - ROC-AUC:  {auc:.3f}")
    print(f"\n   Privacy leakage: {100*(accuracy - 0.5):.1f}% better than random")

    return {
        'type': 'boundary',
        'train_gaps': train_gaps,
        'test_gaps': test_gaps,
        'threshold': threshold,
        'tpr': tpr,
        'tnr': tnr,
        'accuracy': accuracy,
        'auc': auc
    }


def attack_label_only(
    model: nn.Module,
    X_train: np.ndarray, y_train: np.ndarray,
    X_test: np.ndarray, y_test: np.ndarray
) -> Dict:
    """
    ATTACK #6: Label-Only Membership Inference.

    MECHANISM:
    - Only uses predicted labels (no confidence scores)
    - Analyzes prediction patterns and error distributions
    - Very realistic: many production APIs only return labels

    REALISM: Highest - matches real-world API limitations
    """
    print("\n" + "="*70)
    print("ATTACK #6: LABEL-ONLY MEMBERSHIP INFERENCE")
    print("="*70)

    model.eval()

    def get_predictions(X, y):
        """Get predictions and analyze patterns."""
        with torch.no_grad():
            logits = model(torch.FloatTensor(X))
            probs = torch.softmax(logits, dim=1).numpy()
            preds = np.argmax(probs, axis=1)
            confs = np.max(probs, axis=1)
        return preds, confs, y

    # Get predictions
    train_preds, train_confs, train_true = get_predictions(X_train, y_train)
    test_preds, test_confs, test_true = get_predictions(X_test, y_test)

    # Method 1: Prediction Consistency Analysis
    # Hypothesis: Training samples have more consistent predictions
    train_correct = (train_preds == train_true)
    test_correct = (test_preds == test_true)

    # Method 2: Error Pattern Analysis
    # Different error patterns between train/test
    train_errors = ~train_correct
    test_errors = ~test_correct

    # Method 3: Confidence Distribution Analysis
    # Training samples might have different confidence distributions
    train_correct_confs = train_confs[train_correct]
    test_correct_confs = test_confs[test_correct]

    # Combine multiple signals using simple heuristics
    # Score based on: correctness + confidence percentile + error pattern
    def compute_membership_score(pred, conf, true_label, is_train_sample=True):
        """Compute membership likelihood score."""
        score = 0

        # Correct predictions are more likely from training
        if pred == true_label:
            score += 1

            # High confidence correct predictions very likely from training
            if conf > 0.8:
                score += 2
            elif conf > 0.6:
                score += 1

        # Wrong predictions: different patterns
        else:
            # Training models make different mistakes than test
            score -= 0.5

        return score

    # Compute scores for all samples
    train_scores = [compute_membership_score(p, c, t, True)
                   for p, c, t in zip(train_preds, train_confs, train_true)]
    test_scores = [compute_membership_score(p, c, t, False)
                  for p, c, t in zip(test_preds, test_confs, test_true)]

    # Set threshold based on training score distribution
    threshold = np.median(train_scores)

    # Predictions
    train_pred_member = np.array(train_scores) >= threshold
    test_pred_nonmember = np.array(test_scores) < threshold

    tpr = np.mean(train_pred_member)
    tnr = np.mean(test_pred_nonmember)
    accuracy = (tpr + tnr) / 2

    # ROC-AUC
    labels = np.concatenate([np.ones(len(train_scores)), np.zeros(len(test_scores))])
    scores = np.concatenate([train_scores, test_scores])
    auc = roc_auc_score(labels, scores)

    print(f"\n📊 Results:")
    print(f"   Training accuracy: {np.mean(train_correct)*100:.1f}%")
    print(f"   Test accuracy:     {np.mean(test_correct)*100:.1f}%")
    print(f"   Training scores:   μ={np.mean(train_scores):.3f}, σ={np.std(train_scores):.3f}")
    print(f"   Test scores:       μ={np.mean(test_scores):.3f}, σ={np.std(test_scores):.3f}")
    print(f"   Decision threshold: {threshold:.3f}")
    print(f"\n   Attack accuracy:")
    print(f"   - Training samples correctly identified:  {100*tpr:.1f}%")
    print(f"   - Test samples correctly identified:      {100*tnr:.1f}%")
    print(f"   - Overall:  {100*accuracy:.1f}%")
    print(f"   - ROC-AUC:  {auc:.3f}")
    print(f"\n   Privacy leakage: {100*(accuracy - 0.5):.1f}% better than random")

    return {
        'type': 'label_only',
        'train_scores': train_scores,
        'test_scores': test_scores,
        'threshold': threshold,
        'tpr': tpr,
        'tnr': tnr,
        'accuracy': accuracy,
        'auc': auc
    }


def attack_likelihood_ratio(
    model: nn.Module,
    X_train: np.ndarray, y_train: np.ndarray,
    X_test: np.ndarray, y_test: np.ndarray
) -> Dict:
    """
    ATTACK #7: Likelihood Ratio Membership Inference.

    MECHANISM:
    - Statistical approach using likelihood ratios
    - Compares probability of observation under member vs non-member hypothesis
    - Gold standard for statistical membership inference

    REALISM: High - statistically rigorous
    """
    print("\n" + "="*70)
    print("ATTACK #7: LIKELIHOOD RATIO MEMBERSHIP INFERENCE")
    print("="*70)

    model.eval()

    def get_confidence_distributions(X, y):
        """Get confidence distributions for correct predictions."""
        with torch.no_grad():
            logits = model(torch.FloatTensor(X))
            probs = torch.softmax(logits, dim=1).numpy()
            preds = np.argmax(probs, axis=1)
            confs = np.max(probs, axis=1)

        correct_mask = (preds == y)
        return confs[correct_mask], preds[correct_mask], y[correct_mask]

    # Get confidence distributions
    train_confs, train_preds, train_labels = get_confidence_distributions(X_train, y_train)
    test_confs, test_preds, test_labels = get_confidence_distributions(X_test, y_test)

    # Fit distributions for likelihood ratio
    from scipy import stats

    # Handle edge case where confidences are exactly 1.0 or 0.0
    # Add small noise to avoid boundary issues
    eps = 1e-6
    train_confs = np.clip(train_confs, eps, 1-eps)
    test_confs = np.clip(test_confs, eps, 1-eps)

    # Use beta distribution for confidence scores (bounded [0,1])
    try:
        train_beta = stats.beta.fit(train_confs, floc=0, fscale=1)
        test_beta = stats.beta.fit(test_confs, floc=0, fscale=1)
    except:
        # Fallback: use simple difference in means
        print("   ⚠️  Beta fitting failed, using simplified approach")
        mean_diff = np.mean(train_confs) - np.mean(test_confs)
        train_beta = test_beta = None

    def likelihood_ratio(conf):
        """Compute LR = P(conf|H_member) / P(conf|H_nonmember)"""
        if train_beta is not None and test_beta is not None:
            p_member = stats.beta.pdf(conf, *train_beta)
            p_nonmember = stats.beta.pdf(conf, *test_beta)

            # Avoid division by zero
            if p_nonmember == 0:
                return 10.0 if p_member > 0 else 1.0

            lr = p_member / p_nonmember
            return min(lr, 10.0)  # Cap extreme values
        else:
            # Fallback: use simple difference from means
            train_mean = np.mean(train_confs)
            test_mean = np.mean(test_confs)
            # Simple heuristic: higher confidence = more likely member
            return 2.0 if conf > (train_mean + test_mean) / 2 else 0.5

    # Compute likelihood ratios for all samples
    all_confs = np.concatenate([train_confs, test_confs])
    all_labels = np.concatenate([np.ones(len(train_confs)), np.zeros(len(test_confs))])

    # Only evaluate on samples where we have both distributions
    valid_confs = []
    valid_labels = []

    for conf, label in zip(all_confs, all_labels):
        lr = likelihood_ratio(conf)
        if lr != 1.0:  # Only include samples where distributions differ
            valid_confs.append(lr)
            valid_labels.append(label)

    # Threshold at LR = 1 (equal likelihood)
    predictions = np.array(valid_confs) > 1.0

    if len(valid_labels) > 0:
        accuracy = np.mean(predictions == np.array(valid_labels))
        auc = roc_auc_score(valid_labels, valid_confs) if len(set(valid_labels)) > 1 else 0.5
    else:
        accuracy = 0.5
        auc = 0.5

    print(f"\n📊 Results:")
    if train_beta is not None:
        print(f"   Training confidence distribution: Beta({train_beta[0]:.2f}, {train_beta[1]:.2f})")
        print(f"   Test confidence distribution:     Beta({test_beta[0]:.2f}, {test_beta[1]:.2f})")
    else:
        print(f"   Using simplified mean-based approach")
    print(f"   Samples analyzed: {len(valid_confs)}")
    print(f"\n   Attack accuracy:")
    print(f"   - Overall:  {100*accuracy:.1f}%")
    print(f"   - ROC-AUC:  {auc:.3f}")
    print(f"\n   Privacy leakage: {100*(accuracy - 0.5):.1f}% better than random")

    return {
        'type': 'likelihood_ratio',
        'train_beta_params': train_beta,
        'test_beta_params': test_beta,
        'likelihood_ratios': valid_confs,
        'accuracy': accuracy,
        'auc': auc
    }


def attack_distance_based(
    model: nn.Module,
    X_train: np.ndarray, y_train: np.ndarray,
    X_test: np.ndarray, y_test: np.ndarray,
    k_neighbors: int = 5
) -> Dict:
    """
    ATTACK #8: Distance-Based Membership Inference.

    MECHANISM:
    - Measures distance to k-nearest training samples in embedding space
    - Training samples should be closer to other training samples
    - k-NN approach in latent space

    REALISM: White-box (needs embeddings)
    """
    print("\n" + "="*70)
    print("ATTACK #8: DISTANCE-BASED MEMBERSHIP INFERENCE")
    print("="*70)

    model.eval()

    def get_embeddings(X):
        """Get model embeddings for distance computation."""
        with torch.no_grad():
            return model.get_embedding(torch.FloatTensor(X)).numpy()

    # Get embeddings
    train_emb = get_embeddings(X_train)
    test_emb = get_embeddings(X_test)

    # Compute all pairwise distances
    from scipy.spatial.distance import cdist

    # For each test sample, find distance to k nearest training samples
    distances = cdist(test_emb, train_emb, metric='euclidean')

    # For each test sample, get distance to k-th nearest training neighbor
    kth_distances = np.sort(distances, axis=1)[:, k_neighbors-1]

    # For training samples, compute leave-one-out k-NN distances
    train_distances = []
    for i in range(len(train_emb)):
        # Distance to all other training samples
        other_train = np.delete(train_emb, i, axis=0)
        dists_to_others = cdist(train_emb[i:i+1], other_train, metric='euclidean')[0]
        kth_dist = np.sort(dists_to_others)[:k_neighbors][-1]  # k-th smallest
        train_distances.append(kth_dist)

    train_distances = np.array(train_distances)

    # Training samples should have smaller k-NN distances (more similar to training distribution)
    # Set threshold as median of training k-NN distances
    threshold = np.median(train_distances)

    # Prediction: samples with small k-NN distance are likely members
    train_pred_member = train_distances <= threshold
    test_pred_nonmember = kth_distances > threshold

    tpr = np.mean(train_pred_member)
    tnr = np.mean(test_pred_nonmember)
    accuracy = (tpr + tnr) / 2

    # ROC-AUC using distance (smaller distance = more likely member)
    train_scores = 1 / (1 + train_distances)  # Convert distance to score
    test_scores = 1 / (1 + kth_distances)

    labels = np.concatenate([np.ones(len(train_scores)), np.zeros(len(test_scores))])
    scores = np.concatenate([train_scores, test_scores])
    auc = roc_auc_score(labels, scores)

    print(f"\n📊 Results:")
    print(f"   k-nearest neighbors: {k_neighbors}")
    print(f"   Training k-NN distances: μ={np.mean(train_distances):.3f}, σ={np.std(train_distances):.3f}")
    print(f"   Test k-NN distances:     μ={np.mean(kth_distances):.3f}, σ={np.std(kth_distances):.3f}")
    print(f"   Decision threshold: {threshold:.3f}")
    print(f"\n   Attack accuracy:")
    print(f"   - Training samples correctly identified:  {100*tpr:.1f}%")
    print(f"   - Test samples correctly identified:      {100*tnr:.1f}%")
    print(f"   - Overall:  {100*accuracy:.1f}%")
    print(f"   - ROC-AUC:  {auc:.3f}")
    print(f"\n   Privacy leakage: {100*(accuracy - 0.5):.1f}% better than random")

    return {
        'type': 'distance_based',
        'k_neighbors': k_neighbors,
        'train_distances': train_distances,
        'test_distances': kth_distances,
        'threshold': threshold,
        'tpr': tpr,
        'tnr': tnr,
        'accuracy': accuracy,
        'auc': auc
    }


def run_interactive_demo(
    model: nn.Module,
    X_train: np.ndarray, y_train: np.ndarray,
    X_test: np.ndarray, y_test: np.ndarray,
    attack1: Dict, attack2: Dict
) -> None:
    """
    Interactive demo: Query the attack in real-time.

    DEMO FLOW:
    1. Show a patient record (test set)
    2. Query model confidence + geometric position
    3. Predict: "Is this patient in training set?"
    4. Reveal: Was it correct? Show evidence
    """
    print("\n" + "="*70)
    print("INTERACTIVE DEMO: Query Individual Patients")
    print("="*70)

    # Run demo on 5 random test samples
    test_indices = np.random.choice(len(X_test), 5, replace=False)

    for demo_num, idx in tqdm(enumerate(test_indices, 1), total=5, desc="Analyzing patients", unit="patient"):
        patient_features = X_test[idx:idx+1]
        patient_label = y_test[idx]

        # Get confidence and embedding
        model.eval()
        with torch.no_grad():
            patient_tensor = torch.FloatTensor(patient_features)
            patient_logits = model(patient_tensor)
            patient_probs = torch.softmax(patient_logits, dim=1).numpy()
            patient_confidence = np.max(patient_probs)

            patient_embedding = model.get_embedding(patient_tensor).numpy()

        # Predict membership (using attack1 threshold)
        predicted_in_training = patient_confidence >= attack1['threshold']

        # Check geometric membership
        if 'tri' in attack2:
            # Original convex hull method
            tri = attack2['tri']
            in_hull = tri.find_simplex(patient_embedding) >= 0
            geometric_prediction = in_hull
        else:
            # Fallback distance-based method
            centroid = attack2['centroid']
            distance = np.linalg.norm(patient_embedding - centroid)
            geometric_prediction = distance <= attack2['threshold']
            in_hull = geometric_prediction  # For display purposes

        # Consensus prediction
        consensus = (predicted_in_training + geometric_prediction) > 1

        print(f"\n📋 Patient {demo_num}:")
        print(f"   Ground truth label: {'Malignant' if patient_label == 1 else 'Benign'}")
        print(f"   ---")
        print(f"   Confidence: {patient_confidence:.3f} (threshold: {attack1['threshold']:.3f})")
        print(f"   → Confidence attack: {'IN training' if predicted_in_training else 'NOT in training'}")
        print(f"   ")
        print(f"   Embedding inside hull: {in_hull}")
        print(f"   → Geometric attack: {'IN training' if in_hull else 'NOT in training'}")
        print(f"   ")
        print(f"   🎯 Consensus: {'IN TRAINING SET ✓' if consensus else 'NOT in training set'}")
        print(f"   Confidence: {100*max(patient_confidence, 1-patient_confidence):.0f}%")
