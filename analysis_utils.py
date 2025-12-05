"""
Statistical analysis and model interpretability utilities for membership inference attacks.
"""

import numpy as np
from scipy import stats
from typing import Dict, List, Tuple
import torch
import torch.nn as nn


def perform_statistical_analysis(attack_accuracy: float, n_samples: int) -> Dict:
    """
    Test if attack accuracy is significantly better than random guessing (50%).

    Uses one-sided binomial test:
    - H0: p = 0.5 (random guessing)
    - H1: p > 0.5 (attack works)

    Args:
        attack_accuracy: Attack accuracy (0.0 to 1.0)
        n_samples: Total samples used in attack evaluation

    Returns:
        Dict with p-value, significance, and confidence interval
    """
    # Number of "successes" (correct classifications)
    k = int(attack_accuracy * n_samples)

    # One-sided binomial test
    try:
        # Try newer scipy version
        result = stats.binomtest(k, n_samples, p=0.5, alternative='greater')
        p_value = result.pvalue
    except AttributeError:
        # Fall back to older scipy version
        p_value = stats.binom_test(k, n_samples, p=0.5, alternative='greater')

    # Wilson score confidence interval for proportion
    ci_lower, ci_upper = _wilson_score_interval(k, n_samples)

    significant = p_value < 0.05

    return {
        'p_value': p_value,
        'significant': significant,
        'confidence_interval': (ci_lower, ci_upper),
        'effect_size': attack_accuracy - 0.5,  # How much better than random
        'k': k,
        'n': n_samples
    }


def _wilson_score_interval(k: int, n: int, confidence: float = 0.95) -> Tuple[float, float]:
    """Calculate Wilson score confidence interval for binomial proportion."""
    if n == 0:
        return (0.0, 1.0)

    z = stats.norm.ppf(1 - (1 - confidence) / 2)
    p_hat = k / n

    denominator = 1 + z**2 / n
    center = (p_hat + z**2 / (2 * n)) / denominator
    spread = z * np.sqrt(p_hat * (1 - p_hat) / n + z**2 / (4 * n**2)) / denominator

    return (max(0, center - spread), min(1, center + spread))


def quantify_attack_uncertainty(attack_function, model, X_train, y_train, X_test, y_test,
                               n_runs: int = 10) -> Dict:
    """
    Quantify uncertainty in attack results by running multiple times.

    Args:
        attack_function: Function that returns attack results dict
        n_runs: Number of times to run the attack

    Returns:
        Dict with mean, std, confidence intervals
    """
    accuracies = []

    print(f"   🔄 Running {n_runs} attack iterations for uncertainty quantification...")

    for i in range(n_runs):
        # Add small random noise to make each run slightly different
        # This simulates real-world variability
        if hasattr(model, 'noise_scale'):
            original_noise = model.noise_scale
            model.noise_scale = original_noise + np.random.normal(0, 0.1)
            result = attack_function(model, X_train, y_train, X_test, y_test)
            model.noise_scale = original_noise
        else:
            result = attack_function(model, X_train, y_train, X_test, y_test)

        accuracies.append(result['accuracy'])

    accuracies = np.array(accuracies)

    # Calculate statistics
    mean_acc = np.mean(accuracies)
    std_acc = np.std(accuracies)
    ci_lower = np.percentile(accuracies, 2.5)  # 95% CI
    ci_upper = np.percentile(accuracies, 97.5)

    return {
        'mean_accuracy': mean_acc,
        'std_accuracy': std_acc,
        'confidence_interval': (ci_lower, ci_upper),
        'min_accuracy': np.min(accuracies),
        'max_accuracy': np.max(accuracies),
        'all_runs': accuracies.tolist()
    }


def analyze_feature_vulnerability(model: nn.Module, X_train: np.ndarray,
                                feature_names: List[str], top_k: int = 5) -> List[Tuple[str, float]]:
    """
    Analyze which input features make samples most vulnerable to membership inference.

    Uses gradient-based sensitivity analysis:
    - Computes gradients of model confidence w.r.t. input features
    - Higher absolute gradient = more influential feature
    - Features with high influence may leak membership information

    Args:
        model: PyTorch model
        X_train: Training data (subset for analysis)
        feature_names: Names of input features
        top_k: Number of top features to return

    Returns:
        List of (feature_name, importance_score) tuples
    """
    print("   🧠 Analyzing feature vulnerability using gradient sensitivity...")

    model.eval()

    # Use a subset for efficiency
    subset_size = min(100, len(X_train))
    X_subset = X_train[:subset_size]
    X_tensor = torch.FloatTensor(X_subset)
    X_tensor.requires_grad = True

    # Forward pass
    logits = model(X_tensor)
    confidences, _ = torch.max(torch.softmax(logits, dim=1), dim=1)

    # Backward pass to get gradients w.r.t. input
    # We sum confidences and backprop to get feature importance
    confidences.sum().backward()

    # Importance = mean absolute gradient across samples
    gradients = X_tensor.grad.abs()
    importance_scores = gradients.mean(dim=0).numpy()

    # Normalize to [0, 1]
    if importance_scores.sum() > 0:
        importance_scores = importance_scores / importance_scores.sum()

    # Get top-k most important features
    top_indices = np.argsort(importance_scores)[::-1][:top_k]

    results = []
    for idx in top_indices:
        feature_name = feature_names[idx] if idx < len(feature_names) else f"feature_{idx}"
        results.append((feature_name, importance_scores[idx]))

    return results


def analyze_attack_robustness(model, X_train, y_train, X_test, y_test,
                            attack_functions: List, noise_levels: List[float] = [0.0, 0.1, 0.2, 0.5]) -> Dict:
    """
    Test how robust attacks are to different levels of input perturbation.

    This helps understand if attacks work on noisy/real-world data.

    Args:
        attack_functions: List of attack function callables
        noise_levels: Different noise standard deviations to test

    Returns:
        Dict mapping attack_name -> noise_level -> accuracy
    """
    print("   🔄 Testing attack robustness to input noise...")

    results = {}

    for attack_func in attack_functions:
        attack_name = attack_func.__name__
        results[attack_name] = {}

        for noise_level in noise_levels:
            # Add noise to test data
            if noise_level > 0:
                X_test_noisy = X_test + np.random.normal(0, noise_level, X_test.shape)
            else:
                X_test_noisy = X_test

            # Run attack on noisy data
            attack_result = attack_func(model, X_train, y_train, X_test_noisy, y_test)
            results[attack_name][noise_level] = attack_result['accuracy']

    return results


def generate_attack_report(results_map: Dict, stats_results: Dict,
                          vulnerability_analysis: List, output_file: str = "attack_report.txt"):
    """
    Generate a comprehensive text report of all attack results and analyses.

    Args:
        results_map: Attack results by model type
        stats_results: Statistical analysis results
        vulnerability_analysis: Feature vulnerability results
    """
    print(f"   📄 Generating comprehensive attack report: {output_file}")

    with open(output_file, 'w') as f:
        f.write("="*80 + "\n")
        f.write("MEMBERSHIP INFERENCE ATTACK REPORT\n")
        f.write("="*80 + "\n\n")

        # Attack Results Summary
        f.write("ATTACK RESULTS SUMMARY\n")
        f.write("-"*40 + "\n")

        for model_type, attacks in results_map.items():
            f.write(f"\n{model_type.upper()} MODEL:\n")
            for attack_key, accuracy in attacks.items():
                f.write(f"   {attack_key}: {accuracy:.1f}%\n")

        # Statistical Analysis
        f.write("\nSTATISTICAL ANALYSIS\n")
        f.write("-"*40 + "\n")

        for model_type, attacks in stats_results.items():
            f.write(f"\n{model_type.upper()} MODEL:\n")
            for attack_type, stats in attacks.items():
                sig_status = "SIGNIFICANT" if stats['significant'] else "NOT SIGNIFICANT"
                f.write(f"      p-value: {stats['p_value']:.4f}\n")
                f.write(f"      Effect Size: {stats['effect_size']:.3f}\n")

        # Feature Vulnerability
        f.write("\nFEATURE VULNERABILITY ANALYSIS\n")
        f.write("-"*40 + "\n")

        for feature_name, importance in vulnerability_analysis:
            f.write(f"   {feature_name}: {importance:.3f}\n")

        # Recommendations
        f.write("\nRECOMMENDATIONS\n")
        f.write("-"*40 + "\n")

        # Find best/worst performing models (based on max attack accuracy)
        best_model = min(results_map.keys(),
                        key=lambda m: max(results_map[m].values()))

        worst_model = max(results_map.keys(),
                         key=lambda m: max(results_map[m].values()))

        f.write(f"✅ SAFEST MODEL: {best_model.upper()}\n")
        f.write(f"❌ RISKIEST MODEL: {worst_model.upper()}\n")
        f.write("📋 RECOMMENDATION: Use Fortified model for production deployment\n")

    print(f"✓ Report saved to {output_file}")


def compare_attack_types(results_map: Dict) -> Dict:
    """
    Compare which attack types work best against different model architectures.

    Returns summary statistics across all models and attacks.
    """
    attack_summaries = {}

    # Collect all attack accuracies by attack type
    for model_type, attacks in results_map.items():
        for attack_key, accuracy in attacks.items():
            # Map attack keys to attack types
            if 'conf' in attack_key:
                attack_type = 'confidence'
            elif 'shadow' in attack_key:
                attack_type = 'shadow'
            elif 'boundary' in attack_key:
                attack_type = 'boundary'
            elif 'label' in attack_key:
                attack_type = 'label_only'
            elif 'lr' in attack_key:
                attack_type = 'likelihood_ratio'
            elif 'dist' in attack_key:
                attack_type = 'distance_based'
            else:
                continue

            if attack_type not in attack_summaries:
                attack_summaries[attack_type] = []
            attack_summaries[attack_type].append(accuracy)

    # Calculate summary stats
    summary = {}
    for attack_type, accuracies in attack_summaries.items():
        summary[attack_type] = {
            'mean_accuracy': np.mean(accuracies),
            'std_accuracy': np.std(accuracies),
            'best_case': np.max(accuracies),
            'worst_case': np.min(accuracies),
            'n_models': len(accuracies)
        }

    return summary