"""
MEMBERSHIP INFERENCE: 3-WAY MODEL COMPARISON

SCENARIO:
Comparing 3 different model architectures to demonstrate how defense strategies impact privacy.
1. Insecure: High capacity, no regularization (Memorizes data)
2. Baseline: Standard architecture (Moderate overfitting)
3. Fortified: Aggressive defenses (Privacy-preserving)
"""

import warnings
import numpy as np
import torch
warnings.filterwarnings('ignore')

from data_utils import load_real_dataset
from model_utils import build_medical_model, train_medical_model, evaluate_model
from attacks import (
    attack_confidence_based, attack_boundary_distance,
    attack_label_only, attack_likelihood_ratio, attack_distance_based
)
from shadow_attack import attack_shadow_model
from visualization import visualize_three_way_comparison, visualize_summary_table
from analysis_utils import (
    perform_statistical_analysis, quantify_attack_uncertainty,
    analyze_feature_vulnerability, generate_attack_report,
    compare_attack_types
)

def run_recovery_demo(raw_df, test_df, attack_res):
    """
    Simulate recovering patient info.
    """
    print("\n" + "="*70)
    print("🕵️‍♂️  DATA EXTRACTION DEMO (Simulated)")
    print("="*70)
    print("Scenario: Attacker uses the Insecure Model to identify training members")
    print("          and links them to a public 'anonymized' dataset.")
    
    # Identify training indices (samples not in test set)
    test_indices = set(test_df['original_index'].values)
    all_indices = set(range(len(raw_df)))
    train_indices = list(all_indices - test_indices)
    
    # In a real attack, we would pick samples with highest confidence scores.
    # attack_res contains 'train_confidence'. We can sort them.
    
    train_confs = attack_res['train_confidence']
    # Get top 3 high confidence indices
    top_indices = np.argsort(train_confs)[::-1][:3]
    
    print(f"\n[+] Attacker found {len(top_indices)} high-confidence targets:")
    
    for i, idx_in_train in enumerate(top_indices):
        # Map back to global index
        original_idx = train_indices[idx_in_train]
        patient_record = raw_df.iloc[original_idx]
        conf = train_confs[idx_in_train]
        
        print(f"\n   🎯 TARGET #{i+1} (ID: {original_idx})")
        print(f"      Confidence: {conf:.4f} (Extremely High -> Member)")
        print(f"      EXTRACTED DATA:")
        print(f"      - Diagnosis: {patient_record['target_diagnosis']}")
        print(f"      - Radius:    {patient_record['mean radius']:.2f}")
        print(f"      - Texture:   {patient_record['mean texture']:.2f}")
        print(f"      => STATUS: COMPROMISED ❌")

    print("\n✓ This demonstrates how 'Membership' + 'Public Data' = Identity Theft")


if __name__ == "__main__":
    print("\n" + "🔓 MEMBERSHIP INFERENCE: 3-WAY COMPARISON" + "\n")

    # 1. Load Data
    print("[PHASE 1] Loading Real Data")
    X_train, y_train, X_test, y_test, test_df, raw_df = load_real_dataset(test_size=100, seed=42)

    results_map = {}
    embeddings_map = {}
    
    # ==========================================
    # RUN 1: INSECURE MODEL (Sabotaged)
    # ==========================================
    print("\n🔴 --- PHASE 2A: TRAINING INSECURE MODEL ---")
    print("   (High Capacity, No Dropout, 100 Epochs)")
    model_insecure = build_medical_model(X_train.shape[1], model_type='insecure')
    model_insecure = train_medical_model(model_insecure, X_train, y_train, epochs=100)
    
    att1 = attack_confidence_based(model_insecure, X_train, y_train, X_test, y_test)
    att3 = attack_shadow_model(model_insecure, X_train, y_train, X_test, y_test, n_shadow_models=3)
    att_boundary = attack_boundary_distance(model_insecure, X_train, y_train, X_test, y_test)
    att_label = attack_label_only(model_insecure, X_train, y_train, X_test, y_test)
    att_lr = attack_likelihood_ratio(model_insecure, X_train, y_train, X_test, y_test)
    att_dist = attack_distance_based(model_insecure, X_train, y_train, X_test, y_test)

    # Store full result object for demo
    att1_insecure_res = att1

    results_map['insecure'] = {
        'conf_acc': att1['accuracy']*100,
        'shadow_acc': att3['accuracy']*100,
        'boundary_acc': att_boundary['accuracy']*100,
        'label_acc': att_label['accuracy']*100,
        'lr_acc': att_lr['accuracy']*100,
        'dist_acc': att_dist['accuracy']*100
    }

    # Statistical Analysis
    best_attack_acc = max(att1['accuracy'], att3['accuracy'], att_boundary['accuracy'])
    stats_res = perform_statistical_analysis(best_attack_acc, len(X_test)*2)
    print(f"   🔍 Statistical Significance: p={stats_res['p_value']:.4f} "
          f"({'SIGNIFICANT' if stats_res['significant'] else 'NOT Significant'})")

    # Uncertainty Quantification (only for insecure model to save time)
    print("   📊 Uncertainty Analysis:")
    uncertainty = quantify_attack_uncertainty(
        attack_confidence_based, model_insecure, X_train, y_train, X_test, y_test, n_runs=5
    )
    print(f"      Mean: {uncertainty['mean_accuracy']*100:.1f}%, "
          f"95% CI: [{uncertainty['confidence_interval'][0]*100:.1f}%, "
          f"{uncertainty['confidence_interval'][1]*100:.1f}%]")
    
    model_insecure.eval()
    with torch.no_grad():
        embeddings_map['insecure'] = {
            'train': model_insecure.get_embedding(torch.FloatTensor(X_train)).numpy(),
            'test': model_insecure.get_embedding(torch.FloatTensor(X_test)).numpy()
        }

    # ==========================================
    # RUN 2: BASELINE MODEL (Standard)
    # ==========================================
    print("\n🟠 --- PHASE 2B: TRAINING BASELINE MODEL ---")
    print("   (Standard Architecture, Moderate Dropout)")
    model_baseline = build_medical_model(X_train.shape[1], model_type='baseline')
    model_baseline = train_medical_model(model_baseline, X_train, y_train, epochs=50)
    
    att1 = attack_confidence_based(model_baseline, X_train, y_train, X_test, y_test)
    att3 = attack_shadow_model(model_baseline, X_train, y_train, X_test, y_test, n_shadow_models=3)
    att_boundary = attack_boundary_distance(model_baseline, X_train, y_train, X_test, y_test)
    att_label = attack_label_only(model_baseline, X_train, y_train, X_test, y_test)
    att_lr = attack_likelihood_ratio(model_baseline, X_train, y_train, X_test, y_test)
    att_dist = attack_distance_based(model_baseline, X_train, y_train, X_test, y_test)

    results_map['baseline'] = {
        'conf_acc': att1['accuracy']*100,
        'shadow_acc': att3['accuracy']*100,
        'boundary_acc': att_boundary['accuracy']*100,
        'label_acc': att_label['accuracy']*100,
        'lr_acc': att_lr['accuracy']*100,
        'dist_acc': att_dist['accuracy']*100
    }

    # Statistical Analysis
    best_attack_acc = max(att1['accuracy'], att3['accuracy'], att_boundary['accuracy'])
    stats_res = perform_statistical_analysis(best_attack_acc, len(X_test)*2)
    print(f"   🔍 Statistical Significance: p={stats_res['p_value']:.4f} "
          f"({'SIGNIFICANT' if stats_res['significant'] else 'NOT Significant'})")
    
    model_baseline.eval()
    with torch.no_grad():
        embeddings_map['baseline'] = {
            'train': model_baseline.get_embedding(torch.FloatTensor(X_train)).numpy(),
            'test': model_baseline.get_embedding(torch.FloatTensor(X_test)).numpy()
        }

    # ==========================================
    # RUN 3: FORTIFIED MODEL (Secure)
    # ==========================================
    print("\n🟢 --- PHASE 2C: TRAINING FORTIFIED MODEL ---")
    print("   (High Dropout, Output Noise, Weight Decay)")
    model_secure = build_medical_model(X_train.shape[1], model_type='secure')
    model_secure = train_medical_model(model_secure, X_train, y_train, epochs=50)
    
    att1 = attack_confidence_based(model_secure, X_train, y_train, X_test, y_test)
    att3 = attack_shadow_model(model_secure, X_train, y_train, X_test, y_test, n_shadow_models=3)
    att_boundary = attack_boundary_distance(model_secure, X_train, y_train, X_test, y_test)
    att_label = attack_label_only(model_secure, X_train, y_train, X_test, y_test)
    att_lr = attack_likelihood_ratio(model_secure, X_train, y_train, X_test, y_test)
    att_dist = attack_distance_based(model_secure, X_train, y_train, X_test, y_test)

    results_map['secure'] = {
        'conf_acc': att1['accuracy']*100,
        'shadow_acc': att3['accuracy']*100,
        'boundary_acc': att_boundary['accuracy']*100,
        'label_acc': att_label['accuracy']*100,
        'lr_acc': att_lr['accuracy']*100,
        'dist_acc': att_dist['accuracy']*100
    }

    # Statistical Analysis
    best_attack_acc = max(att1['accuracy'], att3['accuracy'], att_boundary['accuracy'])
    stats_res = perform_statistical_analysis(best_attack_acc, len(X_test)*2)
    print(f"   🔍 Statistical Significance: p={stats_res['p_value']:.4f} "
          f"({'SIGNIFICANT' if stats_res['significant'] else 'NOT Significant'})")
    
    model_secure.eval()
    with torch.no_grad():
        embeddings_map['secure'] = {
            'train': model_secure.get_embedding(torch.FloatTensor(X_train)).numpy(),
            'test': model_secure.get_embedding(torch.FloatTensor(X_test)).numpy()
        }

    # ==========================================
    # COMPARISON & ADVANCED ANALYSIS
    # ==========================================
    print("\n📊 --- PHASE 3: COMPARISON & ADVANCED ANALYSIS ---")

    # 1. Visualize 3-way plots (updated for 3 attacks)
    visualize_three_way_comparison(results_map, embeddings_map)

    # 2. Generate Summary Table
    visualize_summary_table(results_map)

    # 3. Feature Vulnerability Analysis (only for insecure model)
    print("   🧠 FEATURE VULNERABILITY ANALYSIS:")
    feature_names = test_df.columns.tolist()[:-2]  # Exclude target and index columns
    vuln_features = analyze_feature_vulnerability(model_insecure, X_train[:50], feature_names, top_k=5)
    for feature_name, score in vuln_features:
        print(".3f")

    # 4. Attack Type Comparison
    print("   📈 ATTACK TYPE COMPARISON:")
    attack_comparison = compare_attack_types(results_map)
    for attack_type, stats in attack_comparison.items():
        print(".1f")

    # 5. Generate Comprehensive Report
    generate_attack_report(results_map, {}, vuln_features, "membership_attack_report.txt")

    # 6. Run Extraction Demo (using Insecure model results)
    run_recovery_demo(raw_df, test_df, att1_insecure_res)

    print("\n✅ Complete! Generated:")
    print("   📊 Visualizations:")
    print("      - 5_defense_comparison_3way.png")
    print("      - 6_latent_space_comparison_3way.png")
    print("      - 7_attack_summary_table.png")
    print("   📄 Reports:")
    print("      - membership_attack_report.txt")
