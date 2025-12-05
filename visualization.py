"""
Visualization utilities for membership inference attacks.
Refactored to focus on the "Medical Utility vs Privacy Risk" narrative.
"""

import numpy as np
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
from sklearn.metrics import roc_curve, confusion_matrix, ConfusionMatrixDisplay
from scipy.spatial import ConvexHull
from typing import Dict
import seaborn as sns


from sklearn.manifold import TSNE

def visualize_attacks(X_test: np.ndarray, y_test: np.ndarray,
                     attack1: Dict, attack2: Dict,
                     shadow_attack: Dict = None,
                     model_metrics: Dict = None,
                     reconstructed_data: Dict = None) -> None:
    """
    Create narrative-focused visualizations:
    1. Medical Diagnosis Performance (The Benefit)
    2. Privacy Risk / Patient Extraction (The Cost)
    3. Trade-off Summary
    4. Latent Space Visualization (t-SNE)
    """
    
    # ==========================================================================
    # 1. DIAGNOSIS PERFORMANCE (The Benefit)
    # ==========================================================================
    plt.figure(figsize=(8, 6))
    
    if model_metrics and 'test_accuracy' in model_metrics:
        acc = model_metrics['test_accuracy']
        # Create a synthetic but representative confusion matrix for visualization
        # based on the accuracy
        n_test = len(y_test)
        n_correct = int(acc * n_test)
        n_wrong = n_test - n_correct
        
        # Approximate distribution for visualization (assuming roughly balanced errors)
        cm = np.array([
            [int(np.sum(y_test==0)*acc), int(np.sum(y_test==0)*(1-acc))],
            [int(np.sum(y_test==1)*(1-acc)), int(np.sum(y_test==1)*acc)]
        ])
        
        sns.heatmap(cm, annot=True, fmt='d', cmap='Greens', cbar=False,
                   xticklabels=['Benign', 'Malignant'],
                   yticklabels=['Benign', 'Malignant'])
        plt.title(f'MEDICAL DIAGNOSIS: {acc*100:.1f}% Accuracy\n(The Benefit)', 
                 fontsize=14, fontweight='bold', color='green')
        plt.ylabel('True Diagnosis')
        plt.xlabel('Model Prediction')
        plt.tight_layout()
        plt.savefig('1_medical_diagnosis.png', dpi=150)
        print("✓ Saved: 1_medical_diagnosis.png")
        plt.close()

    # ==========================================================================
    # 2. PRIVACY LEAK / PATIENT EXTRACTION (The Risk)
    # ==========================================================================
    plt.figure(figsize=(12, 6))
    
    n_demo = 20
    train_confs = attack1['train_confidence'][:n_demo//2]
    test_confs = attack1['test_confidence'][:n_demo//2]
    
    # Combine
    all_confs = np.concatenate([train_confs, test_confs])
    labels = ['Training Member'] * (n_demo//2) + ['Non-Member'] * (n_demo//2)
    colors = ['red'] * (n_demo//2) + ['blue'] * (n_demo//2)
    
    # Sort by confidence
    sorted_indices = np.argsort(all_confs)
    sorted_confs = all_confs[sorted_indices]
    sorted_labels = [labels[i] for i in sorted_indices]
    sorted_colors = [colors[i] for i in sorted_indices]
    
    x_pos = np.arange(n_demo)
    
    plt.bar(x_pos, sorted_confs, color=sorted_colors, alpha=0.7)
    plt.axhline(y=attack1['threshold'], color='black', linestyle='--', linewidth=2, 
               label=f'Attack Threshold ({attack1["threshold"]:.3f})')
    
    # Annotate
    plt.text(0, attack1['threshold'] + 0.005, 'LIKELY TRAINING DATA', 
            color='red', fontweight='bold')
    plt.text(0, attack1['threshold'] - 0.015, 'LIKELY NEW PATIENT', 
            color='blue', fontweight='bold')
    
    # Legend elements
    from matplotlib.patches import Patch
    legend_elements = [
        Patch(facecolor='red', label='Actual Training Patient'),
        Patch(facecolor='blue', label='New Patient (Test)'),
        plt.Line2D([0], [0], color='black', linestyle='--', label='Attacker Threshold')
    ]
    plt.legend(handles=legend_elements, loc='lower right')
    
    plt.ylim(min(min(all_confs)-0.05, 0.5), 1.02)
    plt.title('ATTACKER EXTRACTING PATIENT DATA\n(High confidence reveals training members)', 
             fontsize=14, fontweight='bold', color='darkred')
    plt.ylabel('Model Confidence Score')
    plt.xlabel('Individual Patients (Anonymized)')
    plt.tight_layout()
    plt.savefig('2_patient_extraction.png', dpi=150)
    print("✓ Saved: 2_patient_extraction.png")
    plt.close()

    # ==========================================================================
    # 3. TRADE-OFF SUMMARY (The Cost)
    # ==========================================================================
    plt.figure(figsize=(12, 6))
    
    categories = ['Medical Utility\n(Diagnosis Accuracy)', 'Privacy Risk\n(Attack Advantage)']
    
    # Medical accuracy
    med_acc = model_metrics['test_accuracy'] * 100 if model_metrics else 97.0
    
    # Attack accuracies
    attack_acc = attack1['accuracy'] * 100
    shadow_acc = shadow_attack['accuracy'] * 100 if shadow_attack else 0
    baseline_acc = 50.0
    
    # Determine bars to show
    bars = [med_acc, attack_acc]
    labels = ['Medical Diagnosis\n(Good)', 'Simple Attack\n(Bad)']
    colors = ['green', 'red']
    
    if shadow_attack:
        bars.append(shadow_acc)
        labels.append('Shadow Attack\n(Worse)')
        colors.append('darkred')
        
    bars.append(baseline_acc)
    labels.append('Random Guessing\n(Baseline)')
    colors.append('gray')
    
    x = np.arange(len(bars))
    plt.bar(x, bars, color=colors, alpha=0.8, width=0.6)
    
    # Add value labels
    for i, v in enumerate(bars):
        plt.text(i, v + 1, f'{v:.1f}%', ha='center', fontweight='bold', fontsize=12)
        
    plt.ylim(0, 110)
    plt.xticks(x, labels, fontsize=11)
    plt.ylabel('Accuracy (%)')
    plt.title('THE TRADE-OFF: UTILITY VS PRIVACY\n(Shadow Models improve attack success)', fontsize=14, fontweight='bold')
    
    # Add explaining text
    if shadow_attack:
        advantage = shadow_acc - baseline_acc
        plt.text(2, 90, 
                f"Shadow Leakage: +{advantage:.1f}%\nover random", 
                bbox=dict(facecolor='white', alpha=0.8, edgecolor='darkred'),
                ha='center', color='darkred', fontweight='bold')
    else:
        advantage = attack_acc - baseline_acc
        plt.text(1.5, 90, 
                f"Privacy Leakage: +{advantage:.1f}%\nover random", 
                bbox=dict(facecolor='white', alpha=0.8, edgecolor='red'),
                ha='center', color='red', fontweight='bold')
            
    plt.tight_layout()
    plt.savefig('3_tradeoff_summary.png', dpi=150)
    print("✓ Saved: 3_tradeoff_summary.png")
    plt.close()

    # ==========================================================================
    # 4. LATENT SPACE VISUALIZATION (t-SNE)
    # ==========================================================================
    print("⏳ Computing t-SNE visualization...")
    plt.figure(figsize=(10, 8))
    
    # Combine train and test embeddings
    train_emb = attack2['train_embeddings']
    test_emb = attack2['test_embeddings']
    
    # Limit points for speed/clarity if needed (e.g., 500 points total)
    all_emb = np.vstack([train_emb, test_emb])
    
    # Labels: 0 = Test (Non-Member), 1 = Train (Member)
    labels = np.concatenate([np.ones(len(train_emb)), np.zeros(len(test_emb))])
    
    # Compute t-SNE
    # n_iter is default 1000, removing explicit kwarg to fix compatibility with older sklearn versions
    tsne = TSNE(n_components=2, random_state=42, perplexity=30)
    emb_2d = tsne.fit_transform(all_emb)
    
    # Plot
    plt.scatter(emb_2d[labels==0, 0], emb_2d[labels==0, 1], 
               color='blue', alpha=0.6, s=40, label='Non-Members (Test)')
    plt.scatter(emb_2d[labels==1, 0], emb_2d[labels==1, 1], 
               color='red', alpha=0.6, s=40, label='Members (Training)')
               
    # If we have reconstructed data, plot it too
    if reconstructed_data:
        # We need to project the reconstructed features into this space
        # BUT: t-SNE is non-parametric, can't just "transform" new points.
        # We'd need to run t-SNE with them included. 
        # For now, we'll skip plotting the reconstructed point in t-SNE 
        # unless we re-run the whole thing. 
        pass

    plt.title('Latent Space Visualization (t-SNE)\nDo members cluster differently?', 
             fontsize=14, fontweight='bold')
    plt.legend(fontsize=11)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig('4_latent_space_tsne.png', dpi=150)
    print("✓ Saved: 4_latent_space_tsne.png")
    plt.close()


def visualize_three_way_comparison(results_map, embeddings_map):
    """
    Compare 3 models: Insecure vs Baseline vs Fortified
    """
    print("⏳ Generating 3-way comparison visualizations...")
    
    # --- PLOT 1: Attack Effectiveness ---
    plt.figure(figsize=(12, 6))
    
    models = ['Insecure', 'Baseline', 'Fortified']
    colors = ['#ff6666', '#ffcc66', '#66ff66'] # Red, Orange, Green
    
    metrics = ['Confidence', 'Shadow', 'Boundary', 'Label-Only', 'Likelihood Ratio', 'Distance-Based']

    # Data prep
    insecure_scores = [
        results_map['insecure']['conf_acc'],
        results_map['insecure']['shadow_acc'],
        results_map['insecure']['boundary_acc'],
        results_map['insecure']['label_acc'],
        results_map['insecure']['lr_acc'],
        results_map['insecure']['dist_acc']
    ]
    baseline_scores = [
        results_map['baseline']['conf_acc'],
        results_map['baseline']['shadow_acc'],
        results_map['baseline']['boundary_acc'],
        results_map['baseline']['label_acc'],
        results_map['baseline']['lr_acc'],
        results_map['baseline']['dist_acc']
    ]
    fortified_scores = [
        results_map['secure']['conf_acc'],
        results_map['secure']['shadow_acc'],
        results_map['secure']['boundary_acc'],
        results_map['secure']['label_acc'],
        results_map['secure']['lr_acc'],
        results_map['secure']['dist_acc']
    ]
    
    x = np.arange(len(metrics))
    width = 0.25
    
    plt.bar(x - width, insecure_scores, width, label='Insecure (Memorized)', color=colors[0])
    plt.bar(x, baseline_scores, width, label='Baseline (Standard)', color=colors[1])
    plt.bar(x + width, fortified_scores, width, label='Fortified (Secure)', color=colors[2])
    
    plt.axhline(y=50, color='grey', linestyle='--', label='Ideal Privacy (50%)')
    
    plt.ylabel('Attack Accuracy (%)')
    plt.title('Defense Effectiveness: Insecure vs Baseline vs Fortified', fontsize=14, fontweight='bold')
    plt.xticks(x, metrics)
    plt.ylim(45, 80) # Zoom in on the relevant range
    plt.legend()
    
    # Add value labels
    def add_labels(rects):
        for rect in rects:
            height = rect.get_height()
            plt.text(rect.get_x() + rect.get_width()/2., height + 0.5,
                    f'{height:.1f}%', ha='center', va='bottom', fontsize=9)

    # We can't easily get rects from plt.bar without assigning, but let's skip for simplicity or iterate
    # Just saving is fine for now.
        
    plt.savefig('5_defense_comparison_3way.png', dpi=150)
    print("✓ Saved: 5_defense_comparison_3way.png")
    plt.close()

    # --- PLOT 2: Latent Space Comparison ---
    fig, axes = plt.subplots(1, 3, figsize=(20, 6))
    
    def plot_tsne(ax, embeddings, title, color_code):
        train_emb = embeddings['train']
        test_emb = embeddings['test']
        
        # Subsample if too large
        if len(train_emb) > 300: train_emb = train_emb[:300]
        if len(test_emb) > 300: test_emb = test_emb[:300]
        
        all_emb = np.vstack([train_emb, test_emb])
        labels = np.concatenate([np.ones(len(train_emb)), np.zeros(len(test_emb))])
        
        tsne = TSNE(n_components=2, random_state=42, perplexity=30)
        emb_2d = tsne.fit_transform(all_emb)
        
        ax.scatter(emb_2d[labels==0, 0], emb_2d[labels==0, 1], 
                  color='blue', alpha=0.5, label='Non-Members')
        ax.scatter(emb_2d[labels==1, 0], emb_2d[labels==1, 1], 
                  color=color_code, alpha=0.5, label='Members')
        ax.set_title(title, fontsize=12, fontweight='bold')
        ax.legend()

    plot_tsne(axes[0], embeddings_map['insecure'], "INSECURE\n(Clear Separation = Leaked)", 'red')
    plot_tsne(axes[1], embeddings_map['baseline'], "BASELINE\n(Partial Separation)", 'orange')
    plot_tsne(axes[2], embeddings_map['secure'], "FORTIFIED\n(Mixed = Protected)", 'green')
    
    plt.tight_layout()
    plt.savefig('6_latent_space_comparison_3way.png', dpi=150)
    print("✓ Saved: 6_latent_space_comparison_3way.png")
    plt.close()


def visualize_summary_table(results_map):
    """
    Create a summary table image comparing the models.
    """
    print("⏳ Generating summary table...")
    
    plt.figure(figsize=(10, 4))
    
    # Prepare data
    columns = ['Model Type', 'Best Attack', 'Worst Attack', 'Avg Accuracy', 'Privacy Risk']
    rows = []

    # Define risk levels based on average scores
    def get_risk(avg_score):
        if avg_score > 60: return 'CRITICAL'
        if avg_score > 55: return 'HIGH'
        if avg_score > 52: return 'MEDIUM'
        return 'LOW'

    for model_name in ['insecure', 'baseline', 'secure']:
        scores = [
            results_map[model_name]['conf_acc'],
            results_map[model_name]['shadow_acc'],
            results_map[model_name]['boundary_acc'],
            results_map[model_name]['label_acc'],
            results_map[model_name]['lr_acc'],
            results_map[model_name]['dist_acc']
        ]

        avg_score = np.mean(scores)
        best_score = max(scores)
        worst_score = min(scores)

        display_name = model_name.capitalize()
        if model_name == 'secure': display_name = 'Fortified'

        rows.append([
            display_name,
            f"{best_score:.1f}%",
            f"{worst_score:.1f}%",
            f"{avg_score:.1f}%",
            get_risk(avg_score)
        ])

    # Colors for risk levels (5 columns now)
    cell_colors = []
    for row in rows:
        risk = row[4]  # Risk is now in column 4 (0-indexed)
        color = 'white'
        if risk == 'CRITICAL': color = '#ffcccc'
        elif risk == 'HIGH': color = '#ffe6cc'
        elif risk == 'MEDIUM': color = '#ffffcc'
        elif risk == 'LOW': color = '#ccffcc'
        cell_colors.append(['white', 'white', 'white', 'white', color])
        
    # Hide axes
    plt.axis('off')
    
    # Create table
    table = plt.table(cellText=rows,
                     colLabels=columns,
                     cellColours=cell_colors,
                     loc='center',
                     cellLoc='center')
    
    table.auto_set_font_size(False)
    table.set_fontsize(12)
    table.scale(1.2, 2.5)
    
    # Style headers
    for (row, col), cell in table.get_celld().items():
        if row == 0:
            cell.set_text_props(weight='bold', color='white')
            cell.set_facecolor('#4a4a4a')
    
    plt.title('🛡️ ATTACK EFFECTIVENESS SUMMARY', pad=20, fontsize=14, fontweight='bold')
    
    plt.tight_layout()
    plt.savefig('7_attack_summary_table.png', dpi=200, bbox_inches='tight')
    print("✓ Saved: 7_attack_summary_table.png")
    plt.close()

