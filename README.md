# 🔓 Membership Inference Attack on Real Medical Data

This project demonstrates membership inference attacks on a real-world machine learning model trained on medical data. The attack reveals whether a patient's medical record was used to train the model, potentially compromising patient privacy.

## 🎯 Scenario

**Real breast cancer diagnosis model**
- Dataset: Breast Cancer Wisconsin (real medical data, public, no ethics issues)
- 569 patients, 30 diagnostic features (tumor size, shape, texture, etc.)
- Goal: Infer if a patient's medical record was in model's training set

## 📊 What This Project Demonstrates

### Two Types of Membership Inference Attacks:

1. **Black-box Confidence-Based Attack**
   - Only requires API access to model predictions
   - Exploits overfitting: training samples get higher confidence scores
   - Very practical and hard to detect

2. **White-box Geometric Attack**
   - Requires access to model weights/embeddings
   - Uses convex hull geometry of training data embeddings
   - More powerful but requires model compromise

### Interactive Demo
- Query individual patients in real-time
- "Is Patient X in training set?" → Yes/No with confidence
- Visualize decision boundaries and attack performance

## 🚀 Quick Start

### Prerequisites
- Python 3.8+
- pip

### Installation

1. Clone or download this repository
2. Install dependencies:
```bash
pip install -r requirements.txt
```

### Quick Test

First, verify everything is working:

```bash
python test_setup.py
```

### Quick Test

First, verify everything is working:

```bash
python test_setup.py
```

### Run the Complete Demo

```bash
python main.py
```

The script will:
1. Load real medical data (Breast Cancer Wisconsin dataset)
2. Train a neural network model
3. Execute both membership inference attacks
4. Show interactive demo with 5 patient examples
5. Generate comprehensive visualizations

## 📈 Expected Output

The attacks typically achieve **65-75% accuracy** on this real dataset, demonstrating that:

- **Privacy ≠ Security**: Model can be 99%+ accurate at diagnosis but still leak membership information
- **Black-box attacks work**: Attack #1 only needs API access (very realistic threat)
- **Real data matters**: Results on synthetic data don't always translate to real scenarios

## 📁 Project Structure

```
├── main.py                         # Main entry point - run this!
├── data_utils.py                   # Data loading and preprocessing
├── model_utils.py                  # Model building and training
├── attacks.py                      # Membership inference attacks
├── visualization.py                # Plotting and analysis
├── test_setup.py                   # Quick test to verify setup
├── requirements.txt                 # Python dependencies
├── README.md                       # This file
└── .gitignore                      # Git ignore rules
```

## 🎯 Key Takeaways

1. **Real Data, Real Threat**: Uses actual medical dataset (569 patients, 30 diagnostic features)

2. **Black-Box is Practical**: Attack #1 only requires model predictions (API access). No need to steal model weights.

3. **Privacy ≠ Security**: High diagnostic accuracy doesn't guarantee privacy protection.

4. **Interactive Demo**: Shows exactly which patients would be identified with confidence scores.

5. **Defense Strategies**:
   - Differential privacy (add noise to predictions)
   - Regularization (reduce overfitting)
   - Threshold randomization (make confidence unreliable)
   - Output perturbation (randomize predictions slightly)

## ⚠️ Ethical Considerations

This demonstration uses **public, anonymized medical data** from the UCI ML Repository. The dataset has been public since 1995 and contains no personally identifiable information. The attack demonstrates a real privacy vulnerability in machine learning systems.

## 📊 Dataset Details

- **Source**: Breast Cancer Wisconsin (Diagnostic) Dataset
- **Samples**: 569 patients
- **Features**: 30 computed from digitized tumor images
- **Classes**: Benign (357) vs Malignant (212)
- **Features include**: radius, texture, perimeter, area, smoothness, compactness, etc.

## 📊 Generated Visualizations

After running `python main.py`, the following visualizations are created:

### Attack Effectiveness Visualizations
- **`5_defense_comparison_3way.png`**: Bar chart comparing attack success rates across all 6 attack types and 3 model architectures
- **`6_latent_space_comparison_3way.png`**: t-SNE visualization showing how model embeddings cluster (members vs non-members)
- **`7_attack_summary_table.png`**: Summary table with risk assessment color coding

### Detailed Analysis Visualizations
- **`attack_results_table.png`**: Comprehensive LaTeX-generated table with color-coded risk levels
  - 🔴 **Red**: Critical risk (>60% attack accuracy)
  - 🟡 **Yellow**: High risk (55-60% attack accuracy)
  - 🟢 **Green**: Low risk (<55% attack accuracy)

### Educational Materials
- **`membership_attack_report.txt`**: Detailed statistical analysis and recommendations
- **`demo_script.py`**: Interactive presentation script for live demonstrations

## 🎯 Key Findings Summary

| Attack Type | Most Vulnerable | Effectiveness | Realism |
|-------------|-----------------|---------------|---------|
| **Likelihood Ratio** | Insecure (78.9%) | ⭐⭐⭐⭐⭐ | High |
| **Confidence-Based** | Baseline (56.6%) | ⭐⭐⭐⭐ | ⭐⭐⭐⭐⭐ |
| **Label-Only** | Baseline (53.7%) | ⭐⭐⭐ | ⭐⭐⭐⭐⭐ |
| **Boundary Distance** | Fortified (56.1%) | ⭐⭐⭐ | ⭐⭐⭐ |
| **Shadow Model** | Baseline (53.0%) | ⭐⭐⭐ | ⭐⭐⭐⭐ |
| **Distance-Based** | Fortified (56.6%) | ⭐⭐⭐ | ⭐⭐ |

**Defense Impact**: Fortified models reduce average attack success from 57.2% to 54.4% (-2.8% improvement over baseline).

## 🤝 Contributing

This is a demonstration project. For production use, consider implementing the defense strategies mentioned above.

## 📄 License

Educational use only. Dataset is public domain (UCI ML Repository).
