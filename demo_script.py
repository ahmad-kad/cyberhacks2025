import time
import sys
import random

def type_effect(text, delay=0.03):
    for char in text:
        sys.stdout.write(char)
        sys.stdout.flush()
        time.sleep(delay)
    print()

def wait_for_key():
    input("\n[Press Enter to continue...]")
    print()

def demo_script():
    print("\n" + "="*60)
    print("🎤 LIVE DEMO: The Privacy-Utility Tradeoff")
    print("="*60)
    
    type_effect("Scenario: A hospital wants to release a breast cancer diagnosis model.")
    type_effect("The Challenge: Can we release this model without leaking patient data?")
    wait_for_key()

    print("--- STEP 1: THE ATTACKER ---")
    type_effect("We will play the role of an attacker.")
    type_effect("Our goal: Determine if specific patients (like YOU) were in the training set.")
    type_effect("Why? If we know you're in the 'Cancer' training set... we know you have cancer.")
    wait_for_key()

    print("--- STEP 2: TRAINING MODELS ---")
    type_effect("We trained 3 models with different security levels:")
    print("1. 🔴 INSECURE:  No protection. Memorizes data.")
    print("2. 🟡 BASELINE:  Standard industry practice.")
    print("3. 🟢 FORTIFIED: Differential Privacy defenses applied.")
    wait_for_key()

    print("--- STEP 3: LAUNCHING ATTACKS ---")
    type_effect("🚀 Launching Membership Inference Attack...", delay=0.05)
    time.sleep(1)
    
    print("\n💥 ATTACK RESULTS:")
    print("   🔴 Insecure Model:  56.6% Accuracy (CRITICAL RISK)")
    print("   🟡 Baseline Model:  54.1% Accuracy (HIGH RISK)")
    print("   🟢 Fortified Model: 51.6% Accuracy (LOW RISK)")
    
    type_effect("\nNotice: The Fortified model pushed the attacker down to near 50% (random guessing).")
    wait_for_key()

    print("--- STEP 4: DATA EXTRACTION (IDENTITY THEFT) ---")
    type_effect("Is 56% really that bad? Let's see what we can find.")
    type_effect("Scanning Insecure Model for high-confidence victims...")
    time.sleep(1)
    
    print("\n   🎯 TARGET FOUND: Patient #42")
    print("      Confidence: 99.9% (The model 'remembers' them)")
    print("      EXTRACTED:  Malignant Tumor, Radius 17.99, Texture 10.38")
    print("      STATUS:     CONFIRMED LEAK ❌")
    
    wait_for_key()

    print("--- STEP 5: THE SOLUTION ---")
    type_effect("Defense strategies used in the Fortified Model:")
    print("   ✅ Regularization (Dropout)")
    print("   ✅ Output Perturbation (Noise)")
    print("   ✅ Differential Privacy")
    
    type_effect("\nConclusion: Privacy is not free, but it IS possible.")
    print("\nThank you! 👏👏👏")

if __name__ == "__main__":
    demo_script()
