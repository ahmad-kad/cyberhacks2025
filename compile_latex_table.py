#!/usr/bin/env python3
"""
Compile LaTeX table to PDF and convert to PNG image.
Requires: pdflatex (from TeX distribution) and ImageMagick convert
"""

import subprocess
import os
import sys
from pathlib import Path

def compile_latex_to_png(latex_file="attack_results_table.tex", output_png="attack_results_table.png"):
    """
    Compile LaTeX file to PDF then convert to PNG.
    """
    base_name = latex_file.replace('.tex', '')

    print(f"🔧 Compiling LaTeX table: {latex_file}")

    # Step 1: Compile LaTeX to PDF
    try:
        result = subprocess.run(
            ['pdflatex', '-interaction=nonstopmode', latex_file],
            capture_output=True,
            text=True,
            cwd=os.getcwd()
        )

        if result.returncode != 0:
            print(f"❌ LaTeX compilation failed:")
            print(result.stdout)
            print(result.stderr)
            return False

        print(f"✅ PDF generated: {base_name}.pdf")

    except FileNotFoundError:
        print("❌ pdflatex not found. Please install a TeX distribution (TeX Live, MiKTeX, etc.)")
        print("   On macOS: brew install mactex")
        print("   On Ubuntu: sudo apt-get install texlive-latex-base")
        return False

    # Step 2: Convert PDF to PNG
    try:
        result = subprocess.run([
            'convert',
            '-density', '300',  # High resolution
            '-trim',            # Remove whitespace
            f"{base_name}.pdf",
            '-quality', '100',  # High quality
            output_png
        ], capture_output=True, text=True)

        if result.returncode != 0:
            print(f"❌ PDF to PNG conversion failed:")
            print(result.stdout)
            print(result.stderr)
            return False

        print(f"✅ PNG image generated: {output_png}")
        return True

    except FileNotFoundError:
        print("❌ ImageMagick 'convert' not found. Please install ImageMagick:")
        print("   On macOS: brew install imagemagick")
        print("   On Ubuntu: sudo apt-get install imagemagick")
        return False

def create_fallback_table():
    """
    Create a matplotlib-based table as fallback if LaTeX compilation fails.
    """
    print("🔄 Creating fallback matplotlib table...")

    import matplotlib.pyplot as plt
    import numpy as np

    # Data from our analysis
    attacks = [
        'Confidence-Based', 'Shadow Model', 'Boundary Distance',
        'Label-Only', 'Likelihood Ratio', 'Distance-Based',
        'Average Attack', 'Highest Risk', 'Lowest Risk'
    ]

    insecure = [55.7, 51.3, 51.1, 52.5, 78.9, 53.6, 57.2, 78.9, 51.1]
    baseline = [56.6, 53.0, 56.6, 53.7, 77.6, 49.6, 57.9, 77.6, 49.6]
    fortified = [51.6, 50.7, 56.1, 51.7, 59.6, 56.6, 54.4, 59.6, 50.7]

    # Create figure
    fig, ax = plt.subplots(figsize=(12, 8))
    ax.axis('off')

    # Create table
    table_data = []
    for i, attack in enumerate(attacks):
        table_data.append([attack, f"{insecure[i]:.1f}%", f"{baseline[i]:.1f}%", f"{fortified[i]:.1f}%"])

    # Color mapping based on values
    cell_colors = []
    for i, (attack, insc, base, fort) in enumerate(table_data):
        row_colors = ['white']  # Attack name column

        # Color based on risk level
        for val in [insecure[i], baseline[i], fortified[i]]:
            if val > 60:
                row_colors.append('#ffcccc')  # Red for high risk
            elif val > 55:
                row_colors.append('#ffe6cc')  # Orange for medium risk
            else:
                row_colors.append('#ccffcc')  # Green for low risk

        cell_colors.append(row_colors)

    # Create table
    table = ax.table(
        cellText=table_data,
        colLabels=['Attack Method', 'Insecure', 'Baseline', 'Fortified'],
        cellColours=cell_colors,
        loc='center',
        cellLoc='center'
    )

    table.auto_set_font_size(False)
    table.set_fontsize(10)
    table.scale(1.2, 1.8)

    # Style headers
    for (row, col), cell in table.get_celld().items():
        if row == 0:
            cell.set_text_props(weight='bold', color='white')
            cell.set_facecolor('#4a4a4a')

    plt.title('Membership Inference Attack Results\n(Color: 🔴 High Risk  🟡 Medium Risk  🟢 Low Risk)',
             fontsize=14, fontweight='bold', pad=20)

    plt.tight_layout()
    plt.savefig('attack_results_table_fallback.png', dpi=200, bbox_inches='tight')
    print("✅ Fallback table saved: attack_results_table_fallback.png")
    plt.close()

def main():
    print("🎨 Generating Attack Results Table Image")
    print("=" * 50)

    # Try LaTeX compilation first
    success = compile_latex_to_png()

    if not success:
        print("\n⚠️  LaTeX compilation failed, creating matplotlib fallback...")
        create_fallback_table()
    else:
        # Clean up auxiliary files
        base_name = "attack_results_table"
        for ext in ['.aux', '.log', '.pdf']:
            aux_file = f"{base_name}{ext}"
            if os.path.exists(aux_file):
                os.remove(aux_file)
                print(f"🧹 Cleaned up: {aux_file}")

    print("\n✅ Table image generation complete!")
    print("📊 Check for: attack_results_table.png (or fallback version)")

if __name__ == "__main__":
    main()