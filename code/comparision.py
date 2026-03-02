"""
Model Comparison - Logistic Regression vs SVM
Side-by-side performance analysis
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, classification_report
import time
import matplotlib.pyplot as plt

# Load and prepare data
df = pd.read_csv('data/drug200.csv')

le_dict = {}
for col in ['Sex', 'BP', 'Cholesterol', 'Drug']:
    le = LabelEncoder()
    df[col + '_Encoded'] = le.fit_transform(df[col])
    le_dict[col] = le

X = df[['Age', 'Sex_Encoded', 'BP_Encoded', 'Chol_Encoded', 'Na_to_K']]
y = df['Drug_Encoded']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# ============================================
# TRAIN BOTH MODELS
# ============================================
print("=" * 70)
print("MODEL COMPARISON: LOGISTIC REGRESSION vs SVM")
print("=" * 70)

results = {}

# Logistic Regression
print("\n📊 Training Logistic Regression...")
start = time.time()
lr = LogisticRegression(max_iter=1000, random_state=42)
lr.fit(X_train, y_train)
lr_time = time.time() - start
lr_pred = lr.predict(X_test)
lr_acc = accuracy_score(y_test, lr_pred)
results['Logistic Regression'] = {
    'Accuracy': lr_acc,
    'Time': lr_time
}
print(f"✅ LR Accuracy: {lr_acc:.4f} ({lr_acc*100:.2f}%) | Time: {lr_time:.4f}s")

# SVM
print("\n🎯 Training SVM (RBF Kernel)...")
start = time.time()
svm = SVC(kernel='rbf', gamma=0.1, C=1.0, random_state=42)
svm.fit(X_train, y_train)
svm_time = time.time() - start
svm_pred = svm.predict(X_test)
svm_acc = accuracy_score(y_test, svm_pred)
results['SVM (RBF)'] = {
    'Accuracy': svm_acc,
    'Time': svm_time
}
print(f"✅ SVM Accuracy: {svm_acc:.4f} ({svm_acc*100:.2f}%) | Time: {svm_time:.4f}s")

# ============================================
# COMPARISON TABLE
# ============================================
print("\n" + "=" * 70)
print("PERFORMANCE COMPARISON")
print("=" * 70)

print(f"\n{'Metric':<25} {'Logistic Regression':<20} {'SVM (RBF)':<20} {'Winner':<10}")
print("-" * 70)
print(f"{'Accuracy':<25} {lr_acc:.4f} ({lr_acc*100:.2f}%)      {svm_acc:.4f} ({svm_acc*100:.2f}%)      {'SVM' if svm_acc > lr_acc else 'LR'}")
print(f"{'Training Time':<25} {lr_time:.4f}s                  {svm_time:.4f}s                  {'LR' if lr_time < svm_time else 'SVM'}")
print(f"{'Interpretability':<25} High                     Low                     LR")
print(f"{'Probability Output':<25} Yes                      No                      LR")
print(f"{'Non-linear Data':<25} Poor                    Excellent               SVM")

# ============================================
# VISUALIZATION
# ============================================
models = list(results.keys())
accuracies = [results[m]['Accuracy'] for m in models]
times = [results[m]['Time'] for m in models]

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

# Accuracy comparison
colors = ['#42b983', '#3498db']
bars1 = ax1.bar(models, accuracies, color=colors, edgecolor='white', linewidth=2)
ax1.set_ylabel('Accuracy')
ax1.set_title('Model Accuracy Comparison', fontweight='bold')
ax1.set_ylim(0.9, 1.0)
ax1.axhline(y=0.95, color='gray', linestyle='--', alpha=0.5)

for bar, acc in zip(bars1, accuracies):
    ax1.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.005,
             f'{acc:.2%}', ha='center', fontweight='bold')

# Time comparison
bars2 = ax2.bar(models, times, color=colors, edgecolor='white', linewidth=2)
ax2.set_ylabel('Training Time (seconds)')
ax2.set_title('Training Time Comparison', fontweight='bold')

for bar, t in zip(bars2, times):
    ax2.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.001,
             f'{t:.4f}s', ha='center', fontweight='bold')

plt.tight_layout()
plt.savefig('images/model_comparison.png', dpi=150, bbox_inches='tight')
print("\n📈 Comparison chart saved to images/model_comparison.png")

# ============================================
# RECOMMENDATION
# ============================================
print("\n" + "=" * 70)
print("RECOMMENDATION")
print("=" * 70)

if svm_acc > lr_acc:
    print("\n🏆 SVM has better accuracy (difference: {:.2%})".format(svm_acc - lr_acc))
else:
    print("\n🏆 Logistic Regression has better accuracy")

if lr_time < svm_time:
    print("⚡ Logistic Regression is faster (difference: {:.4f}s)".format(svm_time - lr_time))
else:
    print("⚡ SVM is faster")

print("\n💡 FINAL RECOMMENDATION:")
if svm_acc - lr_acc > 0.02:
    print("   → Use SVM (significant accuracy improvement)")
elif svm_time - lr_time < 0.1:
    print("   → Use SVM (similar speed, better accuracy)")
else:
    print("   → Use Logistic Regression (faster, similar accuracy)")

print("\n" + "=" * 70)
print("COMPARISON COMPLETE!")
print("=" * 70)