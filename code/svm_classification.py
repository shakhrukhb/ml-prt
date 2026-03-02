"""
Support Vector Machine - Drug Classification
Complete implementation with kernel comparison
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.svm import SVC
from sklearn.metrics import (accuracy_score, precision_score,
                             recall_score, f1_score,
                             classification_report, confusion_matrix)
from sklearn.model_selection import GridSearchCV
import seaborn as sns
import matplotlib.pyplot as plt
import time

# ============================================
# 1. LOAD DATA
# ============================================
print("=" * 60)
print("SVM - DRUG CLASSIFICATION")
print("=" * 60)

df = pd.read_csv('data/drug200.csv')
print(f"\nDataset loaded: {df.shape[0]} samples, {df.shape[1]} features")

# ============================================
# 2. DATA PREPROCESSING
# ============================================
le_dict = {}
categorical_cols = ['Sex', 'BP', 'Cholesterol', 'Drug']

for col in categorical_cols:
    le = LabelEncoder()
    df[col + '_Encoded'] = le.fit_transform(df[col])
    le_dict[col] = le

X = df[['Age', 'Sex_Encoded', 'BP_Encoded', 'Chol_Encoded', 'Na_to_K']]
y = df['Drug_Encoded']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# ============================================
# 3. KERNEL COMPARISON
# ============================================
print("\n" + "=" * 60)
print("KERNEL COMPARISON")
print("=" * 60)

kernels = ['linear', 'poly', 'rbf', 'sigmoid']
results = []

for kernel in kernels:
    start_time = time.time()
    
    if kernel == 'poly':
        model = SVC(kernel=kernel, degree=3, random_state=42)
    elif kernel == 'rbf':
        model = SVC(kernel=kernel, gamma=0.1, random_state=42)
    else:
        model = SVC(kernel=kernel, random_state=42)
    
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    
    train_time = time.time() - start_time
    accuracy = accuracy_score(y_test, y_pred)
    
    results.append({
        'Kernel': kernel,
        'Accuracy': accuracy,
        'Time': train_time
    })
    
    print(f"\n{kernel.upper()} Kernel:")
    print(f"  Accuracy: {accuracy:.4f} ({accuracy*100:.2f}%)")
    print(f"  Time: {train_time:.4f}s")

# ============================================
# 4. BEST MODEL (RBF)
# ============================================
print("\n" + "=" * 60)
print("BEST MODEL - RBF KERNEL")
print("=" * 60)

# Hyperparameter tuning
param_grid = {
    'C': [0.1, 1, 10],
    'gamma': [0.01, 0.1, 1],
    'kernel': ['rbf']
}

grid_search = GridSearchCV(
    SVC(random_state=42),
    param_grid,
    cv=5,
    scoring='accuracy',
    verbose=1
)

grid_search.fit(X_train, y_train)

print(f"\nBest Parameters: {grid_search.best_params_}")
print(f"Best CV Score: {grid_search.best_score_:.4f}")

# Train final model
best_svm = grid_search.best_estimator_
y_pred_best = best_svm.predict(X_test)

# ============================================
# 5. EVALUATION
# ============================================
accuracy = accuracy_score(y_test, y_pred_best)
precision = precision_score(y_test, y_pred_best, average='macro')
recall = recall_score(y_test, y_pred_best, average='macro')
f1 = f1_score(y_test, y_pred_best, average='macro')

print(f"\nTest Accuracy:  {accuracy:.4f} ({accuracy*100:.2f}%)")
print(f"Test Precision: {precision:.4f}")
print(f"Test Recall:    {recall:.4f}")
print(f"Test F1-Score:  {f1:.4f}")

print("\n" + "-" * 60)
print("CLASSIFICATION REPORT:")
print("-" * 60)
print(classification_report(y_test, y_pred_best,
                           target_names=le_dict['Drug'].classes_))

# ============================================
# 6. CONFUSION MATRIX
# ============================================
cm = confusion_matrix(y_test, y_pred_best)

plt.figure(figsize=(10, 8))
sns.heatmap(cm, annot=True, fmt='d', cmap='Greens',
            xticklabels=le_dict['Drug'].classes_,
            yticklabels=le_dict['Drug'].classes_)
plt.title('SVM (RBF) - Confusion Matrix')
plt.xlabel('Predicted')
plt.ylabel('Actual')
plt.tight_layout()
plt.savefig('images/svm_confusion_matrix.png', dpi=150)
print("\nConfusion matrix saved to images/svm_confusion_matrix.png")

# ============================================
# 7. SUPPORT VECTORS INFO
# ============================================
print("\n" + "=" * 60)
print("SUPPORT VECTOR INFORMATION")
print("=" * 60)

print(f"Number of support vectors: {len(best_svm.support_)}")
print(f"Support vectors ratio: {len(best_svm.support_)/len(X_train):.2%}")

# ============================================
# 8. KERNEL COMPARISON VISUALIZATION
# ============================================
results_df = pd.DataFrame(results)

plt.figure(figsize=(10, 6))
plt.bar(results_df['Kernel'], results_df['Accuracy'], 
        color=['#42b983', '#3498db', '#e74c3c', '#f39c12'])
plt.xlabel('Kernel Type')
plt.ylabel('Accuracy')
plt.title('SVM Kernel Comparison')
plt.ylim(0.8, 1.0)

for i, v in enumerate(results_df['Accuracy']):
    plt.text(i, v + 0.01, f'{v:.2%}', ha='center')

plt.tight_layout()
plt.savefig('images/kernel_comparison.png', dpi=150)
print("Kernel comparison saved to images/kernel_comparison.png")

print("\n" + "=" * 60)
print("SVM CLASSIFICATION COMPLETE!")
print("=" * 60)