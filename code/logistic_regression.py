"""
Logistic Regression - Drug Classification
Complete implementation with drug200.csv dataset
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, precision_score, 
                             recall_score, f1_score, 
                             classification_report, confusion_matrix)
import seaborn as sns
import matplotlib.pyplot as plt
import time

# ============================================
# 1. LOAD DATA
# ============================================
print("=" * 60)
print("LOGISTIC REGRESSION - DRUG CLASSIFICATION")
print("=" * 60)

df = pd.read_csv('data/drug200.csv')
print(f"\nDataset loaded: {df.shape[0]} samples, {df.shape[1]} features")
print(f"\nFirst 5 rows:\n{df.head()}")

# ============================================
# 2. DATA PREPROCESSING
# ============================================
print("\n" + "=" * 60)
print("DATA PREPROCESSING")
print("=" * 60)

# Encode categorical variables
le_dict = {}
categorical_cols = ['Sex', 'BP', 'Cholesterol', 'Drug']

for col in categorical_cols:
    le = LabelEncoder()
    df[col + '_Encoded'] = le.fit_transform(df[col])
    le_dict[col] = le
    print(f"\n{col} encoding: {dict(zip(le.classes_, le.transform(le.classes_)))}")

# Features and Target
X = df[['Age', 'Sex_Encoded', 'BP_Encoded', 'Chol_Encoded', 'Na_to_K']]
y = df['Drug_Encoded']

print(f"\nFeatures shape: {X.shape}")
print(f"Target shape: {y.shape}")

# ============================================
# 3. TRAIN-TEST SPLIT
# ============================================
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

print(f"\nTraining set: {X_train.shape[0]} samples")
print(f"Test set: {X_test.shape[0]} samples")

# ============================================
# 4. TRAIN MODEL
# ============================================
print("\n" + "=" * 60)
print("MODEL TRAINING")
print("=" * 60)

start_time = time.time()

lr_model = LogisticRegression(
    max_iter=1000,
    solver='lbfgs',
    multi_class='multinomial',
    random_state=42
)

lr_model.fit(X_train, y_train)
train_time = time.time() - start_time

print(f"Training time: {train_time:.4f} seconds")
print(f"Model converged: {lr_model.converged_}")

# ============================================
# 5. PREDICTIONS
# ============================================
y_pred = lr_model.predict(X_test)
y_pred_proba = lr_model.predict_proba(X_test)

# ============================================
# 6. EVALUATION
# ============================================
print("\n" + "=" * 60)
print("MODEL EVALUATION")
print("=" * 60)

accuracy = accuracy_score(y_test, y_pred)
precision = precision_score(y_test, y_pred, average='macro')
recall = recall_score(y_test, y_pred, average='macro')
f1 = f1_score(y_test, y_pred, average='macro')

print(f"\nAccuracy:  {accuracy:.4f} ({accuracy*100:.2f}%)")
print(f"Precision: {precision:.4f}")
print(f"Recall:    {recall:.4f}")
print(f"F1-Score:  {f1:.4f}")

print("\n" + "-" * 60)
print("CLASSIFICATION REPORT:")
print("-" * 60)
print(classification_report(y_test, y_pred, 
                           target_names=le_dict['Drug'].classes_))

# ============================================
# 7. CONFUSION MATRIX
# ============================================
cm = confusion_matrix(y_test, y_pred)

plt.figure(figsize=(10, 8))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
            xticklabels=le_dict['Drug'].classes_,
            yticklabels=le_dict['Drug'].classes_)
plt.title('Logistic Regression - Confusion Matrix')
plt.xlabel('Predicted')
plt.ylabel('Actual')
plt.tight_layout()
plt.savefig('images/lr_confusion_matrix.png', dpi=150)
print("\nConfusion matrix saved to images/lr_confusion_matrix.png")

# ============================================
# 8. FEATURE IMPORTANCE
# ============================================
print("\n" + "=" * 60)
print("FEATURE COEFFICIENTS")
print("=" * 60)

coefficients = pd.DataFrame({
    'Feature': X.columns,
    'Coefficient': lr_model.coef_[0] if len(lr_model.coef_.shape) == 2 else lr_model.coef_
})

print(coefficients.sort_values('Coefficient', ascending=False))

# ============================================
# 9. PREDICTION EXAMPLES
# ============================================
print("\n" + "=" * 60)
print("SAMPLE PREDICTIONS")
print("=" * 60)

sample_indices = np.random.choice(len(X_test), 5, replace=False)

for idx in sample_indices:
    sample = X_test.iloc[idx:idx+1]
    actual = le_dict['Drug'].inverse_transform([y_test.iloc[idx]])[0]
    predicted = le_dict['Drug'].inverse_transform([y_pred[idx]])[0]
    proba = y_pred_proba[idx]
    
    print(f"\nSample {idx}:")
    print(f"  Actual:    {actual}")
    print(f"  Predicted: {predicted}")
    print(f"  Probabilities: {dict(zip(le_dict['Drug'].classes_, proba.round(3)))}")
    print(f"  Correct:   {'✅' if actual == predicted else '❌'}")

print("\n" + "=" * 60)
print("LOGISTIC REGRESSION COMPLETE!")
print("=" * 60)