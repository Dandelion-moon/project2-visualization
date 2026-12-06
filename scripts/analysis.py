# -*- coding: utf-8 -*-
"""Recompute the exact numbers quoted in the experiment report.

Run from the project root:
    python scripts/analysis.py

Writes outputs/analysis.json and prints a compact summary.
"""
import json
from pathlib import Path

import numpy as np
from sklearn.datasets import load_iris
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'outputs'
OUT.mkdir(exist_ok=True)

iris = load_iris()
names = iris.target_names.tolist()
X = iris.data[:, 2:4]
y = iris.target
train, validation = train_test_split(
    np.arange(len(y)), test_size=0.3, stratify=y, random_state=42)
scaler = StandardScaler().fit(X[train])

task1 = {
    'train_rows': int(len(train)),
    'validation_rows': int(len(validation)),
    'validation_size': int(len(validation)),
    'models': {},
}
for name, model in (('logistic', LogisticRegression(max_iter=500)),
                    ('forest', RandomForestClassifier(n_estimators=100,
                                                      random_state=42))):
    model.fit(scaler.transform(X[train]), y[train])
    predictions = model.predict(scaler.transform(X[validation]))
    correct = int((predictions == y[validation]).sum())
    errors = []
    for row, predicted in zip(validation, predictions):
        if predicted != y[row]:
            probability = model.predict_proba(
                scaler.transform(X[row:row + 1]))[0]
            errors.append({
                'index': int(row),
                'petal_length_cm': float(X[row, 0]),
                'petal_width_cm': float(X[row, 1]),
                'true': names[int(y[row])],
                'predicted': names[int(predicted)],
                'predicted_probability': float(probability.max()),
            })
    task1['models'][name] = {
        'validation_accuracy': correct / len(validation),
        'correct': correct,
        'errors': errors,
    }

mask = y > 0
X3 = iris.data[mask][:, [1, 2, 3]]
y3 = y[mask]
model3 = LogisticRegression(max_iter=1000).fit(X3, y3)
coefficients = np.asarray(model3.coef_).ravel()
intercept = float(np.ravel(model3.intercept_)[0])
w2, w3, w4 = coefficients


def solve_x4(x2, x3):
    return float(-(w2 * x2 + w3 * x3 + intercept) / w4)


def probability(x2, x3, x4):
    return float(model3.predict_proba(np.array([[x2, x3, x4]]))[0, 1])


task2 = {
    'coefficients': [float(value) for value in coefficients],
    'intercept': intercept,
    'classes': [int(value) for value in model3.classes_],
    'probe_x2_cm': 3.0,
    'probe_x3_cm': 5.0,
    'x4_at_probability_0_5_cm': solve_x4(3.0, 5.0),
    'probabilities': {
        'x4=1.20cm': probability(3.0, 5.0, 1.20),
        'x4=boundary': probability(3.0, 5.0, solve_x4(3.0, 5.0)),
        'x4=1.90cm': probability(3.0, 5.0, 1.90),
    },
    'samples_virginica_high': probability(3.4, 6.2, 2.2),
    'samples_versicolor_low': probability(2.4, 3.6, 1.2),
}

with (OUT / 'extension_state_check.json').open(encoding='utf-8') as stream:
    task4 = json.load(stream)

result = {'task1': task1, 'task2': task2, 'task4': task4}
(OUT / 'analysis.json').write_text(
    json.dumps(result, ensure_ascii=False, indent=2), encoding='utf-8')

print('Task1 validation rows:', len(validation))
for name, info in task1['models'].items():
    print(f"  {name}: {info['correct']}/{len(validation)} correct, "
          f"accuracy {info['validation_accuracy']:.4f}")
    for error in info['errors']:
        print(f"    error at row {error['index']}: {error['true']} -> "
              f"{error['predicted']} "
              f"(x3={error['petal_length_cm']:.1f}, "
              f"x4={error['petal_width_cm']:.1f})")
print('Task2 coefficients:', np.round(coefficients, 4).tolist(),
      'intercept:', round(intercept, 4))
print('Task2 x4 at x2=3.0, x3=5.0, P=0.5:', round(solve_x4(3.0, 5.0), 4))
print('Task4 replay accuracy max CSV error:',
      task4['train_accuracy_max_error_vs_csv'],
      task4['validation_accuracy_max_error_vs_csv'])
print('Task4 final:', task4['validation_correct'], '/',
      task4['validation_total'])
