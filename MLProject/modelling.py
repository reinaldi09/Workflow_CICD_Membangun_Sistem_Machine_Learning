"""
modelling.py - MLProject Training Script
=========================================
Trains RandomForest model with MLflow tracking.
Designed to run inside MLflow Project with GitHub Actions CI.

Author: Ahmad Reinaldi
"""

import os
import sys
import warnings
import argparse
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
import json

from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                             f1_score, roc_auc_score, confusion_matrix,
                             classification_report)

import mlflow
import mlflow.sklearn

warnings.filterwarnings('ignore')


def parse_args():
    parser = argparse.ArgumentParser(description='Train Titanic Survival Model')
    parser.add_argument('--n-estimators', type=int, default=100,
                        help='Number of trees in Random Forest')
    parser.add_argument('--max-depth', type=int, default=10,
                        help='Maximum depth of trees')
    parser.add_argument('--min-samples-split', type=int, default=2,
                        help='Minimum samples required to split')
    parser.add_argument('--min-samples-leaf', type=int, default=1,
                        help='Minimum samples required at leaf node')
    parser.add_argument('--data-dir', type=str, default='titanic_preprocessing',
                        help='Directory containing preprocessed data')
    parser.add_argument('--tracking-uri', type=str,
                        default='',
                        help='MLflow tracking URI (leave empty for local)')
    return parser.parse_args()


def load_data(data_dir: str) -> tuple:
    """Load preprocessed data and clean non-numeric columns."""
    X_train = pd.read_csv(os.path.join(data_dir, 'X_train.csv'))
    X_test = pd.read_csv(os.path.join(data_dir, 'X_test.csv'))
    y_train = pd.read_csv(os.path.join(data_dir, 'y_train.csv')).values.ravel()
    y_test = pd.read_csv(os.path.join(data_dir, 'y_test.csv')).values.ravel()

    drop_cols = ['PassengerId', 'Name', 'Ticket', 'Cabin']
    X_train = X_train.drop(columns=[c for c in drop_cols if c in X_train.columns])
    X_test = X_test.drop(columns=[c for c in drop_cols if c in X_test.columns])

    string_cols = X_train.select_dtypes(include=['object']).columns.tolist()
    if string_cols:
        X_train = X_train.drop(columns=string_cols)
        X_test = X_test.drop(columns=string_cols)
        print(f'[INFO] Dropped string columns: {string_cols}')

    print(f'Data loaded: train={X_train.shape}, test={X_test.shape}')
    return X_train, X_test, y_train, y_test


def log_artifacts(model, X_test, y_test, feature_names):
    """Log model artifacts: confusion matrix, feature importance, metrics."""
    y_pred = model.predict(X_test)
    y_proba = model.predict_proba(X_test)[:, 1]

    metrics = {
        'accuracy': accuracy_score(y_test, y_pred),
        'precision': precision_score(y_test, y_pred),
        'recall': recall_score(y_test, y_pred),
        'f1_score': f1_score(y_test, y_pred),
        'roc_auc': roc_auc_score(y_test, y_proba)
    }

    for name, value in metrics.items():
        mlflow.log_metric(name, value)

    cm = confusion_matrix(y_test, y_pred)
    plt.figure(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=['Not Survived', 'Survived'],
                yticklabels=['Not Survived', 'Survived'])
    plt.title('Confusion Matrix')
    plt.ylabel('Actual')
    plt.xlabel('Predicted')
    plt.tight_layout()
    cm_path = 'confusion_matrix.png'
    plt.savefig(cm_path, dpi=100, bbox_inches='tight')
    plt.close()
    mlflow.log_artifact(cm_path)

    importances = model.feature_importances_
    indices = np.argsort(importances)[::-1]
    plt.figure(figsize=(8, 5))
    plt.bar(range(len(importances)), importances[indices], color='#2E86AB')
    plt.xticks(range(len(importances)), [feature_names[i] for i in indices],
               rotation=45, ha='right')
    plt.title('Feature Importance')
    plt.ylabel('Importance')
    plt.tight_layout()
    fi_path = 'feature_importance.png'
    plt.savefig(fi_path, dpi=100, bbox_inches='tight')
    plt.close()
    mlflow.log_artifact(fi_path)

    metrics_path = 'metrics.json'
    with open(metrics_path, 'w') as f:
        json.dump(metrics, f, indent=2)
    mlflow.log_artifact(metrics_path)

    return metrics


def main():
    args = parse_args()

    print('=' * 60)
    print('MLPROJECT CI - TITANIC SURVIVAL PREDICTION')
    print('=' * 60)
    print(f'Parameters: n_estimators={args.n_estimators}, '
          f'max_depth={args.max_depth}')
    print(f'Tracking URI: {args.tracking_uri}')

    if args.tracking_uri:
        mlflow.set_tracking_uri(args.tracking_uri)
    mlflow.set_experiment('Titanic_Survival_CI')

    X_train, X_test, y_train, y_test = load_data(args.data_dir)
    feature_names = list(X_train.columns)

    with mlflow.start_run(run_name='RandomForest_CI'):
        params = {
            'n_estimators': args.n_estimators,
            'max_depth': args.max_depth,
            'min_samples_split': args.min_samples_split,
            'min_samples_leaf': args.min_samples_leaf,
            'random_state': 42
        }
        mlflow.log_params(params)

        model = RandomForestClassifier(**params, n_jobs=-1)
        model.fit(X_train, y_train)

        metrics = log_artifacts(model, X_test, y_test, feature_names)

        mlflow.sklearn.log_model(model, 'model')

        print(f'\nMetrics:')
        for k, v in metrics.items():
            print(f'  {k}: {v:.4f}')

    print('\n[SUCCESS] Training completed! Model logged to MLflow.')
    print('=' * 60)


if __name__ == '__main__':
    main()
