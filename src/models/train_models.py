"""
Model training and evaluation - Classification approach.
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from xgboost import XGBClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, confusion_matrix, classification_report
)
import joblib
import os
import logging
import matplotlib.pyplot as plt
import seaborn as sns
import json

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class CrisisPerformancePredictor:
    """Train and evaluate crisis performance prediction models."""
    
    def __init__(self, data_path: str = 'data/processed/ml_dataset.csv'):
        self.data_path = data_path
        self.models = {}
        self.scaler = None
        self.feature_names = None
        self.results = {}
        
        # Load data
        self.load_and_prepare_data()
    
    def load_and_prepare_data(self):
        """Load and prepare ML dataset."""
        df = pd.read_csv(self.data_path)
        
        logger.info(f"Loaded dataset: {df.shape}")
        
        # Define features and target
        exclude_cols = ['ticker', 'crisis', 'return', 'max_drawdown', 'volatility_perf']
        self.feature_names = [c for c in df.columns if c not in exclude_cols]
        
        # Remove beta if it exists (all NaN)
        if 'beta' in self.feature_names:
            self.feature_names.remove('beta')
        
        X = df[self.feature_names]
        
        # Create binary target: top quartile performers = 1, rest = 0
        y = (df['return'] > df['return'].quantile(0.75)).astype(int)
        
        logger.info(f"Features: {len(self.feature_names)}")
        logger.info(f"Feature names: {self.feature_names}")
        logger.info(f"Target distribution: {y.value_counts().to_dict()}")
        
        # Handle missing values
        X = X.fillna(X.median())
        
        # Time-based split (critical!)
        # Train on 2008 + 2020, test on 2022
        train_mask = df['crisis'].isin(['2008_financial', '2020_covid'])
        test_mask = df['crisis'] == '2022_inflation'
        
        self.X_train = X[train_mask]
        self.X_test = X[test_mask]
        self.y_train = y[train_mask]
        self.y_test = y[test_mask]
        
        # Scale features
        self.scaler = StandardScaler()
        self.X_train_scaled = self.scaler.fit_transform(self.X_train)
        self.X_test_scaled = self.scaler.transform(self.X_test)
        
        logger.info(f"Train set: {self.X_train.shape}")
        logger.info(f"Test set: {self.X_test.shape}")
        logger.info(f"Train target distribution: {self.y_train.value_counts().to_dict()}")
        logger.info(f"Test target distribution: {self.y_test.value_counts().to_dict()}")
    
    def train_all_models(self):
        """Train multiple models."""
        
        models_to_train = {
            'Logistic Regression': LogisticRegression(max_iter=1000, random_state=42),
            'Random Forest': RandomForestClassifier(
                n_estimators=100,
                max_depth=10,
                min_samples_split=10,
                random_state=42
            ),
            'Gradient Boosting': GradientBoostingClassifier(
                n_estimators=100,
                max_depth=5,
                learning_rate=0.1,
                random_state=42
            ),
            'XGBoost': XGBClassifier(
                n_estimators=100,
                max_depth=5,
                learning_rate=0.1,
                random_state=42,
                eval_metric='logloss'
            )
        }
        
        for name, model in models_to_train.items():
            logger.info(f"\nTraining {name}...")
            
            # Train
            model.fit(self.X_train_scaled, self.y_train)
            
            # Predict
            y_pred_train = model.predict(self.X_train_scaled)
            y_pred_test = model.predict(self.X_test_scaled)
            y_prob_test = model.predict_proba(self.X_test_scaled)[:, 1]
            
            # Evaluate
            metrics = {
                'train_accuracy': accuracy_score(self.y_train, y_pred_train),
                'test_accuracy': accuracy_score(self.y_test, y_pred_test),
                'precision': precision_score(self.y_test, y_pred_test, zero_division=0),
                'recall': recall_score(self.y_test, y_pred_test, zero_division=0),
                'f1': f1_score(self.y_test, y_pred_test, zero_division=0),
                'auc': roc_auc_score(self.y_test, y_prob_test) if len(np.unique(self.y_test)) > 1 else 0
            }
            
            self.models[name] = model
            self.results[name] = metrics
            
            logger.info(f"  Train Accuracy: {metrics['train_accuracy']:.3f}")
            logger.info(f"  Test Accuracy: {metrics['test_accuracy']:.3f}")
            logger.info(f"  Precision: {metrics['precision']:.3f}")
            logger.info(f"  Recall: {metrics['recall']:.3f}")
            logger.info(f"  F1: {metrics['f1']:.3f}")
            logger.info(f"  AUC: {metrics['auc']:.3f}")
        
        return self.results
    
    def get_feature_importance(self, model_name: str = 'XGBoost') -> pd.DataFrame:
        """Get feature importance from tree-based model."""
        
        model = self.models.get(model_name)
        
        if model is None:
            logger.error(f"Model {model_name} not found")
            return None
        
        if hasattr(model, 'feature_importances_'):
            importance = pd.DataFrame({
                'feature': self.feature_names,
                'importance': model.feature_importances_
            }).sort_values('importance', ascending=False)
            
            return importance
        else:
            logger.warning(f"{model_name} doesn't have feature_importances_")
            return None
    
    def plot_results(self, save_dir: str = 'docs/images'):
        """Create visualizations of results."""
        os.makedirs(save_dir, exist_ok=True)
        
        # 1. Model comparison
        results_df = pd.DataFrame(self.results).T
        
        fig, axes = plt.subplots(2, 3, figsize=(15, 10))
        axes = axes.flatten()
        
        metrics = ['test_accuracy', 'precision', 'recall', 'f1', 'auc']
        
        for idx, metric in enumerate(metrics):
            ax = axes[idx]
            results_df[metric].plot(kind='bar', ax=ax, color='steelblue')
            ax.set_title(f'{metric.replace("_", " ").title()}')
            ax.set_ylabel('Score')
            ax.set_ylim(0, 1)
            ax.grid(axis='y', alpha=0.3)
            plt.setp(ax.xaxis.get_majorticklabels(), rotation=45, ha='right')
        
        axes[-1].axis('off')
        
        plt.tight_layout()
        plt.savefig(os.path.join(save_dir, 'model_comparison.png'), dpi=300, bbox_inches='tight')
        plt.close()
        
        logger.info("✓ Saved model comparison plot")
        
        # 2. Feature importance (for best model)
        best_model = max(self.results, key=lambda x: self.results[x]['test_accuracy'])
        importance = self.get_feature_importance(best_model)
        
        if importance is not None:
            fig, ax = plt.subplots(figsize=(10, 8))
            
            top_features = importance.head(15)
            ax.barh(range(len(top_features)), top_features['importance'], color='steelblue')
            ax.set_yticks(range(len(top_features)))
            ax.set_yticklabels(top_features['feature'])
            ax.invert_yaxis()
            ax.set_xlabel('Importance')
            ax.set_title(f'Top 15 Features - {best_model}')
            ax.grid(axis='x', alpha=0.3)
            
            plt.tight_layout()
            plt.savefig(os.path.join(save_dir, 'feature_importance.png'), dpi=300, bbox_inches='tight')
            plt.close()
            
            logger.info("✓ Saved feature importance plot")
        
        # 3. Confusion matrix for best model
        model = self.models[best_model]
        y_pred = model.predict(self.X_test_scaled)
        
        cm = confusion_matrix(self.y_test, y_pred)
        
        fig, ax = plt.subplots(figsize=(8, 6))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=ax)
        ax.set_title(f'Confusion Matrix - {best_model}')
        ax.set_ylabel('True Label')
        ax.set_xlabel('Predicted Label')
        
        plt.tight_layout()
        plt.savefig(os.path.join(save_dir, 'confusion_matrix.png'), dpi=300, bbox_inches='tight')
        plt.close()
        
        logger.info("✓ Saved confusion matrix")
    
    def save_models(self, model_dir: str = 'models'):
        """Save trained models."""
        os.makedirs(model_dir, exist_ok=True)
        
        # Save best model
        best_model_name = max(self.results, key=lambda x: self.results[x]['test_accuracy'])
        best_model = self.models[best_model_name]
        
        model_path = os.path.join(model_dir, 'best_model.pkl')
        scaler_path = os.path.join(model_dir, 'scaler.pkl')
        
        joblib.dump(best_model, model_path)
        joblib.dump(self.scaler, scaler_path)
        
        # Save feature names
        with open(os.path.join(model_dir, 'feature_names.json'), 'w') as f:
            json.dump(self.feature_names, f)
        
        logger.info(f"✓ Saved best model: {best_model_name}")
        
        return best_model_name
    
    def generate_report(self) -> str:
        """Generate text report of results."""
        
        report = []
        report.append("=" * 60)
        report.append("CRISIS RESILIENCE PREDICTION - MODEL RESULTS")
        report.append("=" * 60)
        report.append("")
        
        report.append(f"Dataset: {self.data_path}")
        report.append(f"Training samples: {len(self.X_train)}")
        report.append(f"Test samples: {len(self.X_test)}")
        report.append(f"Number of features: {len(self.feature_names)}")
        report.append("")
        
        report.append("MODEL PERFORMANCE:")
        report.append("-" * 60)
        
        results_df = pd.DataFrame(self.results).T
        report.append(results_df.to_string())
        report.append("")
        
        # Best model
        best_model = max(self.results, key=lambda x: self.results[x]['test_accuracy'])
        report.append(f"BEST MODEL: {best_model}")
        report.append(f"Test Accuracy: {self.results[best_model]['test_accuracy']:.3f}")
        report.append(f"AUC-ROC: {self.results[best_model]['auc']:.3f}")
        report.append("")
        
        # Feature importance
        importance = self.get_feature_importance(best_model)
        if importance is not None:
            report.append("TOP 10 MOST IMPORTANT FEATURES:")
            report.append("-" * 60)
            for idx, row in importance.head(10).iterrows():
                report.append(f"{row['feature']:30s} {row['importance']:.4f}")
        
        report.append("")
        report.append("=" * 60)
        
        report_text = "\n".join(report)
        
        # Save report
        os.makedirs('docs', exist_ok=True)
        with open('docs/model_results.txt', 'w') as f:
            f.write(report_text)
        
        logger.info("✓ Generated report")
        
        return report_text


if __name__ == "__main__":
    
    print("\n" + "="*60)
    print("TRAINING CRISIS RESILIENCE PREDICTION MODELS")
    print("="*60 + "\n")
    
    # Initialize predictor
    predictor = CrisisPerformancePredictor()
    
    # Train all models
    print("\n1. Training models...")
    results = predictor.train_all_models()
    
    # Plot results
    print("\n2. Creating visualizations...")
    predictor.plot_results()
    
    # Save models
    print("\n3. Saving models...")
    best_model = predictor.save_models()
    
    # Generate report
    print("\n4. Generating report...")
    report = predictor.generate_report()
    
    print("\n" + report)
    
    print("\n✓ TRAINING COMPLETE!")
    print("\nOutputs:")
    print("  - Models saved in: models/")
    print("  - Plots saved in: docs/images/")
    print("  - Report saved in: docs/model_results.txt")