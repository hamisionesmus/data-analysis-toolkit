"""
Machine Learning Model Training Module
Advanced ML pipeline with model selection, hyperparameter tuning, and evaluation
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, cross_val_score, GridSearchCV
from sklearn.preprocessing import StandardScaler, LabelEncoder, OneHotEncoder
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
import xgboost as xgb
import lightgbm as lgb
from typing import Dict, List, Tuple, Optional, Union
import logging
import joblib
from pathlib import Path
import json
import warnings
warnings.filterwarnings('ignore')

logger = logging.getLogger(__name__)

class ModelTrainer:
    """Advanced ML model trainer with comprehensive pipeline"""

    def __init__(self, random_state: int = 42):
        self.random_state = random_state
        self.models = {}
        self.best_model = None
        self.best_params = {}
        self.feature_importance = {}
        self._setup_models()

    def _setup_models(self):
        """Initialize ML models with default parameters"""
        self.models = {
            'logistic_regression': {
                'model': LogisticRegression(random_state=self.random_state, max_iter=1000),
                'params': {
                    'C': [0.1, 1.0, 10.0],
                    'penalty': ['l1', 'l2'],
                    'solver': ['liblinear', 'saga']
                }
            },
            'random_forest': {
                'model': RandomForestClassifier(random_state=self.random_state),
                'params': {
                    'n_estimators': [100, 200, 300],
                    'max_depth': [10, 20, None],
                    'min_samples_split': [2, 5, 10],
                    'min_samples_leaf': [1, 2, 4]
                }
            },
            'gradient_boosting': {
                'model': GradientBoostingClassifier(random_state=self.random_state),
                'params': {
                    'n_estimators': [100, 200],
                    'learning_rate': [0.01, 0.1, 0.2],
                    'max_depth': [3, 5, 7]
                }
            },
            'xgboost': {
                'model': xgb.XGBClassifier(random_state=self.random_state, eval_metric='logloss'),
                'params': {
                    'n_estimators': [100, 200],
                    'learning_rate': [0.01, 0.1, 0.2],
                    'max_depth': [3, 5, 7],
                    'subsample': [0.8, 1.0]
                }
            },
            'lightgbm': {
                'model': lgb.LGBMClassifier(random_state=self.random_state, verbosity=-1),
                'params': {
                    'n_estimators': [100, 200],
                    'learning_rate': [0.01, 0.1, 0.2],
                    'max_depth': [3, 5, 7],
                    'num_leaves': [31, 63, 127]
                }
            }
        }

    def preprocess_data(self, X: pd.DataFrame, y: pd.Series,
                       categorical_features: Optional[List[str]] = None,
                       numeric_features: Optional[List[str]] = None) -> Tuple[pd.DataFrame, pd.Series]:
        """Advanced data preprocessing pipeline"""

        # Identify feature types if not provided
        if categorical_features is None:
            categorical_features = X.select_dtypes(include=['object', 'category']).columns.tolist()
        if numeric_features is None:
            numeric_features = X.select_dtypes(include=[np.number]).columns.tolist()

        logger.info(f"Preprocessing {len(numeric_features)} numeric and {len(categorical_features)} categorical features")

        # Create preprocessing pipeline
        numeric_transformer = Pipeline(steps=[
            ('scaler', StandardScaler())
        ])

        categorical_transformer = Pipeline(steps=[
            ('encoder', OneHotEncoder(handle_unknown='ignore', sparse=False))
        ])

        preprocessor = ColumnTransformer(
            transformers=[
                ('num', numeric_transformer, numeric_features),
                ('cat', categorical_transformer, categorical_features)
            ])

        # Fit and transform
        X_processed = preprocessor.fit_transform(X)

        # Get feature names after preprocessing
        feature_names = []
        if numeric_features:
            feature_names.extend(numeric_features)
        if categorical_features:
            # Get encoded categorical feature names
            cat_encoder = preprocessor.named_transformers_['cat']['encoder']
            cat_feature_names = []
            for i, feature in enumerate(categorical_features):
                categories = cat_encoder.categories_[i]
                cat_feature_names.extend([f"{feature}_{cat}" for cat in categories])
            feature_names.extend(cat_feature_names)

        X_processed = pd.DataFrame(X_processed, columns=feature_names, index=X.index)

        logger.info(f"Preprocessing completed. Shape: {X_processed.shape}")
        return X_processed, y

    def handle_imbalanced_data(self, X: pd.DataFrame, y: pd.Series,
                             method: str = 'smote') -> Tuple[pd.DataFrame, pd.Series]:
        """Handle imbalanced datasets"""
        if method == 'smote':
            smote = SMOTE(random_state=self.random_state)
            X_resampled, y_resampled = smote.fit_resample(X, y)
            logger.info(f"SMOTE applied. Original: {len(y)}, Resampled: {len(y_resampled)}")
            return X_resampled, y_resampled
        else:
            logger.warning(f"Unknown imbalance handling method: {method}")
            return X, y

    def train_models(self, X: pd.DataFrame, y: pd.Series,
                    test_size: float = 0.2, cv_folds: int = 5) -> Dict:
        """Train and evaluate all models with cross-validation"""

        # Split data
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=self.random_state, stratify=y
        )

        results = {}

        for model_name, model_config in self.models.items():
            logger.info(f"Training {model_name}...")

            try:
                # Create pipeline with preprocessing
                pipeline = ImbPipeline([
                    ('smote', SMOTE(random_state=self.random_state)),
                    ('classifier', model_config['model'])
                ])

                # Hyperparameter tuning
                grid_search = GridSearchCV(
                    pipeline,
                    {'classifier__' + key: value for key, value in model_config['params'].items()},
                    cv=cv_folds,
                    scoring='f1_weighted',
                    n_jobs=-1
                )

                grid_search.fit(X_train, y_train)

                # Evaluate on test set
                y_pred = grid_search.predict(X_test)
                y_pred_proba = grid_search.predict_proba(X_test)[:, 1] if hasattr(grid_search, 'predict_proba') else None

                # Calculate metrics
                results[model_name] = {
                    'best_params': grid_search.best_params_,
                    'best_score': grid_search.best_score_,
                    'test_accuracy': grid_search.score(X_test, y_test),
                    'classification_report': classification_report(y_test, y_pred, output_dict=True),
                    'confusion_matrix': confusion_matrix(y_test, y_pred).tolist(),
                    'roc_auc': roc_auc_score(y_test, y_pred_proba) if y_pred_proba is not None else None,
                    'model': grid_search.best_estimator_
                }

                logger.info(f"{model_name} - Best CV Score: {grid_search.best_score_:.4f}")

            except Exception as e:
                logger.error(f"Error training {model_name}: {e}")
                results[model_name] = {'error': str(e)}

        # Select best model
        best_model_name = max(results.keys(),
                            key=lambda x: results[x].get('best_score', 0) if 'error' not in results[x] else 0)

        self.best_model = results[best_model_name]['model']
        self.best_params = results[best_model_name]['best_params']

        # Feature importance for tree-based models
        if hasattr(self.best_model.named_steps['classifier'], 'feature_importances_'):
            self.feature_importance = dict(zip(X.columns,
                                             self.best_model.named_steps['classifier'].feature_importances_))

        logger.info(f"Best model: {best_model_name} with score: {results[best_model_name]['best_score']:.4f}")

        return results

    def save_model(self, filepath: Union[str, Path]):
        """Save trained model to disk"""
        if self.best_model is None:
            raise ValueError("No trained model available")

        filepath = Path(filepath)
        filepath.parent.mkdir(parents=True, exist_ok=True)

        model_data = {
            'model': self.best_model,
            'best_params': self.best_params,
            'feature_importance': self.feature_importance,
            'random_state': self.random_state
        }

        joblib.dump(model_data, filepath)
        logger.info(f"Model saved to {filepath}")

    def load_model(self, filepath: Union[str, Path]) -> Dict:
        """Load trained model from disk"""
        model_data = joblib.load(filepath)
        self.best_model = model_data['model']
        self.best_params = model_data['best_params']
        self.feature_importance = model_data.get('feature_importance', {})

        logger.info(f"Model loaded from {filepath}")
        return model_data

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        """Make predictions with trained model"""
        if self.best_model is None:
            raise ValueError("No trained model available")

        return self.best_model.predict(X)

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        """Make probability predictions with trained model"""
        if self.best_model is None:
            raise ValueError("No trained model available")

        if hasattr(self.best_model, 'predict_proba'):
            return self.best_model.predict_proba(X)
        else:
            raise ValueError("Model does not support probability predictions")

    def get_model_summary(self) -> Dict:
        """Get comprehensive model summary"""
        if self.best_model is None:
            return {'error': 'No trained model available'}

        return {
            'best_params': self.best_params,
            'feature_importance': self.feature_importance,
            'model_type': type(self.best_model.named_steps['classifier']).__name__,
            'has_feature_importance': bool(self.feature_importance)
        }