"""
Neural Network Trainer Module
Advanced neural network implementations using TensorFlow/Keras
"""

import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, models, optimizers, callbacks
from tensorflow.keras.preprocessing.sequence import pad_sequences
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import classification_report, confusion_matrix, mean_squared_error, r2_score
import matplotlib.pyplot as plt
import seaborn as sns
import json
import logging
from typing import Dict, List, Optional, Tuple, Union, Any
import time
from datetime import datetime
import os

logger = logging.getLogger(__name__)

class NeuralNetworkTrainer:
    """Advanced neural network trainer with multiple architectures"""

    def __init__(self, config: Optional[Dict] = None):
        self.config = config or self._get_default_config()
        self.models = {}
        self.histories = {}
        self.scalers = {}
        self.encoders = {}

        # Set random seeds for reproducibility
        tf.random.set_seed(self.config['random_seed'])
        np.random.seed(self.config['random_seed'])

    def _get_default_config(self) -> Dict:
        """Get default configuration"""
        return {
            'random_seed': 42,
            'validation_split': 0.2,
            'test_split': 0.1,
            'batch_size': 32,
            'epochs': 100,
            'early_stopping_patience': 10,
            'learning_rate': 0.001,
            'dropout_rate': 0.2,
            'l2_regularization': 0.01
        }

    def train_network(self, data: pd.DataFrame, config: Optional[Dict] = None) -> Dict[str, Any]:
        """
        Train neural network with automatic architecture selection

        Args:
            data: Input dataframe
            config: Training configuration

        Returns:
            Dictionary containing training results and metrics
        """
        start_time = time.time()

        # Update config
        if config:
            self.config.update(config)

        # Determine problem type and prepare data
        problem_type = self._determine_problem_type(data)
        X_train, X_val, X_test, y_train, y_val, y_test = self._prepare_data(data, problem_type)

        # Build model
        model = self._build_model(X_train.shape[1:], problem_type)

        # Compile model
        model = self._compile_model(model, problem_type)

        # Setup callbacks
        callbacks_list = self._setup_callbacks()

        # Train model
        logger.info(f"Training {problem_type} neural network...")
        history = model.fit(
            X_train, y_train,
            validation_data=(X_val, y_val),
            epochs=self.config['epochs'],
            batch_size=self.config['batch_size'],
            callbacks=callbacks_list,
            verbose=1
        )

        # Evaluate model
        evaluation_results = self._evaluate_model(model, X_test, y_test, problem_type)

        # Generate predictions
        predictions = self._generate_predictions(model, X_test, problem_type)

        # Create visualizations
        plots = self._create_training_plots(history, problem_type)

        # Store results
        model_name = f"nn_{problem_type}_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
        self.models[model_name] = model
        self.histories[model_name] = history.history

        training_time = time.time() - start_time

        results = {
            'model_name': model_name,
            'problem_type': problem_type,
            'architecture': self._get_model_summary(model),
            'training_config': self.config.copy(),
            'training_time': training_time,
            'epochs_trained': len(history.history['loss']),
            'evaluation_results': evaluation_results,
            'predictions': predictions,
            'plots': plots,
            'feature_importance': self._calculate_feature_importance(model, X_test),
            'model_metrics': self._calculate_model_metrics(history.history, problem_type)
        }

        logger.info(f"Neural network training completed in {training_time:.2f} seconds")
        return results

    def _determine_problem_type(self, data: pd.DataFrame) -> str:
        """Determine if this is a classification or regression problem"""
        # Get last column as target (common assumption)
        target_col = data.columns[-1]
        target_values = data[target_col].dropna()

        # Check if target is numeric
        if pd.api.types.is_numeric_dtype(target_values):
            # Check number of unique values
            unique_count = target_values.nunique()
            total_count = len(target_values)

            # If few unique values relative to total, treat as classification
            if unique_count <= max(10, total_count * 0.05):
                return 'classification'
            else:
                return 'regression'
        else:
            return 'classification'

    def _prepare_data(self, data: pd.DataFrame, problem_type: str) -> Tuple:
        """Prepare data for neural network training"""
        # Separate features and target
        X = data.iloc[:, :-1]
        y = data.iloc[:, -1]

        # Handle categorical features
        X_encoded = self._encode_categorical_features(X)

        # Scale numerical features
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X_encoded)
        self.scalers['feature_scaler'] = scaler

        # Encode target if classification
        if problem_type == 'classification':
            if not pd.api.types.is_numeric_dtype(y):
                encoder = LabelEncoder()
                y_encoded = encoder.fit_transform(y)
                self.encoders['target_encoder'] = encoder
                y_final = y_encoded
            else:
                y_final = y.values
        else:
            y_final = y.values

        # Split data
        X_temp, X_test, y_temp, y_test = train_test_split(
            X_scaled, y_final,
            test_size=self.config['test_split'],
            random_state=self.config['random_seed'],
            stratify=y_final if problem_type == 'classification' else None
        )

        X_train, X_val, y_train, y_val = train_test_split(
            X_temp, y_temp,
            test_size=self.config['validation_split'],
            random_state=self.config['random_seed'],
            stratify=y_temp if problem_type == 'classification' else None
        )

        return X_train, X_val, X_test, y_train, y_val, y_test

    def _encode_categorical_features(self, X: pd.DataFrame) -> np.ndarray:
        """Encode categorical features"""
        encoded_features = []

        for col in X.columns:
            if pd.api.types.is_categorical_dtype(X[col]) or X[col].dtype == 'object':
                encoder = LabelEncoder()
                encoded = encoder.fit_transform(X[col].astype(str))
                self.encoders[f'feature_{col}_encoder'] = encoder
                encoded_features.append(encoded.reshape(-1, 1))
            else:
                encoded_features.append(X[col].values.reshape(-1, 1))

        return np.hstack(encoded_features)

    def _build_model(self, input_shape: Tuple, problem_type: str) -> keras.Model:
        """Build neural network model"""
        inputs = layers.Input(shape=input_shape)

        # Input layer
        x = layers.Dense(128, activation='relu',
                        kernel_regularizer=keras.regularizers.l2(self.config['l2_regularization']))(inputs)
        x = layers.BatchNormalization()(x)
        x = layers.Dropout(self.config['dropout_rate'])(x)

        # Hidden layers
        for units in [64, 32, 16]:
            x = layers.Dense(units, activation='relu',
                           kernel_regularizer=keras.regularizers.l2(self.config['l2_regularization']))(x)
            x = layers.BatchNormalization()(x)
            x = layers.Dropout(self.config['dropout_rate'])(x)

        # Output layer
        if problem_type == 'classification':
            # Determine number of classes
            num_classes = len(np.unique(self._get_target_values()))
            if num_classes == 2:
                outputs = layers.Dense(1, activation='sigmoid')(x)
            else:
                outputs = layers.Dense(num_classes, activation='softmax')(x)
        else:
            outputs = layers.Dense(1)(x)

        model = models.Model(inputs=inputs, outputs=outputs)
        return model

    def _get_target_values(self) -> np.ndarray:
        """Get target values for determining number of classes"""
        # This is a placeholder - in real implementation, store target values during preparation
        return np.array([0, 1])  # Default binary

    def _compile_model(self, model: keras.Model, problem_type: str) -> keras.Model:
        """Compile model with appropriate loss and metrics"""
        optimizer = optimizers.Adam(learning_rate=self.config['learning_rate'])

        if problem_type == 'classification':
            num_classes = len(np.unique(self._get_target_values()))
            if num_classes == 2:
                loss = 'binary_crossentropy'
                metrics = ['accuracy', keras.metrics.AUC()]
            else:
                loss = 'categorical_crossentropy'
                metrics = ['accuracy']
        else:
            loss = 'mean_squared_error'
            metrics = ['mae', 'mse']

        model.compile(optimizer=optimizer, loss=loss, metrics=metrics)
        return model

    def _setup_callbacks(self) -> List[callbacks.Callback]:
        """Setup training callbacks"""
        callbacks_list = [
            callbacks.EarlyStopping(
                monitor='val_loss',
                patience=self.config['early_stopping_patience'],
                restore_best_weights=True,
                verbose=1
            ),
            callbacks.ReduceLROnPlateau(
                monitor='val_loss',
                factor=0.5,
                patience=5,
                min_lr=1e-6,
                verbose=1
            ),
            callbacks.ModelCheckpoint(
                filepath='best_model.h5',
                monitor='val_loss',
                save_best_only=True,
                verbose=1
            ),
            callbacks.TensorBoard(
                log_dir=f'logs/{datetime.now().strftime("%Y%m%d_%H%M%S")}',
                histogram_freq=1,
                write_graph=True
            )
        ]

        return callbacks_list

    def _evaluate_model(self, model: keras.Model, X_test: np.ndarray,
                       y_test: np.ndarray, problem_type: str) -> Dict[str, Any]:
        """Evaluate model performance"""
        # Get predictions
        y_pred = model.predict(X_test)

        if problem_type == 'classification':
            # Convert predictions to class labels
            if y_pred.shape[1] == 1:  # Binary classification
                y_pred_classes = (y_pred > 0.5).astype(int).flatten()
            else:  # Multi-class classification
                y_pred_classes = np.argmax(y_pred, axis=1)

            # Calculate metrics
            report = classification_report(y_test, y_pred_classes, output_dict=True)
            conf_matrix = confusion_matrix(y_test, y_pred_classes).tolist()

            return {
                'classification_report': report,
                'confusion_matrix': conf_matrix,
                'accuracy': report['accuracy'],
                'macro_avg_f1': report['macro avg']['f1-score']
            }
        else:
            # Regression metrics
            mse = mean_squared_error(y_test, y_pred.flatten())
            rmse = np.sqrt(mse)
            r2 = r2_score(y_test, y_pred.flatten())

            return {
                'mse': mse,
                'rmse': rmse,
                'r2_score': r2,
                'mean_absolute_error': np.mean(np.abs(y_test - y_pred.flatten()))
            }

    def _generate_predictions(self, model: keras.Model, X_test: np.ndarray,
                            problem_type: str) -> Dict[str, Any]:
        """Generate predictions with confidence intervals"""
        predictions = model.predict(X_test)

        if problem_type == 'classification':
            if predictions.shape[1] == 1:  # Binary
                probabilities = predictions.flatten()
                predicted_classes = (probabilities > 0.5).astype(int)
            else:  # Multi-class
                probabilities = predictions
                predicted_classes = np.argmax(predictions, axis=1)

            return {
                'predicted_classes': predicted_classes.tolist(),
                'probabilities': probabilities.tolist(),
                'confidence_scores': np.max(probabilities, axis=1).tolist()
            }
        else:
            return {
                'predictions': predictions.flatten().tolist(),
                'prediction_intervals': self._calculate_prediction_intervals(predictions)
            }

    def _calculate_prediction_intervals(self, predictions: np.ndarray) -> List[List[float]]:
        """Calculate prediction intervals for regression"""
        # Simple implementation - in practice, you'd use more sophisticated methods
        std_dev = np.std(predictions)
        intervals = []

        for pred in predictions.flatten():
            lower = pred - 1.96 * std_dev
            upper = pred + 1.96 * std_dev
            intervals.append([float(lower), float(upper)])

        return intervals

    def _create_training_plots(self, history: keras.callbacks.History, problem_type: str) -> Dict[str, str]:
        """Create training visualization plots"""
        plots = {}

        # Loss plot
        plt.figure(figsize=(12, 4))

        plt.subplot(1, 3, 1)
        plt.plot(history.history['loss'], label='Training Loss')
        plt.plot(history.history['val_loss'], label='Validation Loss')
        plt.title('Model Loss')
        plt.xlabel('Epoch')
        plt.ylabel('Loss')
        plt.legend()

        # Metric plot
        plt.subplot(1, 3, 2)
        if problem_type == 'classification':
            metric_name = 'accuracy'
            metric_label = 'Accuracy'
        else:
            metric_name = 'mae'
            metric_label = 'MAE'

        if metric_name in history.history:
            plt.plot(history.history[metric_name], label=f'Training {metric_label}')
            plt.plot(history.history[f'val_{metric_name}'], label=f'Validation {metric_label}')
            plt.title(f'Model {metric_label}')
            plt.xlabel('Epoch')
            plt.ylabel(metric_label)
            plt.legend()

        # Learning rate plot
        plt.subplot(1, 3, 3)
        # This would require custom callback to track learning rate
        plt.title('Learning Rate Schedule')
        plt.xlabel('Epoch')
        plt.ylabel('Learning Rate')

        # Save plot
        plot_path = f'neural_network_training_{datetime.now().strftime("%Y%m%d_%H%M%S")}.png'
        plt.tight_layout()
        plt.savefig(plot_path, dpi=300, bbox_inches='tight')
        plt.close()

        plots['training_history'] = plot_path
        return plots

    def _calculate_feature_importance(self, model: keras.Model, X_test: np.ndarray) -> Dict[str, float]:
        """Calculate feature importance using permutation importance"""
        # This is a simplified implementation
        # In practice, you'd use more sophisticated methods
        baseline_predictions = model.predict(X_test)

        importance_scores = {}
        for i in range(X_test.shape[1]):
            # Permute feature
            X_permuted = X_test.copy()
            np.random.shuffle(X_permuted[:, i])

            # Calculate performance drop
            permuted_predictions = model.predict(X_permuted)
            importance = np.mean(np.abs(baseline_predictions - permuted_predictions))
            importance_scores[f'feature_{i}'] = float(importance)

        return importance_scores

    def _calculate_model_metrics(self, history: Dict[str, List[float]], problem_type: str) -> Dict[str, Any]:
        """Calculate comprehensive model metrics"""
        metrics = {
            'final_training_loss': history['loss'][-1],
            'final_validation_loss': history['val_loss'][-1],
            'best_epoch': np.argmin(history['val_loss']) + 1,
            'total_epochs': len(history['loss']),
            'early_stopped': len(history['loss']) < self.config['epochs']
        }

        if problem_type == 'classification':
            if 'accuracy' in history:
                metrics['final_training_accuracy'] = history['accuracy'][-1]
                metrics['final_validation_accuracy'] = history['val_accuracy'][-1]
                metrics['best_accuracy_epoch'] = np.argmax(history['val_accuracy']) + 1
        else:
            if 'mae' in history:
                metrics['final_training_mae'] = history['mae'][-1]
                metrics['final_validation_mae'] = history['val_mae'][-1]

        return metrics

    def _get_model_summary(self, model: keras.Model) -> Dict[str, Any]:
        """Get model architecture summary"""
        summary_lines = []
        model.summary(print_fn=lambda x: summary_lines.append(x))

        return {
            'architecture': '\n'.join(summary_lines),
            'total_parameters': model.count_params(),
            'trainable_parameters': sum([layer.count_params() for layer in model.layers if layer.trainable]),
            'layers': len(model.layers),
            'input_shape': model.input_shape,
            'output_shape': model.output_shape
        }

    def save_model(self, model_name: str, filepath: str):
        """Save trained model"""
        if model_name in self.models:
            self.models[model_name].save(filepath)
            logger.info(f"Model {model_name} saved to {filepath}")
        else:
            raise ValueError(f"Model {model_name} not found")

    def load_model(self, filepath: str, model_name: str):
        """Load saved model"""
        model = keras.models.load_model(filepath)
        self.models[model_name] = model
        logger.info(f"Model loaded from {filepath} as {model_name}")
        return model

    def predict(self, model_name: str, data: pd.DataFrame) -> np.ndarray:
        """Make predictions with trained model"""
        if model_name not in self.models:
            raise ValueError(f"Model {model_name} not found")

        # Preprocess data (simplified - would need full preprocessing pipeline)
        X = data.values
        if 'feature_scaler' in self.scalers:
            X = self.scalers['feature_scaler'].transform(X)

        predictions = self.models[model_name].predict(X)
        return predictions