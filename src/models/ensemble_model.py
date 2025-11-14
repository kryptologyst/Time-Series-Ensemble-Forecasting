"""Ensemble model that combines multiple forecasting models."""

from typing import Dict, Any, Optional, List, Union
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import cross_val_score
import joblib

from .base_model import BaseTimeSeriesModel
from .arima_model import ARIMAModel
from .prophet_model import ProphetModel
from .lstm_model import LSTMModel
from .transformer_model import TransformerModel
from ..utils.config import config
from ..utils.logging_config import get_logger

logger = get_logger(__name__)


class EnsembleModel(BaseTimeSeriesModel):
    """Ensemble model that combines multiple forecasting models."""
    
    def __init__(self, config_dict: Optional[Dict[str, Any]] = None):
        """Initialize Ensemble model.
        
        Args:
            config_dict: Model configuration dictionary
        """
        super().__init__("Ensemble", config_dict)
        
        # Get ensemble configuration
        ensemble_config = config.get_ensemble_config()
        self.method = ensemble_config.get('method', 'weighted_average')
        self.weights = ensemble_config.get('weights', {})
        self.validation_split = ensemble_config.get('validation_split', 0.2)
        self.cv_folds = ensemble_config.get('cross_validation_folds', 5)
        
        # Initialize individual models
        self.models = {}
        self.model_predictions = {}
        self.meta_model = None
        self.is_meta_fitted = False
        
        self._initialize_models()
    
    def _initialize_models(self) -> None:
        """Initialize individual models based on configuration."""
        models_config = config.get('models', {})
        
        if models_config.get('arima', {}).get('enabled', True):
            self.models['arima'] = ARIMAModel(models_config.get('arima', {}))
        
        if models_config.get('prophet', {}).get('enabled', True):
            self.models['prophet'] = ProphetModel(models_config.get('prophet', {}))
        
        if models_config.get('lstm', {}).get('enabled', True):
            self.models['lstm'] = LSTMModel(models_config.get('lstm', {}))
        
        if models_config.get('transformer', {}).get('enabled', True):
            self.models['transformer'] = TransformerModel(models_config.get('transformer', {}))
        
        logger.info(f"Initialized ensemble with models: {list(self.models.keys())}")
    
    def fit(self, data: pd.DataFrame) -> 'EnsembleModel':
        """Fit all individual models and optionally the meta-model.
        
        Args:
            data: Training data with 'ds' and 'y' columns
            
        Returns:
            Self for method chaining
        """
        self.training_data = data.copy()
        
        # Split data for validation if needed
        if self.method in ['stacking', 'blending']:
            split_idx = int(len(data) * (1 - self.validation_split))
            train_data = data.iloc[:split_idx]
            val_data = data.iloc[split_idx:]
        else:
            train_data = data
            val_data = None
        
        # Fit individual models
        logger.info("Fitting individual models...")
        for name, model in self.models.items():
            try:
                logger.info(f"Fitting {name} model...")
                model.fit(train_data)
                logger.info(f"{name} model fitted successfully")
            except Exception as e:
                logger.error(f"Failed to fit {name} model: {e}")
                # Remove failed model
                del self.models[name]
        
        # Fit meta-model if using stacking or blending
        if self.method in ['stacking', 'blending'] and val_data is not None:
            self._fit_meta_model(val_data)
        
        # Optimize weights if using weighted_average
        elif self.method == 'weighted_average':
            self._optimize_weights(train_data)
        
        self.is_fitted = True
        logger.info("Ensemble model fitted successfully")
        
        return self
    
    def _fit_meta_model(self, val_data: pd.DataFrame) -> None:
        """Fit meta-model for stacking/blending.
        
        Args:
            val_data: Validation data for meta-model training
        """
        logger.info("Fitting meta-model...")
        
        # Get predictions from individual models on validation data
        meta_features = []
        val_horizon = len(val_data)
        
        for name, model in self.models.items():
            try:
                predictions = model.predict(val_horizon, confidence_intervals=False)
                meta_features.append(predictions['forecast'])
            except Exception as e:
                logger.error(f"Failed to get predictions from {name} for meta-model: {e}")
                continue
        
        if not meta_features:
            logger.error("No valid predictions for meta-model training")
            return
        
        # Create meta-features matrix
        meta_X = np.column_stack(meta_features)
        meta_y = val_data['y'].values
        
        # Fit meta-model
        if self.method == 'stacking':
            # Use Random Forest for stacking
            self.meta_model = RandomForestRegressor(
                n_estimators=100,
                max_depth=10,
                random_state=42
            )
        else:  # blending
            # Use Linear Regression for blending
            self.meta_model = LinearRegression()
        
        self.meta_model.fit(meta_X, meta_y)
        self.is_meta_fitted = True
        
        logger.info(f"Meta-model fitted successfully using {self.method}")
    
    def _optimize_weights(self, data: pd.DataFrame) -> None:
        """Optimize weights for weighted average ensemble.
        
        Args:
            data: Training data
        """
        logger.info("Optimizing ensemble weights...")
        
        # Use cross-validation to find optimal weights
        best_score = float('inf')
        best_weights = None
        
        # Generate weight combinations
        weight_combinations = self._generate_weight_combinations()
        
        for weights in weight_combinations:
            try:
                # Cross-validate with these weights
                score = self._cross_validate_weights(data, weights)
                
                if score < best_score:
                    best_score = score
                    best_weights = weights
                    
            except Exception as e:
                logger.warning(f"Failed to evaluate weights {weights}: {e}")
                continue
        
        if best_weights is not None:
            self.weights = best_weights
            logger.info(f"Optimized weights: {self.weights}")
        else:
            logger.warning("Could not optimize weights, using default")
    
    def _generate_weight_combinations(self) -> List[Dict[str, float]]:
        """Generate weight combinations for optimization.
        
        Returns:
            List of weight dictionaries
        """
        model_names = list(self.models.keys())
        n_models = len(model_names)
        
        if n_models == 0:
            return []
        
        # Generate combinations (simplified grid search)
        combinations = []
        
        if n_models == 2:
            for w1 in [0.1, 0.3, 0.5, 0.7, 0.9]:
                w2 = 1.0 - w1
                combinations.append({model_names[0]: w1, model_names[1]: w2})
        elif n_models == 3:
            for w1 in [0.2, 0.3, 0.4]:
                for w2 in [0.2, 0.3, 0.4]:
                    w3 = 1.0 - w1 - w2
                    if w3 > 0:
                        combinations.append({
                            model_names[0]: w1,
                            model_names[1]: w2,
                            model_names[2]: w3
                        })
        else:
            # Equal weights for more than 3 models
            equal_weight = 1.0 / n_models
            combinations.append({name: equal_weight for name in model_names})
        
        return combinations
    
    def _cross_validate_weights(self, data: pd.DataFrame, weights: Dict[str, float]) -> float:
        """Cross-validate ensemble with given weights.
        
        Args:
            data: Training data
            weights: Model weights
            
        Returns:
            Average validation score
        """
        n_samples = len(data)
        fold_size = n_samples // self.cv_folds
        scores = []
        
        for i in range(self.cv_folds):
            # Create train/test split
            start_idx = i * fold_size
            end_idx = start_idx + fold_size if i < self.cv_folds - 1 else n_samples
            
            train_data = data.iloc[:start_idx].append(data.iloc[end_idx:])
            test_data = data.iloc[start_idx:end_idx]
            
            if len(test_data) == 0:
                continue
            
            # Fit models on training data
            model_predictions = {}
            for name, model in self.models.items():
                try:
                    model_copy = type(model)(model.config)
                    model_copy.fit(train_data)
                    pred = model_copy.predict(len(test_data), confidence_intervals=False)
                    model_predictions[name] = pred['forecast']
                except Exception:
                    continue
            
            # Compute weighted ensemble prediction
            if model_predictions:
                ensemble_pred = np.zeros(len(test_data))
                total_weight = 0
                
                for name, pred in model_predictions.items():
                    if name in weights:
                        ensemble_pred += weights[name] * pred
                        total_weight += weights[name]
                
                if total_weight > 0:
                    ensemble_pred /= total_weight
                    
                    # Compute score
                    score = np.mean((test_data['y'].values - ensemble_pred) ** 2)
                    scores.append(score)
        
        return np.mean(scores) if scores else float('inf')
    
    def predict(
        self, 
        horizon: int, 
        confidence_intervals: bool = True
    ) -> Dict[str, np.ndarray]:
        """Make ensemble predictions.
        
        Args:
            horizon: Number of future time steps to predict
            confidence_intervals: Whether to compute confidence intervals
            
        Returns:
            Dictionary with 'forecast', 'lower_bound', 'upper_bound' keys
        """
        if not self.is_fitted:
            raise ValueError("Ensemble model must be fitted before making predictions")
        
        # Get predictions from individual models
        individual_predictions = {}
        confidence_bounds = {}
        
        for name, model in self.models.items():
            try:
                pred = model.predict(horizon, confidence_intervals=confidence_intervals)
                individual_predictions[name] = pred['forecast']
                
                if confidence_intervals and pred['lower_bound'] is not None:
                    confidence_bounds[name] = {
                        'lower': pred['lower_bound'],
                        'upper': pred['upper_bound']
                    }
                    
            except Exception as e:
                logger.error(f"Failed to get predictions from {name}: {e}")
                continue
        
        if not individual_predictions:
            raise ValueError("No valid predictions from individual models")
        
        # Combine predictions based on method
        if self.method == 'simple_average':
            ensemble_forecast = np.mean(list(individual_predictions.values()), axis=0)
            
        elif self.method == 'weighted_average':
            ensemble_forecast = np.zeros(horizon)
            total_weight = 0
            
            for name, pred in individual_predictions.items():
                weight = self.weights.get(name, 1.0 / len(individual_predictions))
                ensemble_forecast += weight * pred
                total_weight += weight
            
            if total_weight > 0:
                ensemble_forecast /= total_weight
                
        elif self.method in ['stacking', 'blending'] and self.is_meta_fitted:
            # Use meta-model
            meta_features = np.column_stack(list(individual_predictions.values()))
            ensemble_forecast = self.meta_model.predict(meta_features)
            
        else:
            # Fallback to simple average
            ensemble_forecast = np.mean(list(individual_predictions.values()), axis=0)
        
        # Compute confidence intervals
        if confidence_intervals and confidence_bounds:
            # Combine confidence intervals
            lower_bounds = np.array([bounds['lower'] for bounds in confidence_bounds.values()])
            upper_bounds = np.array([bounds['upper'] for bounds in confidence_bounds.values()])
            
            ensemble_lower = np.mean(lower_bounds, axis=0)
            ensemble_upper = np.mean(upper_bounds, axis=0)
        else:
            ensemble_lower = None
            ensemble_upper = None
        
        result = {
            'forecast': ensemble_forecast,
            'lower_bound': ensemble_lower,
            'upper_bound': ensemble_upper
        }
        
        logger.info(f"Ensemble predictions generated for {horizon} steps using {self.method}")
        return result
    
    def get_model_info(self) -> Dict[str, Any]:
        """Get ensemble model information.
        
        Returns:
            Dictionary with model information
        """
        if not self.is_fitted:
            return {"status": "not_fitted"}
        
        info = {
            "model_name": self.model_name,
            "method": self.method,
            "weights": self.weights,
            "individual_models": list(self.models.keys()),
            "meta_model_fitted": self.is_meta_fitted,
            "training_samples": len(self.training_data)
        }
        
        # Add individual model info
        for name, model in self.models.items():
            info[f"{name}_info"] = model.get_model_info()
        
        return info
    
    def get_individual_predictions(self, horizon: int) -> Dict[str, Dict[str, np.ndarray]]:
        """Get predictions from individual models.
        
        Args:
            horizon: Number of future time steps to predict
            
        Returns:
            Dictionary mapping model names to their predictions
        """
        predictions = {}
        
        for name, model in self.models.items():
            try:
                pred = model.predict(horizon, confidence_intervals=True)
                predictions[name] = pred
            except Exception as e:
                logger.error(f"Failed to get predictions from {name}: {e}")
                continue
        
        return predictions
    
    def get_feature_importance(self) -> Optional[Dict[str, float]]:
        """Get feature importance for ensemble model.
        
        Returns:
            Dictionary with model importance weights
        """
        if not self.is_fitted:
            return None
        
        # Return the ensemble weights as feature importance
        return self.weights.copy()
