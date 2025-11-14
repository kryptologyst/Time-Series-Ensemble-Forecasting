"""Base model class for time series forecasting."""

from abc import ABC, abstractmethod
from typing import Dict, Any, Optional, Tuple, List
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error

from ..utils.config import config
from ..utils.logging_config import get_logger

logger = get_logger(__name__)


class BaseTimeSeriesModel(ABC):
    """Abstract base class for time series forecasting models."""
    
    def __init__(self, model_name: str, config_dict: Optional[Dict[str, Any]] = None):
        """Initialize base model.
        
        Args:
            model_name: Name of the model
            config_dict: Model-specific configuration
        """
        self.model_name = model_name
        self.config = config_dict or {}
        self.is_fitted = False
        self.training_data = None
        self.feature_importance = None
        
        logger.info(f"Initialized {model_name} model")
    
    @abstractmethod
    def fit(self, data: pd.DataFrame) -> 'BaseTimeSeriesModel':
        """Fit the model to training data.
        
        Args:
            data: Training data with 'ds' and 'y' columns
            
        Returns:
            Self for method chaining
        """
        pass
    
    @abstractmethod
    def predict(self, horizon: int, confidence_intervals: bool = True) -> Dict[str, np.ndarray]:
        """Make predictions for future time steps.
        
        Args:
            horizon: Number of future time steps to predict
            confidence_intervals: Whether to compute confidence intervals
            
        Returns:
            Dictionary with 'forecast', 'lower_bound', 'upper_bound' keys
        """
        pass
    
    @abstractmethod
    def get_model_info(self) -> Dict[str, Any]:
        """Get model information and parameters.
        
        Returns:
            Dictionary with model information
        """
        pass
    
    def evaluate(
        self, 
        test_data: pd.DataFrame, 
        metrics: Optional[List[str]] = None
    ) -> Dict[str, float]:
        """Evaluate model performance on test data.
        
        Args:
            test_data: Test data with 'ds' and 'y' columns
            metrics: List of metrics to compute
            
        Returns:
            Dictionary with metric names and values
        """
        if not self.is_fitted:
            raise ValueError("Model must be fitted before evaluation")
        
        if metrics is None:
            metrics = config.get_evaluation_config().get('metrics', ['mae', 'mse', 'rmse'])
        
        # Make predictions
        horizon = len(test_data)
        predictions = self.predict(horizon, confidence_intervals=False)
        y_pred = predictions['forecast']
        y_true = test_data['y'].values
        
        # Compute metrics
        results = {}
        
        if 'mae' in metrics:
            results['mae'] = mean_absolute_error(y_true, y_pred)
        
        if 'mse' in metrics:
            results['mse'] = mean_squared_error(y_true, y_pred)
        
        if 'rmse' in metrics:
            results['rmse'] = np.sqrt(mean_squared_error(y_true, y_pred))
        
        if 'mape' in metrics:
            mape = np.mean(np.abs((y_true - y_pred) / y_true)) * 100
            results['mape'] = mape
        
        if 'smape' in metrics:
            smape = np.mean(2 * np.abs(y_true - y_pred) / (np.abs(y_true) + np.abs(y_pred))) * 100
            results['smape'] = smape
        
        if 'mase' in metrics:
            # Mean Absolute Scaled Error
            naive_forecast = np.roll(y_true, 1)
            naive_mae = mean_absolute_error(y_true[1:], naive_forecast[1:])
            mase = mean_absolute_error(y_true, y_pred) / naive_mae
            results['mase'] = mase
        
        logger.info(f"Model evaluation completed. Metrics: {results}")
        return results
    
    def cross_validate(
        self, 
        data: pd.DataFrame, 
        n_splits: int = 5,
        test_size: float = 0.2
    ) -> Dict[str, List[float]]:
        """Perform time series cross-validation.
        
        Args:
            data: Full dataset
            n_splits: Number of cross-validation splits
            test_size: Fraction of data to use for testing
            
        Returns:
            Dictionary with metric names and lists of values across folds
        """
        n_samples = len(data)
        test_samples = int(n_samples * test_size)
        
        cv_results = {
            'mae': [],
            'mse': [],
            'rmse': [],
            'mape': [],
            'smape': []
        }
        
        for i in range(n_splits):
            # Create train/test split
            split_point = n_samples - test_samples - (i * test_samples // n_splits)
            
            train_data = data.iloc[:split_point]
            test_data = data.iloc[split_point:split_point + test_samples]
            
            if len(test_data) == 0:
                continue
            
            # Fit model on training data
            self.fit(train_data)
            
            # Evaluate on test data
            fold_results = self.evaluate(test_data)
            
            # Store results
            for metric, value in fold_results.items():
                if metric in cv_results:
                    cv_results[metric].append(value)
        
        # Compute mean and std
        cv_summary = {}
        for metric, values in cv_results.items():
            if values:
                cv_summary[f'{metric}_mean'] = np.mean(values)
                cv_summary[f'{metric}_std'] = np.std(values)
        
        logger.info(f"Cross-validation completed. Summary: {cv_summary}")
        return cv_summary
    
    def save_model(self, filepath: str) -> None:
        """Save model to file.
        
        Args:
            filepath: Path to save the model
        """
        import joblib
        joblib.dump(self, filepath)
        logger.info(f"Model saved to {filepath}")
    
    @classmethod
    def load_model(cls, filepath: str) -> 'BaseTimeSeriesModel':
        """Load model from file.
        
        Args:
            filepath: Path to load the model from
            
        Returns:
            Loaded model instance
        """
        import joblib
        model = joblib.load(filepath)
        logger.info(f"Model loaded from {filepath}")
        return model
