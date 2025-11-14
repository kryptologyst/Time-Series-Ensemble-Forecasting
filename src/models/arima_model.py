"""Enhanced ARIMA model implementation."""

from typing import Dict, Any, Optional, Tuple
import numpy as np
import pandas as pd
from statsmodels.tsa.arima.model import ARIMA
from statsmodels.tsa.stattools import adfuller
from statsmodels.graphics.tsaplots import plot_acf, plot_pacf
import pmdarima as pm
from pmdarima import auto_arima

from .base_model import BaseTimeSeriesModel
from ..utils.logging_config import get_logger

logger = get_logger(__name__)


class ARIMAModel(BaseTimeSeriesModel):
    """Enhanced ARIMA model with automatic parameter selection."""
    
    def __init__(self, config_dict: Optional[Dict[str, Any]] = None):
        """Initialize ARIMA model.
        
        Args:
            config_dict: Model configuration dictionary
        """
        super().__init__("ARIMA", config_dict)
        
        # Default configuration
        self.order = self.config.get('order', (5, 1, 0))
        self.auto_arima = self.config.get('auto_arima', True)
        self.max_p = self.config.get('max_p', 5)
        self.max_d = self.config.get('max_d', 2)
        self.max_q = self.config.get('max_q', 5)
        self.seasonal = self.config.get('seasonal', False)
        self.m = self.config.get('m', 12)  # Seasonal period
        
        self.model = None
        self.fitted_model = None
        self.residuals = None
        self.aic = None
        self.bic = None
        
    def _check_stationarity(self, data: pd.Series) -> Tuple[bool, float]:
        """Check if time series is stationary using Augmented Dickey-Fuller test.
        
        Args:
            data: Time series data
            
        Returns:
            Tuple of (is_stationary, p_value)
        """
        result = adfuller(data.dropna())
        p_value = result[1]
        is_stationary = p_value < 0.05
        
        logger.info(f"Stationarity test: p-value={p_value:.4f}, stationary={is_stationary}")
        return is_stationary, p_value
    
    def _find_optimal_order(self, data: pd.Series) -> Tuple[int, int, int]:
        """Find optimal ARIMA order using auto_arima.
        
        Args:
            data: Time series data
            
        Returns:
            Optimal (p, d, q) order
        """
        try:
            auto_model = auto_arima(
                data,
                max_p=self.max_p,
                max_d=self.max_d,
                max_q=self.max_q,
                seasonal=self.seasonal,
                m=self.m,
                suppress_warnings=True,
                error_action='ignore',
                stepwise=True
            )
            
            order = auto_model.order
            seasonal_order = auto_model.seasonal_order if self.seasonal else None
            
            logger.info(f"Auto ARIMA found optimal order: {order}")
            if seasonal_order:
                logger.info(f"Seasonal order: {seasonal_order}")
            
            return order
            
        except Exception as e:
            logger.warning(f"Auto ARIMA failed: {e}. Using default order {self.order}")
            return self.order
    
    def fit(self, data: pd.DataFrame) -> 'ARIMAModel':
        """Fit ARIMA model to training data.
        
        Args:
            data: Training data with 'ds' and 'y' columns
            
        Returns:
            Self for method chaining
        """
        self.training_data = data.copy()
        y = data['y']
        
        # Check stationarity
        is_stationary, p_value = self._check_stationarity(y)
        
        # Find optimal order if auto_arima is enabled
        if self.auto_arima:
            order = self._find_optimal_order(y)
        else:
            order = self.order
        
        # Fit ARIMA model
        try:
            if self.seasonal:
                # Seasonal ARIMA
                seasonal_order = (1, 1, 1, self.m)
                self.model = ARIMA(y, order=order, seasonal_order=seasonal_order)
            else:
                # Regular ARIMA
                self.model = ARIMA(y, order=order)
            
            self.fitted_model = self.model.fit()
            self.residuals = self.fitted_model.resid
            self.aic = self.fitted_model.aic
            self.bic = self.fitted_model.bic
            
            self.is_fitted = True
            
            logger.info(f"ARIMA model fitted successfully. Order: {order}, AIC: {self.aic:.2f}")
            
        except Exception as e:
            logger.error(f"Failed to fit ARIMA model: {e}")
            raise
        
        return self
    
    def predict(
        self, 
        horizon: int, 
        confidence_intervals: bool = True
    ) -> Dict[str, np.ndarray]:
        """Make predictions for future time steps.
        
        Args:
            horizon: Number of future time steps to predict
            confidence_intervals: Whether to compute confidence intervals
            
        Returns:
            Dictionary with 'forecast', 'lower_bound', 'upper_bound' keys
        """
        if not self.is_fitted:
            raise ValueError("Model must be fitted before making predictions")
        
        try:
            # Get forecast
            forecast_result = self.fitted_model.forecast(steps=horizon)
            
            if confidence_intervals:
                # Get confidence intervals
                conf_int = self.fitted_model.get_forecast(steps=horizon).conf_int()
                lower_bound = conf_int.iloc[:, 0].values
                upper_bound = conf_int.iloc[:, 1].values
            else:
                lower_bound = None
                upper_bound = None
            
            result = {
                'forecast': forecast_result.values,
                'lower_bound': lower_bound,
                'upper_bound': upper_bound
            }
            
            logger.info(f"ARIMA predictions generated for {horizon} steps")
            return result
            
        except Exception as e:
            logger.error(f"Failed to generate ARIMA predictions: {e}")
            raise
    
    def get_model_info(self) -> Dict[str, Any]:
        """Get model information and parameters.
        
        Returns:
            Dictionary with model information
        """
        if not self.is_fitted:
            return {"status": "not_fitted"}
        
        info = {
            "model_name": self.model_name,
            "order": self.fitted_model.model.order,
            "aic": self.aic,
            "bic": self.bic,
            "is_stationary": self._check_stationarity(self.training_data['y'])[0],
            "residuals_mean": float(self.residuals.mean()),
            "residuals_std": float(self.residuals.std()),
            "training_samples": len(self.training_data)
        }
        
        if self.seasonal:
            info["seasonal_order"] = self.fitted_model.model.seasonal_order
        
        return info
    
    def plot_diagnostics(self) -> None:
        """Plot model diagnostics including residuals, ACF, and PACF."""
        if not self.is_fitted:
            raise ValueError("Model must be fitted before plotting diagnostics")
        
        import matplotlib.pyplot as plt
        
        fig, axes = plt.subplots(2, 2, figsize=(12, 8))
        
        # Residuals
        axes[0, 0].plot(self.residuals)
        axes[0, 0].set_title('Residuals')
        axes[0, 0].set_xlabel('Time')
        axes[0, 0].set_ylabel('Residuals')
        
        # Residuals histogram
        axes[0, 1].hist(self.residuals, bins=30, alpha=0.7)
        axes[0, 1].set_title('Residuals Distribution')
        axes[0, 1].set_xlabel('Residuals')
        axes[0, 1].set_ylabel('Frequency')
        
        # ACF of residuals
        plot_acf(self.residuals, ax=axes[1, 0], lags=20)
        axes[1, 0].set_title('ACF of Residuals')
        
        # PACF of residuals
        plot_pacf(self.residuals, ax=axes[1, 1], lags=20)
        axes[1, 1].set_title('PACF of Residuals')
        
        plt.tight_layout()
        plt.show()
    
    def get_feature_importance(self) -> Optional[Dict[str, float]]:
        """Get feature importance for ARIMA model.
        
        Returns:
            Dictionary with parameter importance or None if not applicable
        """
        if not self.is_fitted:
            return None
        
        # For ARIMA, we can return the coefficients
        try:
            params = self.fitted_model.params
            importance = {}
            
            for param_name, param_value in params.items():
                importance[param_name] = float(abs(param_value))
            
            return importance
            
        except Exception as e:
            logger.warning(f"Could not extract feature importance: {e}")
            return None
