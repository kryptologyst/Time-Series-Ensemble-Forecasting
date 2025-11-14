"""Enhanced Prophet model implementation."""

from typing import Dict, Any, Optional, List
import numpy as np
import pandas as pd
from prophet import Prophet
from prophet.plot import plot_plotly, plot_components_plotly
import plotly.graph_objects as go

from .base_model import BaseTimeSeriesModel
from ..utils.logging_config import get_logger

logger = get_logger(__name__)


class ProphetModel(BaseTimeSeriesModel):
    """Enhanced Prophet model with advanced configuration options."""
    
    def __init__(self, config_dict: Optional[Dict[str, Any]] = None):
        """Initialize Prophet model.
        
        Args:
            config_dict: Model configuration dictionary
        """
        super().__init__("Prophet", config_dict)
        
        # Default configuration
        self.yearly_seasonality = self.config.get('yearly_seasonality', True)
        self.weekly_seasonality = self.config.get('weekly_seasonality', True)
        self.daily_seasonality = self.config.get('daily_seasonality', False)
        self.seasonality_mode = self.config.get('seasonality_mode', 'additive')
        self.changepoint_prior_scale = self.config.get('changepoint_prior_scale', 0.05)
        self.seasonality_prior_scale = self.config.get('seasonality_prior_scale', 10.0)
        self.holidays_prior_scale = self.config.get('holidays_prior_scale', 10.0)
        self.mcmc_samples = self.config.get('mcmc_samples', 0)
        self.interval_width = self.config.get('interval_width', 0.8)
        self.uncertainty_samples = self.config.get('uncertainty_samples', 1000)
        
        self.model = None
        self.fitted_model = None
        self.forecast_df = None
        self.components = None
        
    def _setup_holidays(self, data: pd.DataFrame) -> Optional[pd.DataFrame]:
        """Setup holidays dataframe if needed.
        
        Args:
            data: Training data
            
        Returns:
            Holidays dataframe or None
        """
        # Simple holiday setup - can be extended
        holidays = pd.DataFrame({
            'holiday': ['new_year', 'christmas'],
            'ds': pd.to_datetime(['2020-01-01', '2020-12-25']),
            'lower_window': [-1, -1],
            'upper_window': [1, 1]
        })
        
        return holidays
    
    def _add_regressors(self, data: pd.DataFrame) -> List[str]:
        """Add additional regressors to the model.
        
        Args:
            data: Training data
            
        Returns:
            List of regressor column names
        """
        regressors = []
        
        # Add trend as regressor
        data['trend'] = np.arange(len(data))
        regressors.append('trend')
        
        # Add lagged values
        data['lag_1'] = data['y'].shift(1)
        data['lag_7'] = data['y'].shift(7)  # Weekly lag
        regressors.extend(['lag_1', 'lag_7'])
        
        # Add rolling statistics
        data['rolling_mean_7'] = data['y'].rolling(window=7).mean()
        data['rolling_std_7'] = data['y'].rolling(window=7).std()
        regressors.extend(['rolling_mean_7', 'rolling_std_7'])
        
        # Fill NaN values
        data[regressors] = data[regressors].fillna(method='bfill').fillna(method='ffill')
        
        logger.info(f"Added regressors: {regressors}")
        return regressors
    
    def fit(self, data: pd.DataFrame) -> 'ProphetModel':
        """Fit Prophet model to training data.
        
        Args:
            data: Training data with 'ds' and 'y' columns
            
        Returns:
            Self for method chaining
        """
        self.training_data = data.copy()
        
        # Prepare data
        prophet_data = data[['ds', 'y']].copy()
        
        # Add regressors
        regressors = self._add_regressors(prophet_data)
        
        # Initialize Prophet model
        self.model = Prophet(
            yearly_seasonality=self.yearly_seasonality,
            weekly_seasonality=self.weekly_seasonality,
            daily_seasonality=self.daily_seasonality,
            seasonality_mode=self.seasonality_mode,
            changepoint_prior_scale=self.changepoint_prior_scale,
            seasonality_prior_scale=self.seasonality_prior_scale,
            holidays_prior_scale=self.holidays_prior_scale,
            mcmc_samples=self.mcmc_samples,
            interval_width=self.interval_width,
            uncertainty_samples=self.uncertainty_samples
        )
        
        # Add holidays
        holidays = self._setup_holidays(data)
        if holidays is not None:
            self.model.add_country_holidays(country_name='US')
        
        # Add regressors
        for regressor in regressors:
            if regressor in prophet_data.columns:
                self.model.add_regressor(regressor)
        
        # Fit model
        try:
            self.fitted_model = self.model.fit(prophet_data)
            self.is_fitted = True
            
            logger.info("Prophet model fitted successfully")
            
        except Exception as e:
            logger.error(f"Failed to fit Prophet model: {e}")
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
            # Create future dataframe
            future = self.fitted_model.make_future_dataframe(periods=horizon)
            
            # Add regressors for future periods
            last_date = self.training_data['ds'].max()
            future_dates = future[future['ds'] > last_date]
            
            # Simple regressor forecasting (can be improved)
            for col in ['trend', 'lag_1', 'lag_7', 'rolling_mean_7', 'rolling_std_7']:
                if col in self.training_data.columns:
                    last_value = self.training_data[col].iloc[-1]
                    future[col] = last_value
            
            # Make prediction
            self.forecast_df = self.fitted_model.predict(future)
            
            # Extract forecast values
            forecast_values = self.forecast_df['yhat'].tail(horizon).values
            
            if confidence_intervals:
                lower_bound = self.forecast_df['yhat_lower'].tail(horizon).values
                upper_bound = self.forecast_df['yhat_upper'].tail(horizon).values
            else:
                lower_bound = None
                upper_bound = None
            
            result = {
                'forecast': forecast_values,
                'lower_bound': lower_bound,
                'upper_bound': upper_bound
            }
            
            logger.info(f"Prophet predictions generated for {horizon} steps")
            return result
            
        except Exception as e:
            logger.error(f"Failed to generate Prophet predictions: {e}")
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
            "yearly_seasonality": self.yearly_seasonality,
            "weekly_seasonality": self.weekly_seasonality,
            "daily_seasonality": self.daily_seasonality,
            "seasonality_mode": self.seasonality_mode,
            "changepoint_prior_scale": self.changepoint_prior_scale,
            "training_samples": len(self.training_data)
        }
        
        return info
    
    def plot_forecast(self, figsize: tuple = (12, 8)) -> None:
        """Plot Prophet forecast with components.
        
        Args:
            figsize: Figure size tuple
        """
        if not self.is_fitted or self.forecast_df is None:
            raise ValueError("Model must be fitted and forecast generated before plotting")
        
        import matplotlib.pyplot as plt
        
        fig, axes = plt.subplots(2, 1, figsize=figsize)
        
        # Main forecast plot
        axes[0].plot(self.training_data['ds'], self.training_data['y'], 'k.', label='Actual')
        axes[0].plot(self.forecast_df['ds'], self.forecast_df['yhat'], 'b-', label='Forecast')
        
        if 'yhat_lower' in self.forecast_df.columns:
            axes[0].fill_between(
                self.forecast_df['ds'], 
                self.forecast_df['yhat_lower'], 
                self.forecast_df['yhat_upper'],
                alpha=0.3, color='blue', label='Confidence Interval'
            )
        
        axes[0].set_title('Prophet Forecast')
        axes[0].set_xlabel('Date')
        axes[0].set_ylabel('Value')
        axes[0].legend()
        axes[0].grid(True)
        
        # Components plot
        if 'trend' in self.forecast_df.columns:
            axes[1].plot(self.forecast_df['ds'], self.forecast_df['trend'], 'g-', label='Trend')
        
        if 'yearly' in self.forecast_df.columns:
            axes[1].plot(self.forecast_df['ds'], self.forecast_df['yearly'], 'r-', label='Yearly')
        
        if 'weekly' in self.forecast_df.columns:
            axes[1].plot(self.forecast_df['ds'], self.forecast_df['weekly'], 'm-', label='Weekly')
        
        axes[1].set_title('Prophet Components')
        axes[1].set_xlabel('Date')
        axes[1].set_ylabel('Component Value')
        axes[1].legend()
        axes[1].grid(True)
        
        plt.tight_layout()
        plt.show()
    
    def plot_components_interactive(self) -> None:
        """Plot Prophet components using Plotly (interactive)."""
        if not self.is_fitted or self.forecast_df is None:
            raise ValueError("Model must be fitted and forecast generated before plotting")
        
        try:
            fig = plot_components_plotly(self.fitted_model, self.forecast_df)
            fig.show()
        except Exception as e:
            logger.warning(f"Could not create interactive plot: {e}")
    
    def get_feature_importance(self) -> Optional[Dict[str, float]]:
        """Get feature importance for Prophet model.
        
        Returns:
            Dictionary with component importance or None if not applicable
        """
        if not self.is_fitted or self.forecast_df is None:
            return None
        
        try:
            importance = {}
            
            # Calculate variance explained by each component
            total_variance = np.var(self.forecast_df['yhat'])
            
            if 'trend' in self.forecast_df.columns:
                trend_variance = np.var(self.forecast_df['trend'])
                importance['trend'] = trend_variance / total_variance
            
            if 'yearly' in self.forecast_df.columns:
                yearly_variance = np.var(self.forecast_df['yearly'])
                importance['yearly'] = yearly_variance / total_variance
            
            if 'weekly' in self.forecast_df.columns:
                weekly_variance = np.var(self.forecast_df['weekly'])
                importance['weekly'] = weekly_variance / total_variance
            
            if 'daily' in self.forecast_df.columns:
                daily_variance = np.var(self.forecast_df['daily'])
                importance['daily'] = daily_variance / total_variance
            
            return importance
            
        except Exception as e:
            logger.warning(f"Could not extract feature importance: {e}")
            return None
