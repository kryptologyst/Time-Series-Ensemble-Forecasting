"""Visualization utilities for time series analysis and forecasting."""

from typing import Dict, Any, Optional, List, Tuple
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
import warnings

from ..utils.config import config
from ..utils.logging_config import get_logger

logger = get_logger(__name__)

# Set style
plt.style.use('seaborn-v0_8')
warnings.filterwarnings('ignore')


class TimeSeriesPlotter:
    """Enhanced plotting utilities for time series analysis."""
    
    def __init__(self, config_dict: Optional[Dict[str, Any]] = None):
        """Initialize plotter with configuration.
        
        Args:
            config_dict: Visualization configuration dictionary
        """
        if config_dict is None:
            config_dict = config.get_visualization_config()
        
        self.figsize = tuple(config_dict.get('figure_size', [12, 8]))
        self.style = config_dict.get('style', 'seaborn-v0_8')
        self.color_palette = config_dict.get('color_palette', 'husl')
        self.save_plots = config_dict.get('save_plots', True)
        self.plot_format = config_dict.get('plot_format', 'png')
        self.dpi = config_dict.get('dpi', 300)
        
        # Set matplotlib style
        plt.style.use(self.style)
        sns.set_palette(self.color_palette)
    
    def plot_time_series(
        self, 
        data: pd.DataFrame,
        title: str = "Time Series Data",
        save_path: Optional[str] = None
    ) -> None:
        """Plot basic time series data.
        
        Args:
            data: DataFrame with 'ds' and 'y' columns
            title: Plot title
            save_path: Path to save the plot
        """
        plt.figure(figsize=self.figsize)
        plt.plot(data['ds'], data['y'], linewidth=2, label='Time Series')
        plt.title(title, fontsize=16, fontweight='bold')
        plt.xlabel('Date', fontsize=12)
        plt.ylabel('Value', fontsize=12)
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        
        if self.save_plots and save_path:
            plt.savefig(save_path, format=self.plot_format, dpi=self.dpi, bbox_inches='tight')
        
        plt.show()
    
    def plot_forecast_comparison(
        self,
        historical_data: pd.DataFrame,
        forecasts: Dict[str, Dict[str, np.ndarray]],
        forecast_dates: pd.DatetimeIndex,
        title: str = "Forecast Comparison",
        save_path: Optional[str] = None
    ) -> None:
        """Plot comparison of multiple forecasts.
        
        Args:
            historical_data: Historical data DataFrame
            forecasts: Dictionary mapping model names to forecast dictionaries
            forecast_dates: Dates for forecast period
            title: Plot title
            save_path: Path to save the plot
        """
        plt.figure(figsize=self.figsize)
        
        # Plot historical data
        plt.plot(historical_data['ds'], historical_data['y'], 
                'k-', linewidth=2, label='Historical Data', alpha=0.8)
        
        # Plot forecasts
        colors = plt.cm.Set1(np.linspace(0, 1, len(forecasts)))
        
        for i, (model_name, forecast) in enumerate(forecasts.items()):
            plt.plot(forecast_dates, forecast['forecast'], 
                    color=colors[i], linewidth=2, label=f'{model_name} Forecast')
            
            # Plot confidence intervals if available
            if forecast.get('lower_bound') is not None and forecast.get('upper_bound') is not None:
                plt.fill_between(forecast_dates, 
                               forecast['lower_bound'], 
                               forecast['upper_bound'],
                               color=colors[i], alpha=0.2)
        
        plt.title(title, fontsize=16, fontweight='bold')
        plt.xlabel('Date', fontsize=12)
        plt.ylabel('Value', fontsize=12)
        plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        
        if self.save_plots and save_path:
            plt.savefig(save_path, format=self.plot_format, dpi=self.dpi, bbox_inches='tight')
        
        plt.show()
    
    def plot_ensemble_forecast(
        self,
        historical_data: pd.DataFrame,
        individual_forecasts: Dict[str, Dict[str, np.ndarray]],
        ensemble_forecast: Dict[str, np.ndarray],
        forecast_dates: pd.DatetimeIndex,
        title: str = "Ensemble Forecast",
        save_path: Optional[str] = None
    ) -> None:
        """Plot ensemble forecast with individual model contributions.
        
        Args:
            historical_data: Historical data DataFrame
            individual_forecasts: Individual model forecasts
            ensemble_forecast: Ensemble forecast
            forecast_dates: Dates for forecast period
            title: Plot title
            save_path: Path to save the plot
        """
        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(self.figsize[0], self.figsize[1] * 1.5))
        
        # Top plot: All forecasts
        ax1.plot(historical_data['ds'], historical_data['y'], 
                'k-', linewidth=2, label='Historical Data', alpha=0.8)
        
        colors = plt.cm.Set1(np.linspace(0, 1, len(individual_forecasts)))
        
        for i, (model_name, forecast) in enumerate(individual_forecasts.items()):
            ax1.plot(forecast_dates, forecast['forecast'], 
                    color=colors[i], linewidth=1.5, alpha=0.7, label=f'{model_name}')
        
        # Highlight ensemble forecast
        ax1.plot(forecast_dates, ensemble_forecast['forecast'], 
                'r-', linewidth=3, label='Ensemble Forecast')
        
        if ensemble_forecast.get('lower_bound') is not None:
            ax1.fill_between(forecast_dates, 
                           ensemble_forecast['lower_bound'], 
                           ensemble_forecast['upper_bound'],
                           color='red', alpha=0.2)
        
        ax1.set_title(f'{title} - All Models', fontsize=14, fontweight='bold')
        ax1.set_xlabel('Date', fontsize=12)
        ax1.set_ylabel('Value', fontsize=12)
        ax1.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
        ax1.grid(True, alpha=0.3)
        
        # Bottom plot: Model contributions
        ax2.plot(historical_data['ds'], historical_data['y'], 
                'k-', linewidth=2, label='Historical Data', alpha=0.8)
        
        for i, (model_name, forecast) in enumerate(individual_forecasts.items()):
            ax2.plot(forecast_dates, forecast['forecast'], 
                    color=colors[i], linewidth=1.5, alpha=0.7, label=f'{model_name}')
        
        ax2.plot(forecast_dates, ensemble_forecast['forecast'], 
                'r-', linewidth=3, label='Ensemble')
        
        ax2.set_title('Model Contributions', fontsize=14, fontweight='bold')
        ax2.set_xlabel('Date', fontsize=12)
        ax2.set_ylabel('Value', fontsize=12)
        ax2.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
        ax2.grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        if self.save_plots and save_path:
            plt.savefig(save_path, format=self.plot_format, dpi=self.dpi, bbox_inches='tight')
        
        plt.show()
    
    def plot_model_evaluation(
        self,
        evaluation_results: Dict[str, Dict[str, float]],
        title: str = "Model Evaluation Metrics",
        save_path: Optional[str] = None
    ) -> None:
        """Plot model evaluation metrics comparison.
        
        Args:
            evaluation_results: Dictionary mapping model names to metrics
            title: Plot title
            save_path: Path to save the plot
        """
        # Prepare data for plotting
        metrics_data = []
        for model_name, metrics in evaluation_results.items():
            for metric_name, value in metrics.items():
                metrics_data.append({
                    'Model': model_name,
                    'Metric': metric_name.upper(),
                    'Value': value
                })
        
        df_metrics = pd.DataFrame(metrics_data)
        
        # Create subplots for different metrics
        metrics = df_metrics['Metric'].unique()
        n_metrics = len(metrics)
        
        fig, axes = plt.subplots(1, n_metrics, figsize=(5 * n_metrics, 6))
        if n_metrics == 1:
            axes = [axes]
        
        for i, metric in enumerate(metrics):
            metric_data = df_metrics[df_metrics['Metric'] == metric]
            
            bars = axes[i].bar(metric_data['Model'], metric_data['Value'])
            axes[i].set_title(f'{metric}', fontweight='bold')
            axes[i].set_ylabel('Value')
            axes[i].tick_params(axis='x', rotation=45)
            
            # Add value labels on bars
            for bar, value in zip(bars, metric_data['Value']):
                axes[i].text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
                           f'{value:.3f}', ha='center', va='bottom')
        
        plt.suptitle(title, fontsize=16, fontweight='bold')
        plt.tight_layout()
        
        if self.save_plots and save_path:
            plt.savefig(save_path, format=self.plot_format, dpi=self.dpi, bbox_inches='tight')
        
        plt.show()
    
    def plot_residuals_analysis(
        self,
        actual: np.ndarray,
        predicted: np.ndarray,
        model_name: str = "Model",
        save_path: Optional[str] = None
    ) -> None:
        """Plot residuals analysis for model evaluation.
        
        Args:
            actual: Actual values
            predicted: Predicted values
            model_name: Name of the model
            save_path: Path to save the plot
        """
        residuals = actual - predicted
        
        fig, axes = plt.subplots(2, 2, figsize=(12, 10))
        
        # Residuals vs Predicted
        axes[0, 0].scatter(predicted, residuals, alpha=0.6)
        axes[0, 0].axhline(y=0, color='r', linestyle='--')
        axes[0, 0].set_xlabel('Predicted Values')
        axes[0, 0].set_ylabel('Residuals')
        axes[0, 0].set_title('Residuals vs Predicted')
        axes[0, 0].grid(True, alpha=0.3)
        
        # Residuals histogram
        axes[0, 1].hist(residuals, bins=30, alpha=0.7, edgecolor='black')
        axes[0, 1].set_xlabel('Residuals')
        axes[0, 1].set_ylabel('Frequency')
        axes[0, 1].set_title('Residuals Distribution')
        axes[0, 1].grid(True, alpha=0.3)
        
        # Q-Q plot
        from scipy import stats
        stats.probplot(residuals, dist="norm", plot=axes[1, 0])
        axes[1, 0].set_title('Q-Q Plot')
        axes[1, 0].grid(True, alpha=0.3)
        
        # Residuals over time
        axes[1, 1].plot(residuals, alpha=0.7)
        axes[1, 1].axhline(y=0, color='r', linestyle='--')
        axes[1, 1].set_xlabel('Time Index')
        axes[1, 1].set_ylabel('Residuals')
        axes[1, 1].set_title('Residuals Over Time')
        axes[1, 1].grid(True, alpha=0.3)
        
        plt.suptitle(f'{model_name} - Residuals Analysis', fontsize=16, fontweight='bold')
        plt.tight_layout()
        
        if self.save_plots and save_path:
            plt.savefig(save_path, format=self.plot_format, dpi=self.dpi, bbox_inches='tight')
        
        plt.show()
    
    def plot_interactive_forecast(
        self,
        historical_data: pd.DataFrame,
        forecasts: Dict[str, Dict[str, np.ndarray]],
        forecast_dates: pd.DatetimeIndex,
        title: str = "Interactive Forecast"
    ) -> None:
        """Create interactive forecast plot using Plotly.
        
        Args:
            historical_data: Historical data DataFrame
            forecasts: Dictionary mapping model names to forecast dictionaries
            forecast_dates: Dates for forecast period
            title: Plot title
        """
        fig = go.Figure()
        
        # Add historical data
        fig.add_trace(go.Scatter(
            x=historical_data['ds'],
            y=historical_data['y'],
            mode='lines',
            name='Historical Data',
            line=dict(color='black', width=2)
        ))
        
        # Add forecasts
        colors = px.colors.qualitative.Set1
        
        for i, (model_name, forecast) in enumerate(forecasts.items()):
            fig.add_trace(go.Scatter(
                x=forecast_dates,
                y=forecast['forecast'],
                mode='lines',
                name=f'{model_name} Forecast',
                line=dict(color=colors[i % len(colors)], width=2)
            ))
            
            # Add confidence intervals if available
            if forecast.get('lower_bound') is not None and forecast.get('upper_bound') is not None:
                fig.add_trace(go.Scatter(
                    x=forecast_dates,
                    y=forecast['upper_bound'],
                    mode='lines',
                    line=dict(width=0),
                    showlegend=False,
                    hoverinfo='skip'
                ))
                
                fig.add_trace(go.Scatter(
                    x=forecast_dates,
                    y=forecast['lower_bound'],
                    mode='lines',
                    fill='tonexty',
                    fillcolor=f'rgba({colors[i % len(colors)].replace("#", "")}, 0.2)',
                    line=dict(width=0),
                    name=f'{model_name} Confidence',
                    showlegend=False
                ))
        
        fig.update_layout(
            title=title,
            xaxis_title='Date',
            yaxis_title='Value',
            hovermode='x unified',
            template='plotly_white'
        )
        
        fig.show()
    
    def plot_decomposition(
        self,
        data: pd.DataFrame,
        period: int = 30,
        title: str = "Time Series Decomposition",
        save_path: Optional[str] = None
    ) -> None:
        """Plot time series decomposition.
        
        Args:
            data: DataFrame with 'ds' and 'y' columns
            period: Seasonal period
            title: Plot title
            save_path: Path to save the plot
        """
        from statsmodels.tsa.seasonal import seasonal_decompose
        
        # Perform decomposition
        decomposition = seasonal_decompose(data['y'], model='additive', period=period)
        
        fig, axes = plt.subplots(4, 1, figsize=(self.figsize[0], self.figsize[1] * 1.5))
        
        # Original data
        axes[0].plot(data['ds'], data['y'], linewidth=2)
        axes[0].set_title('Original')
        axes[0].grid(True, alpha=0.3)
        
        # Trend
        axes[1].plot(data['ds'], decomposition.trend, linewidth=2, color='green')
        axes[1].set_title('Trend')
        axes[1].grid(True, alpha=0.3)
        
        # Seasonal
        axes[2].plot(data['ds'], decomposition.seasonal, linewidth=2, color='red')
        axes[2].set_title('Seasonal')
        axes[2].grid(True, alpha=0.3)
        
        # Residual
        axes[3].plot(data['ds'], decomposition.resid, linewidth=2, color='purple')
        axes[3].set_title('Residual')
        axes[3].grid(True, alpha=0.3)
        
        plt.suptitle(title, fontsize=16, fontweight='bold')
        plt.tight_layout()
        
        if self.save_plots and save_path:
            plt.savefig(save_path, format=self.plot_format, dpi=self.dpi, bbox_inches='tight')
        
        plt.show()
