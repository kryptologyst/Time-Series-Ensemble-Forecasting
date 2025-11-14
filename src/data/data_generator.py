"""Data generation utilities for synthetic time series."""

import numpy as np
import pandas as pd
from typing import Tuple, Dict, Any, Optional
from datetime import datetime, timedelta

from ..utils.config import config
from ..utils.logging_config import get_logger

logger = get_logger(__name__)


class SyntheticDataGenerator:
    """Generator for synthetic time series data with various patterns."""
    
    def __init__(self, config_dict: Optional[Dict[str, Any]] = None):
        """Initialize data generator.
        
        Args:
            config_dict: Configuration dictionary. If None, uses global config.
        """
        if config_dict is None:
            config_dict = config.get_data_config().get('synthetic', {})
        
        self.n_points = config_dict.get('n_points', 150)
        self.trend_coefficient = config_dict.get('trend_coefficient', 0.05)
        self.seasonal_amplitude = config_dict.get('seasonal_amplitude', 3.0)
        self.seasonal_period = config_dict.get('seasonal_period', 30)
        self.noise_std = config_dict.get('noise_std', 0.5)
        self.random_seed = config_dict.get('random_seed', 42)
        
        np.random.seed(self.random_seed)
        logger.info(f"Initialized SyntheticDataGenerator with {self.n_points} points")
    
    def generate_trend_seasonal_noise(
        self, 
        start_date: Optional[str] = None,
        freq: str = "D"
    ) -> pd.DataFrame:
        """Generate time series with trend, seasonality, and noise.
        
        Args:
            start_date: Start date in YYYY-MM-DD format. If None, uses 2020-01-01.
            freq: Frequency string (D for daily, H for hourly, etc.)
            
        Returns:
            DataFrame with 'ds' (datetime) and 'y' (values) columns
        """
        if start_date is None:
            start_date = "2020-01-01"
        
        # Generate time index
        t = pd.date_range(start=start_date, periods=self.n_points, freq=freq)
        
        # Generate components
        trend = self.trend_coefficient * np.arange(self.n_points)
        seasonal = self.seasonal_amplitude * np.sin(2 * np.pi * np.arange(self.n_points) / self.seasonal_period)
        noise = np.random.normal(0, self.noise_std, self.n_points)
        
        # Combine components
        y = trend + seasonal + noise
        
        df = pd.DataFrame({'ds': t, 'y': y})
        
        logger.info(f"Generated synthetic data: {len(df)} points from {t[0]} to {t[-1]}")
        return df
    
    def generate_multiple_patterns(
        self,
        patterns: Dict[str, Dict[str, Any]],
        start_date: Optional[str] = None,
        freq: str = "D"
    ) -> Dict[str, pd.DataFrame]:
        """Generate multiple time series with different patterns.
        
        Args:
            patterns: Dictionary of pattern configurations
            start_date: Start date for all series
            freq: Frequency string
            
        Returns:
            Dictionary mapping pattern names to DataFrames
        """
        datasets = {}
        
        for pattern_name, pattern_config in patterns.items():
            # Temporarily update configuration
            original_config = {
                'n_points': self.n_points,
                'trend_coefficient': self.trend_coefficient,
                'seasonal_amplitude': self.seasonal_amplitude,
                'seasonal_period': self.seasonal_period,
                'noise_std': self.noise_std,
                'random_seed': self.random_seed
            }
            
            # Update with pattern-specific config
            for key, value in pattern_config.items():
                if hasattr(self, key):
                    setattr(self, key, value)
            
            # Generate data
            datasets[pattern_name] = self.generate_trend_seasonal_noise(start_date, freq)
            
            # Restore original configuration
            for key, value in original_config.items():
                setattr(self, key, value)
        
        logger.info(f"Generated {len(datasets)} different time series patterns")
        return datasets
    
    def add_anomalies(
        self, 
        df: pd.DataFrame, 
        anomaly_rate: float = 0.05,
        anomaly_type: str = "spike"
    ) -> pd.DataFrame:
        """Add anomalies to time series data.
        
        Args:
            df: Input DataFrame with 'y' column
            anomaly_rate: Fraction of points to make anomalous
            anomaly_type: Type of anomaly ('spike', 'level_shift', 'trend_change')
            
        Returns:
            DataFrame with anomalies added
        """
        df_anomaly = df.copy()
        n_anomalies = int(len(df) * anomaly_rate)
        anomaly_indices = np.random.choice(len(df), n_anomalies, replace=False)
        
        for idx in anomaly_indices:
            if anomaly_type == "spike":
                # Add random spike
                spike_magnitude = np.random.normal(0, 3 * self.noise_std)
                df_anomaly.loc[idx, 'y'] += spike_magnitude
            elif anomaly_type == "level_shift":
                # Add level shift
                shift_magnitude = np.random.normal(0, 2 * self.noise_std)
                df_anomaly.loc[idx:, 'y'] += shift_magnitude
            elif anomaly_type == "trend_change":
                # Change trend for remaining points
                trend_change = np.random.normal(0, 0.01)
                remaining_points = len(df) - idx
                trend_adjustment = trend_change * np.arange(remaining_points)
                df_anomaly.loc[idx:, 'y'] += trend_adjustment
        
        logger.info(f"Added {n_anomalies} {anomaly_type} anomalies to time series")
        return df_anomaly
    
    def generate_realistic_energy_data(
        self,
        start_date: Optional[str] = None,
        freq: str = "H"
    ) -> pd.DataFrame:
        """Generate realistic energy consumption data.
        
        Args:
            start_date: Start date
            freq: Frequency (H for hourly)
            
        Returns:
            DataFrame with realistic energy consumption patterns
        """
        if start_date is None:
            start_date = "2020-01-01"
        
        # Generate hourly data for a year
        t = pd.date_range(start=start_date, periods=8760, freq=freq)
        
        # Base consumption
        base_consumption = 100
        
        # Daily pattern (higher during day, lower at night)
        daily_pattern = 20 * np.sin(2 * np.pi * np.arange(len(t)) / 24 - np.pi/2) + 20
        
        # Weekly pattern (lower on weekends)
        weekly_pattern = np.array([1.0 if (i % 7) < 5 else 0.7 for i in range(len(t))])
        
        # Seasonal pattern (higher in summer/winter for heating/cooling)
        seasonal_pattern = 30 * np.sin(2 * np.pi * np.arange(len(t)) / (24 * 365))
        
        # Random noise
        noise = np.random.normal(0, 5, len(t))
        
        # Combine patterns
        y = base_consumption + daily_pattern + weekly_pattern * seasonal_pattern + noise
        
        df = pd.DataFrame({'ds': t, 'y': y})
        logger.info(f"Generated realistic energy data: {len(df)} hourly points")
        return df


def load_real_data(data_name: str) -> pd.DataFrame:
    """Load real time series data from various sources.
    
    Args:
        data_name: Name of the dataset to load
        
    Returns:
        DataFrame with time series data
    """
    import requests
    from io import StringIO
    
    data_sources = config.get('data.real_data.sources', [])
    source_urls = {source['name']: source['url'] for source in data_sources}
    
    if data_name not in source_urls:
        raise ValueError(f"Data source '{data_name}' not found. Available: {list(source_urls.keys())}")
    
    try:
        response = requests.get(source_urls[data_name])
        response.raise_for_status()
        
        # Parse CSV data
        df = pd.read_csv(StringIO(response.text))
        
        # Standardize column names
        if 'Date' in df.columns:
            df['ds'] = pd.to_datetime(df['Date'])
        elif 'date' in df.columns:
            df['ds'] = pd.to_datetime(df['date'])
        
        if 'Temp' in df.columns:
            df['y'] = df['Temp']
        elif 'Births' in df.columns:
            df['y'] = df['Births']
        elif 'y' in df.columns:
            pass  # Already has 'y' column
        
        df = df[['ds', 'y']].dropna()
        
        logger.info(f"Loaded real data '{data_name}': {len(df)} points")
        return df
        
    except Exception as e:
        logger.error(f"Failed to load real data '{data_name}': {e}")
        raise
