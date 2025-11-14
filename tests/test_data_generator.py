"""Tests for data generation utilities."""

import pytest
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import sys
from pathlib import Path

# Add src to path
sys.path.append(str(Path(__file__).parent.parent / "src"))

from src.data.data_generator import SyntheticDataGenerator


class TestSyntheticDataGenerator:
    """Test cases for SyntheticDataGenerator."""
    
    def test_initialization(self):
        """Test generator initialization."""
        generator = SyntheticDataGenerator()
        
        assert generator.n_points == 150
        assert generator.trend_coefficient == 0.05
        assert generator.seasonal_amplitude == 3.0
        assert generator.seasonal_period == 30
        assert generator.noise_std == 0.5
        assert generator.random_seed == 42
    
    def test_custom_config(self):
        """Test generator with custom configuration."""
        config = {
            'n_points': 100,
            'trend_coefficient': 0.1,
            'seasonal_amplitude': 5.0,
            'seasonal_period': 7,
            'noise_std': 1.0,
            'random_seed': 123
        }
        
        generator = SyntheticDataGenerator(config)
        
        assert generator.n_points == 100
        assert generator.trend_coefficient == 0.1
        assert generator.seasonal_amplitude == 5.0
        assert generator.seasonal_period == 7
        assert generator.noise_std == 1.0
        assert generator.random_seed == 123
    
    def test_generate_trend_seasonal_noise(self):
        """Test basic time series generation."""
        generator = SyntheticDataGenerator({'n_points': 50, 'random_seed': 42})
        
        df = generator.generate_trend_seasonal_noise()
        
        # Check DataFrame structure
        assert isinstance(df, pd.DataFrame)
        assert 'ds' in df.columns
        assert 'y' in df.columns
        assert len(df) == 50
        
        # Check data types
        assert pd.api.types.is_datetime64_any_dtype(df['ds'])
        assert pd.api.types.is_numeric_dtype(df['y'])
        
        # Check date range
        assert df['ds'].min() == pd.Timestamp('2020-01-01')
        assert df['ds'].max() == pd.Timestamp('2020-01-01') + timedelta(days=49)
        
        # Check values are not all NaN
        assert not df['y'].isna().all()
        assert not df['ds'].isna().all()
    
    def test_generate_with_custom_start_date(self):
        """Test generation with custom start date."""
        generator = SyntheticDataGenerator({'n_points': 10})
        
        df = generator.generate_trend_seasonal_noise(start_date="2023-01-01")
        
        assert df['ds'].min() == pd.Timestamp('2023-01-01')
        assert df['ds'].max() == pd.Timestamp('2023-01-01') + timedelta(days=9)
    
    def test_generate_with_custom_frequency(self):
        """Test generation with custom frequency."""
        generator = SyntheticDataGenerator({'n_points': 24})
        
        df = generator.generate_trend_seasonal_noise(freq="H")
        
        assert df['ds'].min() == pd.Timestamp('2020-01-01')
        assert df['ds'].max() == pd.Timestamp('2020-01-01') + timedelta(hours=23)
    
    def test_generate_multiple_patterns(self):
        """Test generation of multiple patterns."""
        generator = SyntheticDataGenerator({'n_points': 20})
        
        patterns = {
            'high_trend': {'trend_coefficient': 0.1},
            'high_seasonal': {'seasonal_amplitude': 10.0},
            'high_noise': {'noise_std': 2.0}
        }
        
        datasets = generator.generate_multiple_patterns(patterns)
        
        assert len(datasets) == 3
        assert 'high_trend' in datasets
        assert 'high_seasonal' in datasets
        assert 'high_noise' in datasets
        
        for name, df in datasets.items():
            assert isinstance(df, pd.DataFrame)
            assert len(df) == 20
            assert 'ds' in df.columns
            assert 'y' in df.columns
    
    def test_add_anomalies(self):
        """Test adding anomalies to time series."""
        generator = SyntheticDataGenerator({'n_points': 100})
        df = generator.generate_trend_seasonal_noise()
        
        # Test spike anomalies
        df_spike = generator.add_anomalies(df, anomaly_rate=0.1, anomaly_type="spike")
        assert len(df_spike) == len(df)
        
        # Check that some values changed
        assert not np.array_equal(df['y'].values, df_spike['y'].values)
        
        # Test level shift anomalies
        df_shift = generator.add_anomalies(df, anomaly_rate=0.05, anomaly_type="level_shift")
        assert len(df_shift) == len(df)
        
        # Test trend change anomalies
        df_trend = generator.add_anomalies(df, anomaly_rate=0.05, anomaly_type="trend_change")
        assert len(df_trend) == len(df)
    
    def test_generate_realistic_energy_data(self):
        """Test realistic energy data generation."""
        generator = SyntheticDataGenerator()
        
        df = generator.generate_realistic_energy_data()
        
        assert isinstance(df, pd.DataFrame)
        assert 'ds' in df.columns
        assert 'y' in df.columns
        assert len(df) == 8760  # Hours in a year
        
        # Check hourly frequency
        time_diff = df['ds'].diff().dropna()
        assert all(td == pd.Timedelta(hours=1) for td in time_diff)
        
        # Check values are positive (energy consumption)
        assert (df['y'] > 0).all()
    
    def test_reproducibility(self):
        """Test that generation is reproducible with same seed."""
        generator1 = SyntheticDataGenerator({'random_seed': 42})
        generator2 = SyntheticDataGenerator({'random_seed': 42})
        
        df1 = generator1.generate_trend_seasonal_noise()
        df2 = generator2.generate_trend_seasonal_noise()
        
        # Values should be identical
        assert np.array_equal(df1['y'].values, df2['y'].values)
        assert df1['ds'].equals(df2['ds'])
    
    def test_different_seeds_produce_different_data(self):
        """Test that different seeds produce different data."""
        generator1 = SyntheticDataGenerator({'random_seed': 42})
        generator2 = SyntheticDataGenerator({'random_seed': 123})
        
        df1 = generator1.generate_trend_seasonal_noise()
        df2 = generator2.generate_trend_seasonal_noise()
        
        # Values should be different (very unlikely to be identical)
        assert not np.array_equal(df1['y'].values, df2['y'].values)
    
    def test_edge_cases(self):
        """Test edge cases."""
        # Test with minimal points
        generator = SyntheticDataGenerator({'n_points': 1})
        df = generator.generate_trend_seasonal_noise()
        assert len(df) == 1
        
        # Test with zero trend
        generator = SyntheticDataGenerator({'trend_coefficient': 0.0})
        df = generator.generate_trend_seasonal_noise()
        assert isinstance(df, pd.DataFrame)
        
        # Test with zero seasonality
        generator = SyntheticDataGenerator({'seasonal_amplitude': 0.0})
        df = generator.generate_trend_seasonal_noise()
        assert isinstance(df, pd.DataFrame)
        
        # Test with zero noise
        generator = SyntheticDataGenerator({'noise_std': 0.0})
        df = generator.generate_trend_seasonal_noise()
        assert isinstance(df, pd.DataFrame)


if __name__ == "__main__":
    pytest.main([__file__])
