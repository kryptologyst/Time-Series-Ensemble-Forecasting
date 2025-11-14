"""Tests for time series models."""

import pytest
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import sys
from pathlib import Path

# Add src to path
sys.path.append(str(Path(__file__).parent.parent / "src"))

from src.models.arima_model import ARIMAModel
from src.models.prophet_model import ProphetModel
from src.models.lstm_model import LSTMModel
from src.models.transformer_model import TransformerModel
from src.models.ensemble_model import EnsembleModel
from src.data.data_generator import SyntheticDataGenerator


class TestARIMAModel:
    """Test cases for ARIMAModel."""
    
    def setup_method(self):
        """Set up test data."""
        generator = SyntheticDataGenerator({'n_points': 100, 'random_seed': 42})
        self.data = generator.generate_trend_seasonal_noise()
    
    def test_initialization(self):
        """Test model initialization."""
        model = ARIMAModel()
        
        assert model.model_name == "ARIMA"
        assert model.order == (5, 1, 0)
        assert model.auto_arima is True
        assert not model.is_fitted
    
    def test_fit(self):
        """Test model fitting."""
        model = ARIMAModel({'auto_arima': False, 'order': (1, 1, 1)})
        
        model.fit(self.data)
        
        assert model.is_fitted
        assert model.fitted_model is not None
        assert model.training_data is not None
        assert len(model.training_data) == len(self.data)
    
    def test_predict(self):
        """Test model prediction."""
        model = ARIMAModel({'auto_arima': False, 'order': (1, 1, 1)})
        model.fit(self.data)
        
        horizon = 10
        predictions = model.predict(horizon, confidence_intervals=True)
        
        assert 'forecast' in predictions
        assert 'lower_bound' in predictions
        assert 'upper_bound' in predictions
        
        assert len(predictions['forecast']) == horizon
        assert predictions['lower_bound'] is not None
        assert predictions['upper_bound'] is not None
        assert len(predictions['lower_bound']) == horizon
        assert len(predictions['upper_bound']) == horizon
    
    def test_predict_without_confidence_intervals(self):
        """Test prediction without confidence intervals."""
        model = ARIMAModel({'auto_arima': False, 'order': (1, 1, 1)})
        model.fit(self.data)
        
        predictions = model.predict(10, confidence_intervals=False)
        
        assert 'forecast' in predictions
        assert predictions['lower_bound'] is None
        assert predictions['upper_bound'] is None
    
    def test_get_model_info(self):
        """Test getting model information."""
        model = ARIMAModel({'auto_arima': False, 'order': (1, 1, 1)})
        
        # Before fitting
        info = model.get_model_info()
        assert info['status'] == 'not_fitted'
        
        # After fitting
        model.fit(self.data)
        info = model.get_model_info()
        
        assert 'model_name' in info
        assert 'order' in info
        assert 'aic' in info
        assert 'bic' in info
        assert info['model_name'] == 'ARIMA'
    
    def test_evaluate(self):
        """Test model evaluation."""
        model = ARIMAModel({'auto_arima': False, 'order': (1, 1, 1)})
        model.fit(self.data)
        
        # Create test data
        test_data = self.data.tail(20)
        
        results = model.evaluate(test_data)
        
        assert 'mae' in results
        assert 'mse' in results
        assert 'rmse' in results
        assert all(isinstance(v, (int, float)) for v in results.values())


class TestProphetModel:
    """Test cases for ProphetModel."""
    
    def setup_method(self):
        """Set up test data."""
        generator = SyntheticDataGenerator({'n_points': 100, 'random_seed': 42})
        self.data = generator.generate_trend_seasonal_noise()
    
    def test_initialization(self):
        """Test model initialization."""
        model = ProphetModel()
        
        assert model.model_name == "Prophet"
        assert model.yearly_seasonality is True
        assert model.weekly_seasonality is True
        assert not model.is_fitted
    
    def test_fit(self):
        """Test model fitting."""
        model = ProphetModel()
        
        model.fit(self.data)
        
        assert model.is_fitted
        assert model.fitted_model is not None
        assert model.training_data is not None
    
    def test_predict(self):
        """Test model prediction."""
        model = ProphetModel()
        model.fit(self.data)
        
        horizon = 10
        predictions = model.predict(horizon, confidence_intervals=True)
        
        assert 'forecast' in predictions
        assert len(predictions['forecast']) == horizon
        assert predictions['lower_bound'] is not None
        assert predictions['upper_bound'] is not None
    
    def test_get_model_info(self):
        """Test getting model information."""
        model = ProphetModel()
        
        # Before fitting
        info = model.get_model_info()
        assert info['status'] == 'not_fitted'
        
        # After fitting
        model.fit(self.data)
        info = model.get_model_info()
        
        assert 'model_name' in info
        assert info['model_name'] == 'Prophet'


class TestLSTMModel:
    """Test cases for LSTMModel."""
    
    def setup_method(self):
        """Set up test data."""
        generator = SyntheticDataGenerator({'n_points': 100, 'random_seed': 42})
        self.data = generator.generate_trend_seasonal_noise()
    
    def test_initialization(self):
        """Test model initialization."""
        model = LSTMModel()
        
        assert model.model_name == "LSTM"
        assert model.sequence_length == 30
        assert model.hidden_size == 64
        assert not model.is_fitted
    
    def test_fit(self):
        """Test model fitting."""
        model = LSTMModel({'epochs': 5, 'early_stopping_patience': 2})
        
        model.fit(self.data)
        
        assert model.is_fitted
        assert model.model is not None
        assert model.training_data is not None
    
    def test_predict(self):
        """Test model prediction."""
        model = LSTMModel({'epochs': 5, 'early_stopping_patience': 2})
        model.fit(self.data)
        
        horizon = 10
        predictions = model.predict(horizon, confidence_intervals=True)
        
        assert 'forecast' in predictions
        assert len(predictions['forecast']) == horizon
        assert predictions['lower_bound'] is not None
        assert predictions['upper_bound'] is not None
    
    def test_get_model_info(self):
        """Test getting model information."""
        model = LSTMModel({'epochs': 5, 'early_stopping_patience': 2})
        
        # Before fitting
        info = model.get_model_info()
        assert info['status'] == 'not_fitted'
        
        # After fitting
        model.fit(self.data)
        info = model.get_model_info()
        
        assert 'model_name' in info
        assert info['model_name'] == 'LSTM'


class TestTransformerModel:
    """Test cases for TransformerModel."""
    
    def setup_method(self):
        """Set up test data."""
        generator = SyntheticDataGenerator({'n_points': 100, 'random_seed': 42})
        self.data = generator.generate_trend_seasonal_noise()
    
    def test_initialization(self):
        """Test model initialization."""
        model = TransformerModel()
        
        assert model.model_name == "Transformer"
        assert model.sequence_length == 30
        assert model.d_model == 64
        assert not model.is_fitted
    
    def test_fit(self):
        """Test model fitting."""
        model = TransformerModel({'epochs': 5, 'early_stopping_patience': 2})
        
        model.fit(self.data)
        
        assert model.is_fitted
        assert model.model is not None
        assert model.training_data is not None
    
    def test_predict(self):
        """Test model prediction."""
        model = TransformerModel({'epochs': 5, 'early_stopping_patience': 2})
        model.fit(self.data)
        
        horizon = 10
        predictions = model.predict(horizon, confidence_intervals=True)
        
        assert 'forecast' in predictions
        assert len(predictions['forecast']) == horizon
        assert predictions['lower_bound'] is not None
        assert predictions['upper_bound'] is not None
    
    def test_get_model_info(self):
        """Test getting model information."""
        model = TransformerModel({'epochs': 5, 'early_stopping_patience': 2})
        
        # Before fitting
        info = model.get_model_info()
        assert info['status'] == 'not_fitted'
        
        # After fitting
        model.fit(self.data)
        info = model.get_model_info()
        
        assert 'model_name' in info
        assert info['model_name'] == 'Transformer'


class TestEnsembleModel:
    """Test cases for EnsembleModel."""
    
    def setup_method(self):
        """Set up test data."""
        generator = SyntheticDataGenerator({'n_points': 100, 'random_seed': 42})
        self.data = generator.generate_trend_seasonal_noise()
    
    def test_initialization(self):
        """Test model initialization."""
        model = EnsembleModel()
        
        assert model.model_name == "Ensemble"
        assert model.method == "weighted_average"
        assert not model.is_fitted
    
    def test_fit(self):
        """Test model fitting."""
        model = EnsembleModel({
            'models': {
                'arima': {'enabled': True, 'auto_arima': False, 'order': (1, 1, 1)},
                'prophet': {'enabled': True},
                'lstm': {'enabled': True, 'epochs': 5, 'early_stopping_patience': 2},
                'transformer': {'enabled': False}  # Disable transformer for faster testing
            }
        })
        
        model.fit(self.data)
        
        assert model.is_fitted
        assert len(model.models) > 0
    
    def test_predict(self):
        """Test model prediction."""
        model = EnsembleModel({
            'models': {
                'arima': {'enabled': True, 'auto_arima': False, 'order': (1, 1, 1)},
                'prophet': {'enabled': True},
                'lstm': {'enabled': True, 'epochs': 5, 'early_stopping_patience': 2},
                'transformer': {'enabled': False}
            }
        })
        
        model.fit(self.data)
        
        horizon = 10
        predictions = model.predict(horizon, confidence_intervals=True)
        
        assert 'forecast' in predictions
        assert len(predictions['forecast']) == horizon
        assert predictions['lower_bound'] is not None
        assert predictions['upper_bound'] is not None
    
    def test_get_individual_predictions(self):
        """Test getting individual model predictions."""
        model = EnsembleModel({
            'models': {
                'arima': {'enabled': True, 'auto_arima': False, 'order': (1, 1, 1)},
                'prophet': {'enabled': True},
                'lstm': {'enabled': True, 'epochs': 5, 'early_stopping_patience': 2},
                'transformer': {'enabled': False}
            }
        })
        
        model.fit(self.data)
        
        individual_predictions = model.get_individual_predictions(10)
        
        assert isinstance(individual_predictions, dict)
        assert len(individual_predictions) > 0
        
        for name, pred in individual_predictions.items():
            assert 'forecast' in pred
            assert len(pred['forecast']) == 10
    
    def test_get_model_info(self):
        """Test getting model information."""
        model = EnsembleModel({
            'models': {
                'arima': {'enabled': True, 'auto_arima': False, 'order': (1, 1, 1)},
                'prophet': {'enabled': True},
                'lstm': {'enabled': True, 'epochs': 5, 'early_stopping_patience': 2},
                'transformer': {'enabled': False}
            }
        })
        
        # Before fitting
        info = model.get_model_info()
        assert info['status'] == 'not_fitted'
        
        # After fitting
        model.fit(self.data)
        info = model.get_model_info()
        
        assert 'model_name' in info
        assert 'method' in info
        assert 'individual_models' in info
        assert info['model_name'] == 'Ensemble'


if __name__ == "__main__":
    pytest.main([__file__])
