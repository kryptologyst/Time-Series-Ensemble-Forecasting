# Time Series Ensemble Forecasting

A comprehensive Python project for time series forecasting using ensemble methods that combines multiple state-of-the-art models to improve prediction accuracy and robustness.

## Overview

This project implements an ensemble forecasting system that combines:
- **ARIMA**: Traditional statistical model for trend and seasonality analysis
- **Prophet**: Facebook's forecasting tool with built-in seasonality handling
- **LSTM**: Deep learning model for capturing complex nonlinear patterns
- **Transformer**: State-of-the-art attention-based model for sequence modeling

The ensemble approach leverages the strengths of each individual model while mitigating their weaknesses, resulting in more robust and accurate forecasts.

## Features

### Core Functionality
- **Multiple Forecasting Models**: ARIMA, Prophet, LSTM, and Transformer implementations
- **Ensemble Methods**: Simple average, weighted average, and stacking approaches
- **Automatic Model Selection**: Auto-ARIMA for optimal parameter selection
- **Confidence Intervals**: Probabilistic forecasting with uncertainty quantification
- **Cross-Validation**: Time series cross-validation for robust model evaluation
- **Anomaly Detection**: Built-in anomaly detection capabilities

### Data Generation
- **Synthetic Data**: Configurable synthetic time series with trend, seasonality, and noise
- **Real Data Integration**: Support for loading real-world datasets
- **Multiple Patterns**: Generate various time series patterns for testing
- **Anomaly Injection**: Add different types of anomalies for testing

### Visualization & Analysis
- **Interactive Plots**: Plotly-based interactive visualizations
- **Model Comparison**: Side-by-side comparison of individual models and ensemble
- **Performance Metrics**: Comprehensive evaluation metrics (MAE, MSE, RMSE, MAPE, SMAPE, MASE)
- **Time Series Decomposition**: Trend, seasonal, and residual component analysis
- **Residual Analysis**: Statistical analysis of model residuals

### User Interfaces
- **Streamlit Web App**: Interactive web interface for data exploration and forecasting
- **Command Line Interface**: Script-based execution for batch processing
- **Jupyter Notebooks**: Notebook-based analysis and experimentation

## Installation

### Prerequisites
- Python 3.10 or higher
- pip package manager

### Install Dependencies

```bash
# Clone the repository
git clone https://github.com/kryptologyst/Time-Series-Ensemble-Forecasting.git
cd Time-Series-Ensemble-Forecasting

# Install dependencies
pip install -r requirements.txt
```

### Optional: GPU Support for Deep Learning Models

For faster training of LSTM and Transformer models, install PyTorch with CUDA support:

```bash
# For CUDA 11.8
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118

# For CUDA 12.1
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121
```

## Quick Start

### 1. Web Interface (Recommended for Beginners)

Launch the Streamlit web application:

```bash
streamlit run streamlit_app.py
```

Open your browser to `http://localhost:8501` and follow the interactive interface to:
- Generate or load time series data
- Configure model parameters
- Train ensemble models
- Generate forecasts
- Evaluate model performance

### 2. Command Line Interface

Run the complete forecasting pipeline:

```bash
# Using synthetic data
python src/main.py --data-type synthetic --horizon 30

# Using real data
python src/main.py --data-type real --horizon 30 --test-split 0.2
```

### 3. Programmatic Usage

```python
import sys
from pathlib import Path
sys.path.append(str(Path(__file__).parent / "src"))

from src.main import TimeSeriesEnsembleApp

# Initialize application
app = TimeSeriesEnsembleApp()

# Generate synthetic data
data = app.generate_data("synthetic")

# Train ensemble model
model = app.train_models()

# Make forecast
forecast_results = app.make_forecast(horizon=30)

# Evaluate models
evaluation_results = app.evaluate_models()

# Plot results
app.plot_results(forecast_results, evaluation_results)
```

## Project Structure

```
time-series-ensemble-forecasting/
├── src/                          # Source code
│   ├── models/                   # Model implementations
│   │   ├── base_model.py         # Abstract base class
│   │   ├── arima_model.py        # ARIMA implementation
│   │   ├── prophet_model.py       # Prophet implementation
│   │   ├── lstm_model.py         # LSTM implementation
│   │   ├── transformer_model.py  # Transformer implementation
│   │   └── ensemble_model.py     # Ensemble combination
│   ├── data/                     # Data utilities
│   │   └── data_generator.py     # Data generation and loading
│   ├── utils/                    # Utility functions
│   │   ├── config.py             # Configuration management
│   │   └── logging_config.py     # Logging setup
│   ├── visualization/             # Plotting utilities
│   │   └── plotting.py           # Visualization functions
│   └── main.py                   # Main application script
├── config/                       # Configuration files
│   └── config.yaml              # Main configuration
├── tests/                        # Unit tests
│   ├── test_data_generator.py    # Data generation tests
│   └── test_models.py           # Model tests
├── notebooks/                    # Jupyter notebooks
├── data/                         # Data storage
│   ├── raw/                      # Raw data files
│   └── processed/                # Processed data files
├── models/                       # Model storage
│   ├── saved/                    # Saved models
│   └── checkpoints/              # Training checkpoints
├── logs/                         # Log files
├── plots/                        # Generated plots
├── results/                      # Results and outputs
├── streamlit_app.py             # Streamlit web interface
├── requirements.txt             # Python dependencies
├── .gitignore                   # Git ignore rules
└── README.md                    # This file
```

## Configuration

The project uses YAML configuration files for easy customization. Key configuration options:

### Data Configuration
```yaml
data:
  synthetic:
    n_points: 150
    trend_coefficient: 0.05
    seasonal_amplitude: 3.0
    seasonal_period: 30
    noise_std: 0.5
    random_seed: 42
```

### Model Configuration
```yaml
models:
  arima:
    enabled: true
    auto_arima: true
    max_p: 5
    max_d: 2
    max_q: 5
  
  lstm:
    enabled: true
    sequence_length: 30
    hidden_size: 64
    num_layers: 2
    dropout: 0.2
    learning_rate: 0.001
    epochs: 100
```

### Ensemble Configuration
```yaml
ensemble:
  method: "weighted_average"  # simple_average, weighted_average, stacking
  weights:
    arima: 0.3
    prophet: 0.3
    lstm: 0.2
    transformer: 0.2
```

## Model Details

### ARIMA Model
- **Purpose**: Captures linear trends and seasonality
- **Strengths**: Interpretable, fast, good for stationary data
- **Configuration**: Automatic parameter selection with auto-ARIMA
- **Use Case**: Baseline forecasting, trend analysis

### Prophet Model
- **Purpose**: Handles multiple seasonality patterns and holidays
- **Strengths**: Robust to missing data, handles holidays, interpretable
- **Configuration**: Additive/multiplicative seasonality, changepoint detection
- **Use Case**: Business forecasting, seasonal data

### LSTM Model
- **Purpose**: Captures complex nonlinear patterns and long-term dependencies
- **Strengths**: Handles non-stationary data, learns complex patterns
- **Configuration**: Attention mechanism, dropout regularization, early stopping
- **Use Case**: Complex pattern recognition, non-linear relationships

### Transformer Model
- **Purpose**: State-of-the-art sequence modeling with attention mechanisms
- **Strengths**: Parallel processing, long-range dependencies, flexible architecture
- **Configuration**: Multi-head attention, positional encoding, layer normalization
- **Use Case**: Advanced pattern recognition, complex time series

### Ensemble Methods

#### Simple Average
- Combines predictions by taking the mean
- Simple and robust approach
- Equal weight to all models

#### Weighted Average
- Combines predictions with learned weights
- Weights optimized using cross-validation
- Allows models to contribute differently

#### Stacking
- Uses a meta-model to learn optimal combination
- Meta-model trained on individual model predictions
- More sophisticated combination strategy

## Evaluation Metrics

The project provides comprehensive evaluation metrics:

- **MAE (Mean Absolute Error)**: Average absolute difference
- **MSE (Mean Squared Error)**: Average squared difference
- **RMSE (Root Mean Squared Error)**: Square root of MSE
- **MAPE (Mean Absolute Percentage Error)**: Percentage-based error
- **SMAPE (Symmetric Mean Absolute Percentage Error)**: Symmetric percentage error
- **MASE (Mean Absolute Scaled Error)**: Scaled error relative to naive forecast

## Advanced Usage

### Custom Data Integration

```python
from src.data.data_generator import SyntheticDataGenerator

# Generate custom synthetic data
generator = SyntheticDataGenerator({
    'n_points': 200,
    'trend_coefficient': 0.1,
    'seasonal_amplitude': 5.0,
    'seasonal_period': 7,
    'noise_std': 1.0
})

data = generator.generate_trend_seasonal_noise()
```

### Model Customization

```python
from src.models.lstm_model import LSTMModel

# Custom LSTM configuration
lstm_model = LSTMModel({
    'sequence_length': 50,
    'hidden_size': 128,
    'num_layers': 3,
    'dropout': 0.3,
    'learning_rate': 0.0001,
    'epochs': 200
})
```

### Ensemble Customization

```python
from src.models.ensemble_model import EnsembleModel

# Custom ensemble configuration
ensemble = EnsembleModel({
    'method': 'stacking',
    'models': {
        'arima': {'enabled': True},
        'prophet': {'enabled': True},
        'lstm': {'enabled': True},
        'transformer': {'enabled': False}
    }
})
```

## Testing

Run the test suite:

```bash
# Run all tests
pytest tests/

# Run specific test file
pytest tests/test_models.py

# Run with coverage
pytest tests/ --cov=src --cov-report=html
```

## Performance Optimization

### GPU Acceleration
- LSTM and Transformer models automatically use GPU if available
- Set `CUDA_VISIBLE_DEVICES` environment variable to specify GPU

### Memory Optimization
- Use smaller batch sizes for large datasets
- Reduce sequence length for memory-constrained environments
- Enable gradient checkpointing for large models

### Speed Optimization
- Use auto-ARIMA for faster ARIMA parameter selection
- Reduce epochs for LSTM/Transformer during development
- Use smaller models for prototyping

## Troubleshooting

### Common Issues

1. **Import Errors**: Ensure all dependencies are installed correctly
2. **Memory Issues**: Reduce batch size or model complexity
3. **CUDA Errors**: Check PyTorch CUDA installation
4. **Prophet Installation**: May require additional system dependencies

### Debug Mode

Enable debug logging:

```python
import logging
logging.basicConfig(level=logging.DEBUG)
```

### Performance Profiling

```python
import cProfile
cProfile.run('your_function()')
```

## Contributing

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Add tests for new functionality
5. Ensure all tests pass
6. Submit a pull request

### Development Setup

```bash
# Install development dependencies
pip install -r requirements.txt
pip install pytest pytest-cov black flake8 mypy

# Run code formatting
black src/ tests/

# Run linting
flake8 src/ tests/

# Run type checking
mypy src/
```

## License

This project is licensed under the MIT License - see the LICENSE file for details.

## Acknowledgments

- Facebook Prophet team for the Prophet forecasting library
- PyTorch team for the deep learning framework
- Statsmodels team for statistical modeling tools
- Streamlit team for the web interface framework

## Support

For questions, issues, or contributions:
- Open an issue on GitHub
- Check the documentation
- Review the test cases for usage examples

## Roadmap

- [ ] Add more forecasting models (XGBoost, LightGBM, etc.)
- [ ] Implement probabilistic forecasting
- [ ] Add automated hyperparameter optimization
- [ ] Support for multivariate time series
- [ ] Real-time forecasting capabilities
- [ ] Model interpretability tools
- [ ] Advanced ensemble methods (boosting, bagging)
- [ ] Integration with cloud platforms (AWS, GCP, Azure)
# Time-Series-Ensemble-Forecasting
