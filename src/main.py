"""Main application script for the Time Series Ensemble Forecasting project."""

import argparse
import sys
from pathlib import Path
from typing import Dict, Any, Optional
import pandas as pd
import numpy as np
from datetime import datetime

# Add src to path
sys.path.append(str(Path(__file__).parent))

from src.utils.config import config
from src.utils.logging_config import setup_logging
from src.data.data_generator import SyntheticDataGenerator, load_real_data
from src.models.ensemble_model import EnsembleModel
from src.visualization.plotting import TimeSeriesPlotter

logger = setup_logging()


class TimeSeriesEnsembleApp:
    """Main application class for time series ensemble forecasting."""
    
    def __init__(self):
        """Initialize the application."""
        self.config = config
        self.plotter = TimeSeriesPlotter()
        self.ensemble_model = None
        self.data = None
        
        # Create necessary directories
        self.config.create_directories()
        
        logger.info("Time Series Ensemble Application initialized")
    
    def generate_data(self, data_type: str = "synthetic") -> pd.DataFrame:
        """Generate or load time series data.
        
        Args:
            data_type: Type of data to generate ('synthetic' or 'real')
            
        Returns:
            DataFrame with time series data
        """
        logger.info(f"Generating {data_type} data...")
        
        if data_type == "synthetic":
            generator = SyntheticDataGenerator()
            self.data = generator.generate_trend_seasonal_noise()
            
            # Optionally add anomalies
            add_anomalies = self.config.get('data.synthetic.add_anomalies', False)
            if add_anomalies:
                anomaly_rate = self.config.get('data.synthetic.anomaly_rate', 0.05)
                anomaly_type = self.config.get('data.synthetic.anomaly_type', 'spike')
                self.data = generator.add_anomalies(self.data, anomaly_rate, anomaly_type)
                
        elif data_type == "real":
            data_source = self.config.get('data.real_data.source', 'energy')
            self.data = load_real_data(data_source)
            
        else:
            raise ValueError(f"Unknown data type: {data_type}")
        
        logger.info(f"Data generated: {len(self.data)} points from {self.data['ds'].min()} to {self.data['ds'].max()}")
        return self.data
    
    def train_models(self) -> EnsembleModel:
        """Train the ensemble model.
        
        Returns:
            Trained ensemble model
        """
        if self.data is None:
            raise ValueError("No data available. Please generate data first.")
        
        logger.info("Training ensemble model...")
        
        # Initialize ensemble model
        self.ensemble_model = EnsembleModel()
        
        # Train the model
        self.ensemble_model.fit(self.data)
        
        logger.info("Ensemble model training completed")
        return self.ensemble_model
    
    def make_forecast(self, horizon: Optional[int] = None) -> Dict[str, Any]:
        """Make ensemble forecast.
        
        Args:
            horizon: Forecast horizon. If None, uses config value.
            
        Returns:
            Dictionary with forecast results
        """
        if self.ensemble_model is None:
            raise ValueError("Model not trained. Please train models first.")
        
        if horizon is None:
            horizon = self.config.get_forecasting_config().get('horizon', 30)
        
        logger.info(f"Making forecast for {horizon} steps...")
        
        # Get ensemble forecast
        ensemble_forecast = self.ensemble_model.predict(horizon, confidence_intervals=True)
        
        # Get individual model forecasts
        individual_forecasts = self.ensemble_model.get_individual_predictions(horizon)
        
        # Create forecast dates
        last_date = self.data['ds'].max()
        forecast_dates = pd.date_range(
            start=last_date + pd.Timedelta(days=1),
            periods=horizon,
            freq='D'
        )
        
        forecast_results = {
            'ensemble_forecast': ensemble_forecast,
            'individual_forecasts': individual_forecasts,
            'forecast_dates': forecast_dates,
            'horizon': horizon
        }
        
        logger.info("Forecast completed successfully")
        return forecast_results
    
    def evaluate_models(self, test_split: float = 0.2) -> Dict[str, Dict[str, float]]:
        """Evaluate individual models and ensemble.
        
        Args:
            test_split: Fraction of data to use for testing
            
        Returns:
            Dictionary with evaluation results
        """
        if self.ensemble_model is None:
            raise ValueError("Model not trained. Please train models first.")
        
        logger.info("Evaluating models...")
        
        # Split data
        split_idx = int(len(self.data) * (1 - test_split))
        train_data = self.data.iloc[:split_idx]
        test_data = self.data.iloc[split_idx:]
        
        if len(test_data) == 0:
            raise ValueError("Test data is empty. Increase test_split or use more data.")
        
        # Evaluate ensemble model
        ensemble_results = self.ensemble_model.evaluate(test_data)
        
        # Evaluate individual models
        individual_results = {}
        for name, model in self.ensemble_model.models.items():
            try:
                individual_results[name] = model.evaluate(test_data)
            except Exception as e:
                logger.error(f"Failed to evaluate {name}: {e}")
                continue
        
        # Add ensemble results
        individual_results['ensemble'] = ensemble_results
        
        logger.info("Model evaluation completed")
        return individual_results
    
    def plot_results(self, forecast_results: Dict[str, Any], evaluation_results: Optional[Dict[str, Dict[str, float]]] = None) -> None:
        """Plot forecasting and evaluation results.
        
        Args:
            forecast_results: Results from make_forecast
            evaluation_results: Results from evaluate_models
        """
        logger.info("Creating visualizations...")
        
        # Plot ensemble forecast
        self.plotter.plot_ensemble_forecast(
            historical_data=self.data,
            individual_forecasts=forecast_results['individual_forecasts'],
            ensemble_forecast=forecast_results['ensemble_forecast'],
            forecast_dates=forecast_results['forecast_dates'],
            title="Ensemble Time Series Forecast"
        )
        
        # Plot interactive forecast
        self.plotter.plot_interactive_forecast(
            historical_data=self.data,
            forecasts=forecast_results['individual_forecasts'],
            forecast_dates=forecast_results['forecast_dates'],
            title="Interactive Forecast Comparison"
        )
        
        # Plot evaluation results if available
        if evaluation_results:
            self.plotter.plot_model_evaluation(
                evaluation_results=evaluation_results,
                title="Model Performance Comparison"
            )
        
        # Plot time series decomposition
        self.plotter.plot_decomposition(
            data=self.data,
            title="Time Series Decomposition"
        )
        
        logger.info("Visualizations completed")
    
    def save_results(self, forecast_results: Dict[str, Any], evaluation_results: Optional[Dict[str, Dict[str, float]]] = None) -> None:
        """Save results to files.
        
        Args:
            forecast_results: Results from make_forecast
            evaluation_results: Results from evaluate_models
        """
        logger.info("Saving results...")
        
        # Save forecast results
        forecast_df = pd.DataFrame({
            'date': forecast_results['forecast_dates'],
            'ensemble_forecast': forecast_results['ensemble_forecast']['forecast']
        })
        
        # Add individual forecasts
        for name, forecast in forecast_results['individual_forecasts'].items():
            forecast_df[f'{name}_forecast'] = forecast['forecast']
        
        # Save to CSV
        results_dir = Path(self.config.get_paths_config().get('results_dir', 'results'))
        results_dir.mkdir(exist_ok=True)
        
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        forecast_file = results_dir / f"forecast_results_{timestamp}.csv"
        forecast_df.to_csv(forecast_file, index=False)
        
        # Save evaluation results
        if evaluation_results:
            eval_df = pd.DataFrame(evaluation_results).T
            eval_file = results_dir / f"evaluation_results_{timestamp}.csv"
            eval_df.to_csv(eval_file)
        
        # Save model
        models_dir = Path(self.config.get_paths_config().get('models_dir', 'models'))
        models_dir.mkdir(exist_ok=True)
        model_file = models_dir / f"ensemble_model_{timestamp}.joblib"
        self.ensemble_model.save_model(str(model_file))
        
        logger.info(f"Results saved to {results_dir}")
    
    def run_full_pipeline(self, data_type: str = "synthetic") -> None:
        """Run the complete forecasting pipeline.
        
        Args:
            data_type: Type of data to use ('synthetic' or 'real')
        """
        logger.info("Starting full forecasting pipeline...")
        
        try:
            # Generate data
            self.generate_data(data_type)
            
            # Train models
            self.train_models()
            
            # Make forecast
            forecast_results = self.make_forecast()
            
            # Evaluate models
            evaluation_results = self.evaluate_models()
            
            # Plot results
            self.plot_results(forecast_results, evaluation_results)
            
            # Save results
            self.save_results(forecast_results, evaluation_results)
            
            logger.info("Full pipeline completed successfully!")
            
        except Exception as e:
            logger.error(f"Pipeline failed: {e}")
            raise


def main():
    """Main entry point."""
    parser = argparse.ArgumentParser(description="Time Series Ensemble Forecasting")
    parser.add_argument("--data-type", choices=["synthetic", "real"], default="synthetic",
                       help="Type of data to use")
    parser.add_argument("--horizon", type=int, default=None,
                       help="Forecast horizon")
    parser.add_argument("--test-split", type=float, default=0.2,
                       help="Test split for evaluation")
    parser.add_argument("--config", type=str, default=None,
                       help="Path to configuration file")
    
    args = parser.parse_args()
    
    # Initialize application
    app = TimeSeriesEnsembleApp()
    
    # Override config if provided
    if args.config:
        app.config = config.__class__(args.config)
    
    # Run pipeline
    app.run_full_pipeline(data_type=args.data_type)


if __name__ == "__main__":
    main()
