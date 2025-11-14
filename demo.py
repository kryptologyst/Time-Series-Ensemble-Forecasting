#!/usr/bin/env python3
"""Simple demo script for the Time Series Ensemble Forecasting project."""

import sys
from pathlib import Path

# Add src to path
sys.path.append(str(Path(__file__).parent / "src"))

from src.main import TimeSeriesEnsembleApp


def main():
    """Run a simple demo of the ensemble forecasting system."""
    print("🚀 Time Series Ensemble Forecasting Demo")
    print("=" * 50)
    
    try:
        # Initialize application
        print("\n📋 Initializing application...")
        app = TimeSeriesEnsembleApp()
        
        # Generate synthetic data
        print("\n📊 Generating synthetic data...")
        data = app.generate_data("synthetic")
        print(f"   Generated {len(data)} data points")
        print(f"   Date range: {data['ds'].min()} to {data['ds'].max()}")
        print(f"   Value range: {data['y'].min():.2f} to {data['y'].max():.2f}")
        
        # Train ensemble model
        print("\n🤖 Training ensemble model...")
        model = app.train_models()
        print(f"   Trained ensemble with {len(model.models)} individual models")
        
        # Make forecast
        print("\n🔮 Making forecast...")
        forecast_results = app.make_forecast(horizon=30)
        print(f"   Generated forecast for {forecast_results['horizon']} steps")
        
        # Evaluate models
        print("\n📈 Evaluating models...")
        evaluation_results = app.evaluate_models(test_split=0.2)
        
        # Display results
        print("\n📊 RESULTS SUMMARY:")
        print("-" * 30)
        
        for model_name, metrics in evaluation_results.items():
            print(f"\n{model_name}:")
            for metric, value in metrics.items():
                print(f"  {metric.upper()}: {value:.4f}")
        
        # Find best model
        best_model = min(evaluation_results.keys(), 
                        key=lambda x: evaluation_results[x]['mae'])
        print(f"\n🏆 Best performing model: {best_model}")
        print(f"   MAE: {evaluation_results[best_model]['mae']:.4f}")
        
        print("\n✅ Demo completed successfully!")
        print("\n💡 Next steps:")
        print("   - Run 'streamlit run streamlit_app.py' for interactive interface")
        print("   - Check notebooks/ for detailed analysis")
        print("   - Modify config/config.yaml for customization")
        
    except Exception as e:
        print(f"\n❌ Demo failed: {e}")
        print("\n🔧 Troubleshooting:")
        print("   - Ensure all dependencies are installed: pip install -r requirements.txt")
        print("   - Check that Python 3.10+ is being used")
        print("   - Verify all files are in the correct locations")
        return 1
    
    return 0


if __name__ == "__main__":
    sys.exit(main())
