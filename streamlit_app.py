"""Streamlit web interface for Time Series Ensemble Forecasting."""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
import sys
from pathlib import Path
import time

# Add src to path
sys.path.append(str(Path(__file__).parent / "src"))

from src.utils.config import config
from src.utils.logging_config import setup_logging
from src.data.data_generator import SyntheticDataGenerator, load_real_data
from src.models.ensemble_model import EnsembleModel
from src.visualization.plotting import TimeSeriesPlotter

# Set page config
st.set_page_config(
    page_title="Time Series Ensemble Forecasting",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Initialize logger
logger = setup_logging()


@st.cache_data
def generate_synthetic_data(n_points: int, trend_coeff: float, seasonal_amp: float, 
                          seasonal_period: int, noise_std: float, random_seed: int) -> pd.DataFrame:
    """Generate synthetic data with caching."""
    generator = SyntheticDataGenerator({
        'n_points': n_points,
        'trend_coefficient': trend_coeff,
        'seasonal_amplitude': seasonal_amp,
        'seasonal_period': seasonal_period,
        'noise_std': noise_std,
        'random_seed': random_seed
    })
    return generator.generate_trend_seasonal_noise()


@st.cache_resource
def train_ensemble_model(data: pd.DataFrame, model_config: dict) -> EnsembleModel:
    """Train ensemble model with caching."""
    ensemble_model = EnsembleModel(model_config)
    ensemble_model.fit(data)
    return ensemble_model


def create_forecast_plot(historical_data: pd.DataFrame, forecasts: dict, 
                        forecast_dates: pd.DatetimeIndex, title: str) -> go.Figure:
    """Create interactive forecast plot."""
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
        template='plotly_white',
        height=500
    )
    
    return fig


def create_evaluation_plot(evaluation_results: dict) -> go.Figure:
    """Create model evaluation comparison plot."""
    # Prepare data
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
    
    fig = make_subplots(
        rows=1, cols=len(metrics),
        subplot_titles=[f'{metric}' for metric in metrics],
        specs=[[{"secondary_y": False}] * len(metrics)]
    )
    
    colors = px.colors.qualitative.Set1
    
    for i, metric in enumerate(metrics):
        metric_data = df_metrics[df_metrics['Metric'] == metric]
        
        fig.add_trace(
            go.Bar(
                x=metric_data['Model'],
                y=metric_data['Value'],
                name=metric,
                marker_color=colors[i % len(colors)],
                showlegend=False
            ),
            row=1, col=i+1
        )
    
    fig.update_layout(
        title="Model Performance Comparison",
        height=400,
        template='plotly_white'
    )
    
    return fig


def main():
    """Main Streamlit application."""
    st.title("📈 Time Series Ensemble Forecasting")
    st.markdown("---")
    
    # Sidebar configuration
    st.sidebar.header("Configuration")
    
    # Data type selection
    data_type = st.sidebar.selectbox(
        "Data Type",
        ["Synthetic", "Real Data"],
        help="Choose between synthetic data or real time series data"
    )
    
    # Synthetic data parameters
    if data_type == "Synthetic":
        st.sidebar.subheader("Synthetic Data Parameters")
        
        n_points = st.sidebar.slider("Number of Points", 50, 500, 150)
        trend_coeff = st.sidebar.slider("Trend Coefficient", 0.0, 0.1, 0.05, 0.001)
        seasonal_amp = st.sidebar.slider("Seasonal Amplitude", 0.0, 10.0, 3.0, 0.1)
        seasonal_period = st.sidebar.slider("Seasonal Period", 7, 365, 30)
        noise_std = st.sidebar.slider("Noise Standard Deviation", 0.0, 2.0, 0.5, 0.1)
        random_seed = st.sidebar.number_input("Random Seed", 0, 1000, 42)
        
        # Generate data button
        if st.sidebar.button("Generate Data", type="primary"):
            with st.spinner("Generating synthetic data..."):
                data = generate_synthetic_data(
                    n_points, trend_coeff, seasonal_amp, 
                    seasonal_period, noise_std, random_seed
                )
                st.session_state.data = data
                st.session_state.data_type = "synthetic"
    
    else:  # Real data
        st.sidebar.subheader("Real Data Selection")
        
        data_source = st.sidebar.selectbox(
            "Data Source",
            ["energy", "traffic"],
            help="Select a real time series dataset"
        )
        
        if st.sidebar.button("Load Real Data", type="primary"):
            with st.spinner("Loading real data..."):
                try:
                    data = load_real_data(data_source)
                    st.session_state.data = data
                    st.sidebar.success(f"Loaded {len(data)} data points")
                except Exception as e:
                    st.sidebar.error(f"Failed to load data: {e}")
    
    # Model configuration
    st.sidebar.subheader("Model Configuration")
    
    # Individual model toggles
    use_arima = st.sidebar.checkbox("ARIMA", value=True)
    use_prophet = st.sidebar.checkbox("Prophet", value=True)
    use_lstm = st.sidebar.checkbox("LSTM", value=True)
    use_transformer = st.sidebar.checkbox("Transformer", value=True)
    
    # Ensemble method
    ensemble_method = st.sidebar.selectbox(
        "Ensemble Method",
        ["simple_average", "weighted_average", "stacking"],
        help="Method to combine individual model predictions"
    )
    
    # Forecast parameters
    st.sidebar.subheader("Forecast Parameters")
    horizon = st.sidebar.slider("Forecast Horizon", 5, 100, 30)
    test_split = st.sidebar.slider("Test Split", 0.1, 0.5, 0.2, 0.05)
    
    # Main content area
    if 'data' not in st.session_state:
        st.info("👈 Please configure and generate data in the sidebar to get started.")
        st.markdown("""
        ### About This Application
        
        This application demonstrates ensemble methods for time series forecasting, combining multiple models:
        
        - **ARIMA**: Traditional statistical model for trend and seasonality
        - **Prophet**: Facebook's forecasting tool with built-in seasonality handling
        - **LSTM**: Deep learning model for capturing complex patterns
        - **Transformer**: State-of-the-art attention-based model
        
        ### Features
        
        - Interactive data generation and visualization
        - Multiple ensemble methods (simple average, weighted average, stacking)
        - Model performance comparison
        - Real-time forecasting with confidence intervals
        - Export capabilities for results and models
        
        ### Getting Started
        
        1. Choose your data type (synthetic or real)
        2. Configure the parameters in the sidebar
        3. Generate/load your data
        4. Train the ensemble model
        5. Explore the forecasts and evaluations
        """)
        return
    
    data = st.session_state.data
    
    # Display data info
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.metric("Data Points", len(data))
    with col2:
        st.metric("Start Date", data['ds'].min().strftime('%Y-%m-%d'))
    with col3:
        st.metric("End Date", data['ds'].max().strftime('%Y-%m-%d'))
    with col4:
        st.metric("Mean Value", f"{data['y'].mean():.2f}")
    
    # Data visualization
    st.subheader("📊 Data Overview")
    
    # Time series plot
    fig_data = px.line(data, x='ds', y='y', title="Time Series Data")
    fig_data.update_layout(height=400, template='plotly_white')
    st.plotly_chart(fig_data, use_container_width=True)
    
    # Data statistics
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("📈 Data Statistics")
        st.dataframe(data['y'].describe())
    
    with col2:
        st.subheader("📋 Data Info")
        st.json({
            "Total Points": len(data),
            "Date Range": f"{data['ds'].min()} to {data['ds'].max()}",
            "Frequency": "Daily",
            "Missing Values": data['y'].isnull().sum()
        })
    
    # Model training section
    st.subheader("🤖 Model Training")
    
    # Prepare model configuration
    model_config = {
        'models': {
            'arima': {'enabled': use_arima},
            'prophet': {'enabled': use_prophet},
            'lstm': {'enabled': use_lstm},
            'transformer': {'enabled': use_transformer}
        },
        'ensemble': {
            'method': ensemble_method
        }
    }
    
    if st.button("🚀 Train Ensemble Model", type="primary"):
        if not any([use_arima, use_prophet, use_lstm, use_transformer]):
            st.error("Please select at least one model to train.")
        else:
            with st.spinner("Training ensemble model... This may take a few minutes."):
                try:
                    # Train model
                    ensemble_model = train_ensemble_model(data, model_config)
                    st.session_state.ensemble_model = ensemble_model
                    st.success("✅ Model training completed!")
                    
                    # Display model info
                    model_info = ensemble_model.get_model_info()
                    st.json(model_info)
                    
                except Exception as e:
                    st.error(f"❌ Training failed: {e}")
                    logger.error(f"Model training failed: {e}")
    
    # Forecasting section
    if 'ensemble_model' in st.session_state:
        st.subheader("🔮 Forecasting")
        
        ensemble_model = st.session_state.ensemble_model
        
        if st.button("📊 Generate Forecast", type="primary"):
            with st.spinner("Generating forecasts..."):
                try:
                    # Make forecast
                    ensemble_forecast = ensemble_model.predict(horizon, confidence_intervals=True)
                    individual_forecasts = ensemble_model.get_individual_predictions(horizon)
                    
                    # Create forecast dates
                    last_date = data['ds'].max()
                    forecast_dates = pd.date_range(
                        start=last_date + pd.Timedelta(days=1),
                        periods=horizon,
                        freq='D'
                    )
                    
                    # Store in session state
                    st.session_state.forecast_results = {
                        'ensemble_forecast': ensemble_forecast,
                        'individual_forecasts': individual_forecasts,
                        'forecast_dates': forecast_dates
                    }
                    
                    st.success("✅ Forecast generated successfully!")
                    
                except Exception as e:
                    st.error(f"❌ Forecasting failed: {e}")
                    logger.error(f"Forecasting failed: {e}")
        
        # Display forecasts
        if 'forecast_results' in st.session_state:
            forecast_results = st.session_state.forecast_results
            
            # Main forecast plot
            fig_forecast = create_forecast_plot(
                data, 
                forecast_results['individual_forecasts'],
                forecast_results['forecast_dates'],
                "Ensemble Forecast Comparison"
            )
            st.plotly_chart(fig_forecast, use_container_width=True)
            
            # Forecast table
            st.subheader("📋 Forecast Results")
            
            forecast_df = pd.DataFrame({
                'Date': forecast_results['forecast_dates'],
                'Ensemble Forecast': forecast_results['ensemble_forecast']['forecast']
            })
            
            # Add individual forecasts
            for name, forecast in forecast_results['individual_forecasts'].items():
                forecast_df[f'{name} Forecast'] = forecast['forecast']
            
            st.dataframe(forecast_df.round(3))
            
            # Download forecast
            csv = forecast_df.to_csv(index=False)
            st.download_button(
                label="📥 Download Forecast CSV",
                data=csv,
                file_name=f"forecast_results_{pd.Timestamp.now().strftime('%Y%m%d_%H%M%S')}.csv",
                mime="text/csv"
            )
    
    # Model evaluation section
    if 'ensemble_model' in st.session_state:
        st.subheader("📊 Model Evaluation")
        
        ensemble_model = st.session_state.ensemble_model
        
        if st.button("📈 Evaluate Models", type="primary"):
            with st.spinner("Evaluating models..."):
                try:
                    # Split data for evaluation
                    split_idx = int(len(data) * (1 - test_split))
                    train_data = data.iloc[:split_idx]
                    test_data = data.iloc[split_idx:]
                    
                    if len(test_data) == 0:
                        st.error("Test data is empty. Please increase the test split or use more data.")
                    else:
                        # Evaluate models
                        evaluation_results = {}
                        
                        # Evaluate ensemble
                        ensemble_results = ensemble_model.evaluate(test_data)
                        evaluation_results['Ensemble'] = ensemble_results
                        
                        # Evaluate individual models
                        for name, model in ensemble_model.models.items():
                            try:
                                individual_results = model.evaluate(test_data)
                                evaluation_results[name.title()] = individual_results
                            except Exception as e:
                                st.warning(f"Could not evaluate {name}: {e}")
                        
                        st.session_state.evaluation_results = evaluation_results
                        st.success("✅ Model evaluation completed!")
                        
                except Exception as e:
                    st.error(f"❌ Evaluation failed: {e}")
                    logger.error(f"Model evaluation failed: {e}")
        
        # Display evaluation results
        if 'evaluation_results' in st.session_state:
            evaluation_results = st.session_state.evaluation_results
            
            # Evaluation plot
            fig_eval = create_evaluation_plot(evaluation_results)
            st.plotly_chart(fig_eval, use_container_width=True)
            
            # Evaluation table
            st.subheader("📋 Evaluation Metrics")
            eval_df = pd.DataFrame(evaluation_results).T
            st.dataframe(eval_df.round(4))
            
            # Download evaluation results
            csv_eval = eval_df.to_csv()
            st.download_button(
                label="📥 Download Evaluation CSV",
                data=csv_eval,
                file_name=f"evaluation_results_{pd.Timestamp.now().strftime('%Y%m%d_%H%M%S')}.csv",
                mime="text/csv"
            )
    
    # Footer
    st.markdown("---")
    st.markdown("""
    <div style='text-align: center; color: gray;'>
        Time Series Ensemble Forecasting Application | 
        Built with Streamlit, PyTorch, and scikit-learn
    </div>
    """, unsafe_allow_html=True)


if __name__ == "__main__":
    main()
