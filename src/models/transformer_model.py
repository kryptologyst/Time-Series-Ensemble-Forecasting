"""Enhanced Transformer model implementation for time series forecasting."""

from typing import Dict, Any, Optional, Tuple
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import TensorDataset, DataLoader
from sklearn.preprocessing import MinMaxScaler
import matplotlib.pyplot as plt

from .base_model import BaseTimeSeriesModel
from ..utils.logging_config import get_logger

logger = get_logger(__name__)


class TransformerModel(BaseTimeSeriesModel):
    """Enhanced Transformer model for time series forecasting."""
    
    def __init__(self, config_dict: Optional[Dict[str, Any]] = None):
        """Initialize Transformer model.
        
        Args:
            config_dict: Model configuration dictionary
        """
        super().__init__("Transformer", config_dict)
        
        # Default configuration
        self.sequence_length = self.config.get('sequence_length', 30)
        self.d_model = self.config.get('d_model', 64)
        self.nhead = self.config.get('nhead', 4)
        self.num_layers = self.config.get('num_layers', 2)
        self.dropout = self.config.get('dropout', 0.1)
        self.learning_rate = self.config.get('learning_rate', 0.001)
        self.batch_size = self.config.get('batch_size', 32)
        self.epochs = self.config.get('epochs', 100)
        self.early_stopping_patience = self.config.get('early_stopping_patience', 10)
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        
        # Model components
        self.model = None
        self.scaler = MinMaxScaler()
        self.training_losses = []
        self.validation_losses = []
        self.best_model_state = None
        
    def _create_sequences(self, data: np.ndarray) -> Tuple[torch.Tensor, torch.Tensor]:
        """Create sequences for Transformer training.
        
        Args:
            data: Time series data
            
        Returns:
            Tuple of (X, y) tensors
        """
        X, y = [], []
        for i in range(len(data) - self.sequence_length):
            X.append(data[i:i + self.sequence_length])
            y.append(data[i + self.sequence_length])
        
        return torch.FloatTensor(X), torch.FloatTensor(y)
    
    def _create_transformer_model(self) -> nn.Module:
        """Create Transformer model architecture.
        
        Returns:
            Transformer model
        """
        class TimeSeriesTransformer(nn.Module):
            def __init__(self, input_dim, d_model, nhead, num_layers, dropout, sequence_length):
                super().__init__()
                self.d_model = d_model
                self.sequence_length = sequence_length
                
                # Input projection
                self.input_projection = nn.Linear(input_dim, d_model)
                
                # Positional encoding
                self.pos_encoding = self._create_positional_encoding(sequence_length, d_model)
                
                # Transformer encoder
                encoder_layer = nn.TransformerEncoderLayer(
                    d_model=d_model,
                    nhead=nhead,
                    dim_feedforward=d_model * 4,
                    dropout=dropout,
                    batch_first=True
                )
                self.transformer_encoder = nn.TransformerEncoder(encoder_layer, num_layers)
                
                # Output layers
                self.output_projection = nn.Linear(d_model, 1)
                self.dropout = nn.Dropout(dropout)
                
            def _create_positional_encoding(self, seq_len, d_model):
                """Create positional encoding for the sequence."""
                pe = torch.zeros(seq_len, d_model)
                position = torch.arange(0, seq_len, dtype=torch.float).unsqueeze(1)
                
                div_term = torch.exp(torch.arange(0, d_model, 2).float() * 
                                   (-np.log(10000.0) / d_model))
                
                pe[:, 0::2] = torch.sin(position * div_term)
                pe[:, 1::2] = torch.cos(position * div_term)
                
                return pe.unsqueeze(0)
            
            def forward(self, x):
                batch_size = x.size(0)
                
                # Input projection
                x = self.input_projection(x)  # [batch, seq_len, d_model]
                
                # Add positional encoding
                x = x + self.pos_encoding[:, :x.size(1), :].to(x.device)
                
                # Apply dropout
                x = self.dropout(x)
                
                # Transformer encoder
                x = self.transformer_encoder(x)
                
                # Use the last output for prediction
                last_output = x[:, -1, :]  # [batch, d_model]
                
                # Output projection
                output = self.output_projection(last_output)  # [batch, 1]
                
                return output.squeeze(-1)
        
        return TimeSeriesTransformer(
            input_dim=1,
            d_model=self.d_model,
            nhead=self.nhead,
            num_layers=self.num_layers,
            dropout=self.dropout,
            sequence_length=self.sequence_length
        )
    
    def fit(self, data: pd.DataFrame) -> 'TransformerModel':
        """Fit Transformer model to training data.
        
        Args:
            data: Training data with 'ds' and 'y' columns
            
        Returns:
            Self for method chaining
        """
        self.training_data = data.copy()
        y = data['y'].values
        
        # Scale data
        y_scaled = self.scaler.fit_transform(y.reshape(-1, 1)).flatten()
        
        # Create sequences
        X, y_target = self._create_sequences(y_scaled)
        
        # Reshape X for transformer (add feature dimension)
        X = X.unsqueeze(-1)  # [samples, seq_len, 1]
        
        # Split data for validation
        split_idx = int(len(X) * 0.8)
        X_train, X_val = X[:split_idx], X[split_idx:]
        y_train, y_val = y_target[:split_idx], y_target[split_idx:]
        
        # Create data loaders
        train_dataset = TensorDataset(X_train, y_train)
        val_dataset = TensorDataset(X_val, y_val)
        
        train_loader = DataLoader(train_dataset, batch_size=self.batch_size, shuffle=True)
        val_loader = DataLoader(val_dataset, batch_size=self.batch_size, shuffle=False)
        
        # Initialize model
        self.model = self._create_transformer_model().to(self.device)
        
        # Loss and optimizer
        criterion = nn.MSELoss()
        optimizer = optim.AdamW(self.model.parameters(), lr=self.learning_rate, weight_decay=0.01)
        scheduler = optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=self.epochs, eta_min=self.learning_rate * 0.01
        )
        
        # Training loop
        best_val_loss = float('inf')
        patience_counter = 0
        
        for epoch in range(self.epochs):
            # Training phase
            self.model.train()
            train_loss = 0.0
            
            for batch_X, batch_y in train_loader:
                batch_X, batch_y = batch_X.to(self.device), batch_y.to(self.device)
                
                optimizer.zero_grad()
                outputs = self.model(batch_X)
                loss = criterion(outputs, batch_y)
                loss.backward()
                
                # Gradient clipping
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
                
                optimizer.step()
                train_loss += loss.item()
            
            # Validation phase
            self.model.eval()
            val_loss = 0.0
            
            with torch.no_grad():
                for batch_X, batch_y in val_loader:
                    batch_X, batch_y = batch_X.to(self.device), batch_y.to(self.device)
                    outputs = self.model(batch_X)
                    loss = criterion(outputs, batch_y)
                    val_loss += loss.item()
            
            # Calculate average losses
            avg_train_loss = train_loss / len(train_loader)
            avg_val_loss = val_loss / len(val_loader)
            
            self.training_losses.append(avg_train_loss)
            self.validation_losses.append(avg_val_loss)
            
            # Learning rate scheduling
            scheduler.step()
            
            # Early stopping
            if avg_val_loss < best_val_loss:
                best_val_loss = avg_val_loss
                patience_counter = 0
                self.best_model_state = self.model.state_dict().copy()
            else:
                patience_counter += 1
            
            if patience_counter >= self.early_stopping_patience:
                logger.info(f"Early stopping at epoch {epoch + 1}")
                break
            
            if (epoch + 1) % 10 == 0:
                logger.info(f"Epoch {epoch + 1}/{self.epochs}, Train Loss: {avg_train_loss:.6f}, Val Loss: {avg_val_loss:.6f}")
        
        # Load best model
        if self.best_model_state is not None:
            self.model.load_state_dict(self.best_model_state)
        
        self.is_fitted = True
        logger.info("Transformer model fitted successfully")
        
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
        
        self.model.eval()
        
        # Get last sequence from training data
        y_scaled = self.scaler.transform(self.training_data['y'].values.reshape(-1, 1)).flatten()
        last_sequence = y_scaled[-self.sequence_length:]
        
        predictions = []
        
        with torch.no_grad():
            current_sequence = torch.FloatTensor(last_sequence).unsqueeze(0).unsqueeze(-1).to(self.device)
            
            for _ in range(horizon):
                # Predict next value
                pred = self.model(current_sequence).squeeze().cpu().numpy()
                predictions.append(pred)
                
                # Update sequence
                current_sequence = torch.cat([
                    current_sequence[:, 1:, :],
                    torch.FloatTensor([[pred]]).unsqueeze(0).to(self.device)
                ], dim=1)
        
        # Inverse transform predictions
        predictions = np.array(predictions)
        forecast = self.scaler.inverse_transform(predictions.reshape(-1, 1)).flatten()
        
        if confidence_intervals:
            # Simple confidence intervals based on training residuals
            residuals = self.training_losses[-10:] if self.training_losses else [0.1]
            std_error = np.std(residuals)
            
            lower_bound = forecast - 1.96 * std_error
            upper_bound = forecast + 1.96 * std_error
        else:
            lower_bound = None
            upper_bound = None
        
        result = {
            'forecast': forecast,
            'lower_bound': lower_bound,
            'upper_bound': upper_bound
        }
        
        logger.info(f"Transformer predictions generated for {horizon} steps")
        return result
    
    def get_model_info(self) -> Dict[str, Any]:
        """Get model information and parameters.
        
        Returns:
            Dictionary with model information
        """
        if not self.is_fitted:
            return {"status": "not_fitted"}
        
        info = {
            "model_name": self.model_name,
            "sequence_length": self.sequence_length,
            "d_model": self.d_model,
            "nhead": self.nhead,
            "num_layers": self.num_layers,
            "dropout": self.dropout,
            "learning_rate": self.learning_rate,
            "batch_size": self.batch_size,
            "epochs_trained": len(self.training_losses),
            "final_train_loss": self.training_losses[-1] if self.training_losses else None,
            "final_val_loss": self.validation_losses[-1] if self.validation_losses else None,
            "device": str(self.device),
            "training_samples": len(self.training_data)
        }
        
        return info
    
    def plot_training_history(self) -> None:
        """Plot training and validation loss history."""
        if not self.training_losses:
            raise ValueError("No training history available")
        
        plt.figure(figsize=(10, 6))
        plt.plot(self.training_losses, label='Training Loss')
        plt.plot(self.validation_losses, label='Validation Loss')
        plt.xlabel('Epoch')
        plt.ylabel('Loss')
        plt.title('Transformer Training History')
        plt.legend()
        plt.grid(True)
        plt.show()
    
    def get_feature_importance(self) -> Optional[Dict[str, float]]:
        """Get feature importance for Transformer model.
        
        Returns:
            Dictionary with sequence importance or None if not applicable
        """
        if not self.is_fitted:
            return None
        
        try:
            # For Transformer, we can analyze attention patterns
            # This is a simplified version - in practice, you'd extract attention weights
            importance = {}
            
            for i in range(self.sequence_length):
                # Decreasing importance for older lags (simplified)
                importance[f'lag_{i+1}'] = 1.0 / (i + 1)
            
            return importance
            
        except Exception as e:
            logger.warning(f"Could not extract feature importance: {e}")
            return None
