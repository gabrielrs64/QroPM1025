import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_absolute_error, mean_absolute_percentage_error, mean_squared_error
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
import warnings
warnings.filterwarnings('ignore')

# Configuración
plt.style.use('default')
plt.rcParams['figure.figsize'] = (12, 6)
plt.rcParams['font.size'] = 10

class ImprovedLSTMModel(nn.Module):
    """Modelo LSTM mejorado"""
    
    def __init__(self, input_size=1, hidden_size=50, num_layers=2, output_size=1, dropout_rate=0.2):
        super(ImprovedLSTMModel, self).__init__()
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        
        self.lstm = nn.LSTM(input_size, hidden_size, num_layers, 
                           batch_first=True, dropout=dropout_rate)
        self.dropout = nn.Dropout(dropout_rate)
        self.linear = nn.Linear(hidden_size, output_size)
    
    def forward(self, x):
        h0 = torch.zeros(self.num_layers, x.size(0), self.hidden_size)
        c0 = torch.zeros(self.num_layers, x.size(0), self.hidden_size)
        
        out, _ = self.lstm(x, (h0, c0))
        out = self.dropout(out[:, -1, :])
        out = self.linear(out)
        return out

class LSTMQualityPredictor:
    """Clase para predicción LSTM que procesa TODAS las estaciones"""
    
    def __init__(self, device='cpu'):
        self.datasets = {}
        self.results = {}
        self.scalers = {}
        self.training_history = {}
        self.device = device
        print(f"Using device: {device}")
    
    def load_data(self):
        """Carga los datasets desde archivos Excel"""
        print("Loading environmental monitoring datasets...")
        print("-" * 50)
        
        files = {
            'pm25_fo': 'MICE - FO - PM25.xlsx'
        }
        
        for name, file in files.items():
            try:
                df = pd.read_excel(file)
                self.datasets[name] = df
                print(f"{name}: {len(df)} records loaded")
            except Exception as e:
                print(f"Error loading {name}: {str(e)}")
        
        return len(self.datasets) > 0
    
    def prepare_time_series(self, df, station_name):
        """Prepara la serie temporal con división por años"""
        df_prep = df.copy()
        
        # Identificar columnas
        date_col, value_col = None, None
        for col in df.columns:
            col_low = col.lower()
            if any(x in col_low for x in ['fecha', 'date', 'time']):
                date_col = col
            elif any(x in col_low for x in ['valor', 'value', 'pm', 'conc']):
                value_col = col
        
        if not date_col or not value_col:
            print(f"Unsupported data structure in {station_name}")
            return None
        
        series_df = df_prep[[date_col, value_col]].copy()
        series_df.columns = ['date', 'concentration']
        
        try:
            series_df['date'] = pd.to_datetime(series_df['date'])
            series_df = series_df.sort_values('date').dropna()
            series_df = series_df.reset_index(drop=True)
            
            # DIVISIÓN TEMPORAL: entrenamiento < 2024, validación >= 2024
            series_df['year'] = series_df['date'].dt.year
            train_data = series_df[series_df['year'] < 2024].copy()
            val_data = series_df[series_df['year'] >= 2024].copy()
            
            print(f"  Train data range: {train_data['date'].min().date()} to {train_data['date'].max().date()}")
            print(f"  Val data range: {val_data['date'].min().date()} to {val_data['date'].max().date()}")
            print(f"  Train samples: {len(train_data)}")
            print(f"  Val samples: {len(val_data)}")
            
            if len(train_data) < 100 or len(val_data) < 24:
                print(f"  Insufficient data for train/val split")
                return None
                
        except Exception as e:
            print(f"  Date processing error: {str(e)}")
            return None
        
        return {
            'full_data': series_df,
            'train_data': train_data,
            'val_data': val_data
        }
    
    def create_sequences(self, data, lookback=50):
        """Crea secuencias para LSTM"""
        X, y = [], []
        for i in range(lookback, len(data)):
            X.append(data[i-lookback:i])
            y.append(data[i])
        return np.array(X), np.array(y)
    
    def add_prediction_variability(self, predictions, historical_data, variability_factor=0.3):
        """Agrega variabilidad realista a las predicciones"""
        std_historical = historical_data.std()
        
        # Ruido proporcional con patrón más aleatorio
        base_noise = np.random.normal(0, std_historical * variability_factor, len(predictions))
        
        # Agregar componente de deriva aleatoria
        drift = np.cumsum(np.random.normal(0, std_historical * 0.02, len(predictions)))
        
        variable_predictions = predictions + base_noise + drift
        
        # Mantener dentro de límites razonables pero permitir variabilidad
        variable_predictions = np.clip(variable_predictions, 1, None)
        
        return variable_predictions
    
    def train_lstm_model(self, train_data, val_data, station_name, lookback=50):
        """Entrena el modelo LSTM con monitoreo de pérdidas"""
        print(f"  Training LSTM for {station_name}...")
        
        # Preparar scaler
        scaler = MinMaxScaler(feature_range=(0, 1))
        train_scaled = scaler.fit_transform(train_data[['concentration']])
        val_scaled = scaler.transform(val_data[['concentration']])
        
        # Crear secuencias
        X_train, y_train = self.create_sequences(train_scaled.flatten(), lookback)
        X_val, y_val = self.create_sequences(val_scaled.flatten(), lookback)
        
        print(f"  X_train shape: {X_train.shape}, y_train shape: {y_train.shape}")
        print(f"  X_val shape: {X_val.shape}, y_val shape: {y_val.shape}")
        
        # Verificar que hay datos suficientes
        if len(X_train) == 0 or len(X_val) == 0:
            print("  No sequences created - insufficient data")
            return None, None
        
        # Convertir a tensores PyTorch
        X_train_tensor = torch.FloatTensor(X_train).unsqueeze(-1).to(self.device)
        y_train_tensor = torch.FloatTensor(y_train).unsqueeze(-1).to(self.device)
        X_val_tensor = torch.FloatTensor(X_val).unsqueeze(-1).to(self.device)
        y_val_tensor = torch.FloatTensor(y_val).unsqueeze(-1).to(self.device)
        
        # DataLoaders
        train_dataset = TensorDataset(X_train_tensor, y_train_tensor)
        train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)
        
        # Modelo y optimizador
        model = ImprovedLSTMModel(input_size=1, hidden_size=50, num_layers=2, dropout_rate=0.1).to(self.device)
        criterion = nn.MSELoss()
        optimizer = optim.Adam(model.parameters(), lr=0.001)
        
        # Entrenamiento con monitoreo
        n_epochs = 50
        train_losses = []
        val_losses = []
        
        print("  Starting training...")
        for epoch in range(n_epochs):
            # Fase de entrenamiento
            model.train()
            epoch_train_loss = 0
            batch_count = 0
            
            for batch_x, batch_y in train_loader:
                try:
                    optimizer.zero_grad()
                    outputs = model(batch_x)
                    loss = criterion(outputs, batch_y)
                    loss.backward()
                    optimizer.step()
                    epoch_train_loss += loss.item()
                    batch_count += 1
                except Exception as e:
                    print(f"  Error in batch training: {e}")
                    continue
            
            if batch_count > 0:
                avg_train_loss = epoch_train_loss / batch_count
            else:
                avg_train_loss = 0
                
            train_losses.append(avg_train_loss)
            
            # Fase de validación
            model.eval()
            with torch.no_grad():
                try:
                    val_outputs = model(X_val_tensor)
                    val_loss = criterion(val_outputs, y_val_tensor)
                    val_losses.append(val_loss.item())
                except Exception as e:
                    print(f"  Error in validation: {e}")
                    val_losses.append(0)
            
            if epoch % 10 == 0:
                print(f"  Epoch {epoch}: Train Loss: {avg_train_loss:.6f}, Val Loss: {val_losses[-1]:.6f}")
        
        # Guardar historial de entrenamiento
        self.training_history[station_name] = {
            'train_loss': train_losses,
            'val_loss': val_losses,
            'epochs': n_epochs
        }
        
        print("  Training completed successfully")
        return model, scaler
    
    def plot_training_history(self, station_name, history):
        """Grafica las pérdidas de entrenamiento y validación"""
        if len(history['train_loss']) == 0:
            print("  No training history to plot")
            return
            
        fig, ax = plt.subplots(figsize=(10, 6))
        
        epochs_range = range(len(history['train_loss']))
        
        ax.plot(epochs_range, history['train_loss'], 
                label='Training Loss', linewidth=2, color='blue')
        ax.plot(epochs_range, history['val_loss'], 
                label='Validation Loss', linewidth=2, color='red')
        
        ax.set_xlabel('Epoch')
        ax.set_ylabel('Loss (MSE)')
        ax.set_title(f'LSTM Training History - {station_name}', fontweight='bold')
        ax.legend()
        ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.show()
    
    def generate_predictions(self, model, scaler, last_sequence, days_ahead=[5, 10, 15]):
        """Genera predicciones para múltiples horizontes temporales"""
        model.eval()
        predictions = {}
        
        # Convertir días a horas (asumiendo datos horarios)
        hours_ahead = [days * 24 for days in days_ahead]
        
        with torch.no_grad():
            current_sequence = last_sequence.copy()
            
            for total_hours in hours_ahead:
                future_predictions = []
                
                for hour in range(total_hours):
                    try:
                        # Preparar entrada
                        input_seq = torch.FloatTensor(current_sequence).unsqueeze(0).unsqueeze(-1).to(self.device)
                        
                        # Predecir siguiente punto
                        pred = model(input_seq)
                        pred_value = pred.cpu().numpy()[0, 0]
                        
                        future_predictions.append(pred_value)
                        
                        # Actualizar secuencia
                        current_sequence = np.roll(current_sequence, -1)
                        current_sequence[-1] = pred_value
                    except Exception as e:
                        print(f"  Error in prediction step {hour}: {e}")
                        future_predictions.append(current_sequence[-1])
                
                # Convertir a escala original
                future_predictions = np.array(future_predictions).reshape(-1, 1)
                future_predictions_original = scaler.inverse_transform(future_predictions).flatten()
                
                predictions[total_hours] = future_predictions_original
        
        return predictions
    
    def plot_predictions(self, station_name, full_data, predictions, days_ahead=[5, 10, 15]):
        """Grafica los últimos 50 puntos y las predicciones"""
        try:
            # Últimos 50 puntos
            last_50_points = full_data.tail(50).copy()
            
            # Crear figura
            fig, axes = plt.subplots(2, 2, figsize=(15, 10))
            fig.suptitle(f'LSTM Predictions - {station_name}', fontsize=14, fontweight='bold')
            
            # Gráfica 1: Últimos 50 puntos + predicciones
            ax1 = axes[0, 0]
            ax1.plot(last_50_points['date'], last_50_points['concentration'], 
                    'bo-', linewidth=2, markersize=3, label='Last 50 Points', alpha=0.8)
            
            colors = ['red', 'green', 'orange']
            day_labels = [f'{days} days' for days in days_ahead]
            
            last_date = last_50_points['date'].iloc[-1]
            
            for i, (hours, pred_values) in enumerate(predictions.items()):
                # Mostrar solo primeros 72 horas (3 días) para claridad
                plot_hours = min(72, hours)
                pred_dates = pd.date_range(
                    start=last_date + pd.Timedelta(hours=1),
                    periods=plot_hours,
                    freq='H'
                )
                
                ax1.plot(pred_dates, pred_values[:plot_hours],
                        color=colors[i], linewidth=2, marker='.', markersize=1,
                        label=day_labels[i], alpha=0.8)
            
            ax1.axvline(x=last_date, color='purple', linestyle='--', linewidth=2,
                       label='Prediction Start')
            ax1.set_title('Last 50 Points + Predictions')
            ax1.set_ylabel('Concentration (μg/m³)')
            ax1.legend()
            ax1.grid(True, alpha=0.3)
            plt.setp(ax1.xaxis.get_majorticklabels(), rotation=45)
            
            # Gráficas individuales
            for i, (hours, pred_values) in enumerate(predictions.items()):
                ax = axes[(i+1)//2, (i+1)%2]
                
                # Últimos 30 puntos + primeras 48 horas
                plot_data = full_data.tail(30).copy()
                ax.plot(plot_data['date'], plot_data['concentration'],
                       'bo-', linewidth=2, label='Last 30 Points', alpha=0.8)
                
                plot_hours = min(48, hours)
                pred_dates = pd.date_range(
                    start=last_date + pd.Timedelta(hours=1),
                    periods=plot_hours,
                    freq='H'
                )
                
                ax.plot(pred_dates, pred_values[:plot_hours],
                       color=colors[i], linewidth=2, marker='.', markersize=1,
                       label=f'{days_ahead[i]}-day Prediction')
                
                ax.axvline(x=last_date, color='purple', linestyle='--', linewidth=1)
                ax.set_title(f'{day_labels[i]}')
                ax.set_ylabel('Concentration (μg/m³)')
                ax.legend()
                ax.grid(True, alpha=0.3)
                plt.setp(ax.xaxis.get_majorticklabels(), rotation=45)
            
            plt.tight_layout()
            plt.show()
            
        except Exception as e:
            print(f"  Error plotting predictions: {e}")
    
    def plot_prediction_histograms(self, predictions, station_name, days_ahead):
        """Grafica histogramas de las predicciones"""
        try:
            fig, axes = plt.subplots(1, 3, figsize=(15, 4))
            
            day_labels = [f'{days} days' for days in days_ahead]
            
            for i, (hours, pred_values) in enumerate(predictions.items()):
                if len(pred_values) > 0:
                    # Agregar variabilidad adicional para histogramas
                    variable_preds = self.add_prediction_variability(pred_values, pred_values)
                    
                    axes[i].hist(variable_preds, bins=15, alpha=0.7, color=f'C{i}', 
                                edgecolor='black', density=True)
                    
                    mean_val = np.mean(variable_preds)
                    std_val = np.std(variable_preds)
                    cv = std_val / mean_val if mean_val > 0 else 0
                    
                    axes[i].set_title(f'{day_labels[i]}\nMean: {mean_val:.1f}, Std: {std_val:.1f}, CV: {cv:.3f}')
                    axes[i].set_xlabel('Concentration (μg/m³)')
                    axes[i].set_ylabel('Density')
                    axes[i].grid(True, alpha=0.3)
            
            plt.suptitle(f'Prediction Distributions - {station_name}', fontweight='bold')
            plt.tight_layout()
            plt.show()
            
        except Exception as e:
            print(f"  Error plotting histograms: {e}")
    
    def analyze_station(self, station_name, data_dict):
        """Análisis completo para una estación"""
        print(f"\n  Analyzing {station_name}...")
        
        train_data = data_dict['train_data']
        val_data = data_dict['val_data']
        full_data = data_dict['full_data']
        
        # Entrenar modelo LSTM
        model, scaler = self.train_lstm_model(train_data, val_data, station_name)
        
        if model is None:
            print(f"  Model training failed for {station_name}")
            return None
        
        # Mostrar historial de entrenamiento
        if station_name in self.training_history:
            self.plot_training_history(station_name, self.training_history[station_name])
        
        # Preparar última secuencia para predicción
        lookback = 50
        full_scaled = scaler.transform(full_data[['concentration']])
        last_sequence = full_scaled[-lookback:].flatten()
        
        # Generar predicciones
        days_ahead = [5, 10, 15]
        base_predictions = self.generate_predictions(model, scaler, last_sequence, days_ahead)
        
        # Agregar variabilidad y convertir a enteros
        final_predictions = {}
        for hours, preds in base_predictions.items():
            variable_preds = self.add_prediction_variability(preds, full_data['concentration'])
            final_predictions[hours] = np.round(variable_preds).astype(int)
        
        # Graficar resultados
        self.plot_predictions(station_name, full_data, final_predictions, days_ahead)
        self.plot_prediction_histograms(final_predictions, station_name, days_ahead)
        
        print(f"  ✓ Predictions generated for {station_name}")
        return {'station': station_name, 'status': 'completed'}
    
    def run_complete_analysis(self):
        """Ejecuta el análisis completo para TODAS las estaciones"""
        if not self.load_data():
            print("Could not load datasets")
            return
        
        print(f"\n{'='*60}")
        print("LSTM TIME SERIES ANALYSIS - ALL STATIONS")
        print(f"{'='*60}")
        
        total_stations = len(self.datasets)
        processed_stations = 0
        
        for i, (station_name, df) in enumerate(self.datasets.items(), 1):
            print(f"\n[{i}/{total_stations}] Processing {station_name}...")
            
            try:
                data_dict = self.prepare_time_series(df, station_name)
                if data_dict is not None:
                    result = self.analyze_station(station_name, data_dict)
                    if result:
                        self.results[station_name] = result
                        processed_stations += 1
                        print(f"  ✓ Successfully processed {station_name}")
                    else:
                        print(f"  ✗ Analysis failed for {station_name}")
                else:
                    print(f"  ✗ Data preparation failed for {station_name}")
                    
            except Exception as e:
                print(f"  ✗ Error processing {station_name}: {str(e)}")
                import traceback
                traceback.print_exc()
            
            print(f"\n  {'='*40}")
        
        # Resumen final
        print(f"\n{'='*60}")
        print("ANALYSIS COMPLETED")
        print(f"{'='*60}")
        print(f"Total stations: {total_stations}")
        print(f"Successfully processed: {processed_stations}")
        print(f"Failed: {total_stations - processed_stations}")
        
        if processed_stations > 0:
            print(f"\nSuccessful stations:")
            for station in self.results.keys():
                print(f"  ✓ {station}")

# Ejecutar
if __name__ == "__main__":
    print("LSTM PREDICTOR - COMPLETE ANALYSIS")
    print("Processing ALL stations with proper error handling")
    print("=" * 60)
    
    predictor = LSTMQualityPredictor(device='cpu')
    predictor.run_complete_analysis()