import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from statsmodels.graphics.tsaplots import plot_acf, plot_pacf
from statsmodels.tsa.stattools import adfuller
from statsmodels.tsa.arima.model import ARIMA
from sklearn.metrics import mean_absolute_error, mean_absolute_percentage_error, mean_squared_error
import warnings
warnings.filterwarnings('ignore')

plt.style.use('default')
plt.rcParams['figure.figsize'] = (12, 6)
plt.rcParams['font.size'] = 11
plt.rcParams['axes.grid'] = True
plt.rcParams['grid.alpha'] = 0.3

class AirQualityPredictor:
    
    def __init__(self):
        self.datasets = {}
        self.results = {}
        self.training_history = {}
        
    def load_data(self):
        print("Loading environmental monitoring datasets...")
        print("-" * 50)
        
        files = {
            'PM25_cp': 'MICE - CP - PM25.xlsx',
            'PM25_fo': 'MICE - FO - PM25.xlsx',
        }
        
        for name, file in files.items():
            try:
                df = pd.read_excel(file)
                self.datasets[name] = df
                print(f"{name}: {len(df)} records loaded")
            except Exception as e:
                print(f"Error loading {name}: {str(e)}")
        
        print(f"\nTotal datasets processed: {len(self.datasets)}")
        return len(self.datasets) > 0
    
    def prepare_time_series(self, df, station_name):
        df_prep = df.copy()
        
        date_col = None
        value_col = None
        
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
            
            # VERIFICAR FRECUENCIA DE DATOS
            time_diff = series_df['date'].diff().dropna()
            hourly_data = time_diff.mean() <= pd.Timedelta(hours=2)  # Datos horarios o más frecuentes
            
            if hourly_data:
                print(f"{station_name}: Datos horarios detectados")
                # Para datos horarios, usar división por fecha
                series_df['year'] = series_df['date'].dt.year
                train_data = series_df[series_df['year'] < 2024].copy()
                val_data = series_df[series_df['year'] >= 2024].copy()
            else:
                print(f"{station_name}: Datos diarios detectados")
                # Para datos diarios, misma lógica pero con días
                series_df['year'] = series_df['date'].dt.year
                train_data = series_df[series_df['year'] < 2024].copy()
                val_data = series_df[series_df['year'] >= 2024].copy()
            
            if len(train_data) < 100 or len(val_data) < 24:  # Mínimo 1 día de validación para datos horarios
                print(f"Insufficient data for train/val split in {station_name}")
                return None
                
        except Exception as e:
            print(f"Date processing error: {str(e)}")
            return None
        
        return {
            'full_data': series_df,
            'train_data': train_data,
            'val_data': val_data,
            'hourly_data': hourly_data
        }
    
    def add_variability(self, predictions, historical_data, variability_factor=0.4):
        """Agrega variabilidad realista a las predicciones horarias"""
        std_historical = historical_data.std()
        mean_historical = historical_data.mean()
        
        # Para datos horarios, agregar variabilidad que capture patrones diarios
        if len(predictions) > 24:
            # Crear patrón diario de variabilidad
            daily_pattern = np.sin(2 * np.pi * np.arange(len(predictions)) / 24) * 0.5
            
            # Ruido base + patrón diario
            base_noise = np.random.normal(0, std_historical * variability_factor, len(predictions))
            patterned_noise = base_noise * (1 + daily_pattern)
            
            noisy_predictions = predictions + patterned_noise
        else:
            # Para pocos puntos, ruido simple
            noise = np.random.normal(0, std_historical * variability_factor, len(predictions))
            noisy_predictions = predictions + noise
        
        # Mantener dentro de límites razonables
        lower_bound = max(1, mean_historical - 3 * std_historical)
        upper_bound = mean_historical + 3 * std_historical
        
        noisy_predictions = np.clip(noisy_predictions, lower_bound, upper_bound)
        
        return noisy_predictions
    
    def train_arima_with_validation(self, train_data, val_data, station_name, hourly_data):
        """Entrena ARIMA con validación para datos horarios"""
        print(f"\nTraining ARIMA for {station_name}...")
        
        # Usar datos horarios directamente (no transformar a diarios)
        train_series = train_data['concentration']
        val_series = val_data['concentration']
        
        # Test de estacionariedad
        adf_result = adfuller(train_series.dropna())
        print(f"ADF p-value: {adf_result[1]:.4f}")
        
        best_order = None
        best_aic = np.inf
        best_model = None
        training_losses = []
        validation_losses = []
        
        # Órdenes ARIMA optimizadas para datos horarios
        if hourly_data:
            orders_to_try = [
                (24, 1, 24),  # Capturar patrones diarios (24 horas)
                (12, 1, 12),  # Patrón semi-diario
                (6, 1, 6),    # Patrón cada 6 horas
                (3, 1, 3),    # Patrón cada 3 horas
                (1, 1, 1), (2, 1, 2)
            ]
        else:
            orders_to_try = [
                (7, 1, 7),    # Capturar patrones semanales
                (3, 1, 3),    # Patrón cada 3 días
                (1, 1, 1), (2, 1, 2), (1, 1, 0), (0, 1, 1)
            ]
        
        for order in orders_to_try:
            try:
                model = ARIMA(train_series, order=order)
                fitted_model = model.fit()
                
                # Predecir misma longitud que val_series
                val_predictions = fitted_model.forecast(steps=len(val_series))
                
                train_loss = fitted_model.mse
                val_loss = mean_squared_error(val_series, val_predictions)
                
                training_losses.append(train_loss)
                validation_losses.append(val_loss)
                
                if fitted_model.aic < best_aic:
                    best_aic = fitted_model.aic
                    best_order = order
                    best_model = fitted_model
                    
                print(f"ARIMA{order} - AIC: {fitted_model.aic:.2f}, Val Loss: {val_loss:.2f}")
                
            except Exception as e:
                print(f"ARIMA{order} failed: {str(e)}")
                continue
        
        if best_model is None:
            print("No suitable ARIMA model found")
            return None
        
        self.training_history[station_name] = {
            'training_loss': training_losses,
            'validation_loss': validation_losses,
            'orders_tried': orders_to_try
        }
        
        return {
            'model': best_model,
            'order': best_order,
            'aic': best_aic,
            'p_value': adf_result[1]
        }
    
    def plot_training_history(self, station_name, history):
        """Grafica las pérdidas de entrenamiento y validación"""
        if len(history['training_loss']) == 0:
            return
            
        fig, ax = plt.subplots(figsize=(12, 6))
        
        orders_str = [f"ARIMA{order}" for order in history['orders_tried'][:len(history['training_loss'])]]
        
        x_pos = np.arange(len(orders_str))
        width = 0.35
        
        ax.bar(x_pos - width/2, history['training_loss'], width, 
               label='Training Loss (MSE)', alpha=0.7, color='blue')
        ax.bar(x_pos + width/2, history['validation_loss'], width, 
               label='Validation Loss (MSE)', alpha=0.7, color='red')
        
        ax.set_xlabel('ARIMA Orders')
        ax.set_ylabel('Mean Squared Error')
        ax.set_title(f'Model Selection - Training vs Validation Loss\n{station_name}', 
                    fontweight='bold')
        ax.set_xticks(x_pos)
        ax.set_xticklabels(orders_str, rotation=45, ha='right')
        ax.legend()
        ax.grid(True, alpha=0.3)
        
        # Añadir valores en las barras
        for i, v in enumerate(history['training_loss']):
            ax.text(i - width/2, v + max(history['training_loss'])*0.01, f'{v:.1f}', 
                   ha='center', va='bottom', fontsize=8)
        
        for i, v in enumerate(history['validation_loss']):
            ax.text(i + width/2, v + max(history['validation_loss'])*0.01, f'{v:.1f}', 
                   ha='center', va='bottom', fontsize=8)
        
        plt.tight_layout()
        plt.show()
    
    def generate_hourly_predictions(self, model, last_timestamp, hours_ahead=[120, 240, 360]):
        """Genera predicciones horarias para 5, 10, 15 días (120, 240, 360 horas)"""
        predictions = {}
        
        for total_hours in hours_ahead:
            # Generar predicción base
            base_prediction = model.forecast(steps=total_hours)
            
            # Agregar variabilidad (se agregará después con los datos históricos)
            predictions[total_hours] = base_prediction
        
        return predictions
    
    def plot_hourly_predictions(self, station_name, full_data, predictions, 
                               model_info, hours_ahead=[120, 240, 360]):
        """Grafica los últimos 50 puntos horarios y las predicciones"""
        
        # ÚLTIMOS 50 PUNTOS HORARIOS
        last_50_points = full_data.tail(50).copy()
        
        # Crear figura principal
        fig, axes = plt.subplots(2, 2, figsize=(16, 12))
        fig.suptitle(f'Hourly ARIMA Predictions - {station_name}\n'
                    f'Best Model: ARIMA{model_info["order"]} | '
                    f'ADF p-value: {model_info["p_value"]:.4f}', 
                    fontsize=14, fontweight='bold')
        
        # Gráfica 1: Últimos 50 puntos + todas las predicciones
        ax1 = axes[0, 0]
        
        # Plot últimos 50 puntos
        ax1.plot(last_50_points['date'], last_50_points['concentration'], 
                'bo-', linewidth=2, markersize=4, label='Last 50 Hours')
        
        colors = ['red', 'green', 'orange']
        day_labels = ['5 days (120h)', '10 days (240h)', '15 days (360h)']
        
        last_date = last_50_points['date'].iloc[-1]
        
        for i, (hours, pred_values) in enumerate(predictions.items()):
            # Generar fechas horarias para las predicciones
            pred_dates = pd.date_range(
                start=last_date + pd.Timedelta(hours=1),
                periods=hours,
                freq='H'
            )
            
            # Tomar solo los primeros 120 puntos para mejor visualización
            plot_hours = min(120, hours)  # Mostrar máximo 5 días en el plot detallado
            ax1.plot(pred_dates[:plot_hours], pred_values[:plot_hours],
                    color=colors[i], linewidth=2, marker='o', markersize=2,
                    label=day_labels[i])
        
        ax1.axvline(x=last_date, color='purple', linestyle='--', linewidth=2,
                   label='Prediction Start')
        ax1.set_title('Last 50 Hours + Multi-day Predictions')
        ax1.set_ylabel('Concentration (μg/m³)')
        ax1.legend()
        ax1.grid(True, alpha=0.3)
        plt.setp(ax1.xaxis.get_majorticklabels(), rotation=45)
        
        # Gráficas individuales para cada horizonte
        for i, (hours, pred_values) in enumerate(predictions.items()):
            ax = axes[(i+1)//2, (i+1)%2]
            
            # Últimos 50 puntos + primeras 72 horas de predicción
            ax.plot(last_50_points['date'], last_50_points['concentration'],
                   'bo-', linewidth=2, label='Last 50 Hours')
            
            pred_dates = pd.date_range(
                start=last_date + pd.Timedelta(hours=1),
                periods=min(72, hours),  # Mostrar 3 días de predicción
                freq='H'
            )
            
            ax.plot(pred_dates, pred_values[:len(pred_dates)],
                   color=colors[i], linewidth=2, marker='o', markersize=2,
                   label=f'First 3 days of {day_labels[i]}')
            
            ax.axvline(x=last_date, color='purple', linestyle='--', linewidth=2)
            ax.set_title(f'{day_labels[i]} Prediction')
            ax.set_ylabel('Concentration (μg/m³)')
            ax.legend()
            ax.grid(True, alpha=0.3)
            plt.setp(ax.xaxis.get_majorticklabels(), rotation=45)
        
        plt.tight_layout()
        plt.show()
        
        # Histograma de variabilidad
        self.plot_hourly_histograms(predictions, station_name)
    
    def plot_hourly_histograms(self, predictions, station_name):
        """Grafica histogramas de las predicciones horarias"""
        fig, axes = plt.subplots(1, 3, figsize=(18, 5))
        
        day_labels = ['5 days (120h)', '10 days (240h)', '15 days (360h)']
        
        for i, (hours, pred_values) in enumerate(predictions.items()):
            axes[i].hist(pred_values, bins=20, alpha=0.7, color=f'C{i}', 
                        edgecolor='black', density=True)
            
            # Calcular estadísticas
            mean_val = np.mean(pred_values)
            std_val = np.std(pred_values)
            cv = std_val / mean_val if mean_val > 0 else 0  # Coeficiente de variación
            
            axes[i].set_title(f'{day_labels[i]}\n'
                            f'Mean: {mean_val:.1f} | Std: {std_val:.1f} | CV: {cv:.2f}')
            axes[i].set_xlabel('Concentration (μg/m³)')
            axes[i].set_ylabel('Density')
            axes[i].grid(True, alpha=0.3)
            
            # Añadir línea de media
            axes[i].axvline(mean_val, color='red', linestyle='--', 
                           label=f'Mean: {mean_val:.1f}')
            axes[i].legend()
        
        plt.suptitle(f'Prediction Distribution Analysis - {station_name}', 
                    fontweight='bold', fontsize=14)
        plt.tight_layout()
        plt.show()
    
    def analyze_station(self, station_name, data_dict):
        """Análisis completo para una estación"""
        print(f"\n{'='*60}")
        print(f"ANALYZING: {station_name}")
        print(f"{'='*60}")
        
        train_data = data_dict['train_data']
        val_data = data_dict['val_data']
        full_data = data_dict['full_data']
        hourly_data = data_dict['hourly_data']
        
        data_freq = "Hourly" if hourly_data else "Daily"
        print(f"Data frequency: {data_freq}")
        print(f"Training period: {train_data['date'].min().date()} - {train_data['date'].max().date()}")
        print(f"Validation period: {val_data['date'].min().date()} - {val_data['date'].max().date()}")
        print(f"Training samples: {len(train_data)}")
        print(f"Validation samples: {len(val_data)}")
        
        # Entrenar modelo
        model_result = self.train_arima_with_validation(train_data, val_data, station_name, hourly_data)
        if model_result is None:
            return None
        
        # Mostrar historial de entrenamiento
        if station_name in self.training_history:
            self.plot_training_history(station_name, self.training_history[station_name])
        
        # Generar predicciones horarias (5, 10, 15 días = 120, 240, 360 horas)
        hours_ahead = [120, 240, 360]  # 5, 10, 15 días en horas
        base_predictions = self.generate_hourly_predictions(
            model_result['model'], 
            full_data['date'].iloc[-1],
            hours_ahead
        )
        
        # Agregar variabilidad a las predicciones
        final_predictions = {}
        for hours, preds in base_predictions.items():
            variable_preds = self.add_variability(preds, full_data['concentration'])
            # Convertir a enteros
            final_predictions[hours] = np.round(variable_preds).astype(int)
        
        # Graficar resultados
        self.plot_hourly_predictions(
            station_name, full_data, final_predictions, model_result, hours_ahead
        )
        
        # Métricas de validación
        val_predictions = model_result['model'].forecast(steps=len(val_data))
        val_metrics = {
            'RMSE': np.sqrt(mean_squared_error(val_data['concentration'], val_predictions)),
            'MAE': mean_absolute_error(val_data['concentration'], val_predictions),
            'MAPE': mean_absolute_percentage_error(val_data['concentration'], val_predictions)
        }
        
        print(f"\nVALIDATION METRICS:")
        print(f"RMSE: {val_metrics['RMSE']:.2f}")
        print(f"MAE: {val_metrics['MAE']:.2f}")
        print(f"MAPE: {val_metrics['MAPE']:.1%}")
        print(f"ADF p-value: {model_result['p_value']:.4f}")
        print(f"Best model: ARIMA{model_result['order']}")
        
        return {
            'station': station_name,
            'model': model_result,
            'predictions': final_predictions,
            'metrics': val_metrics,
            'hourly_data': hourly_data
        }
    
    def run_analysis(self):
        """Ejecuta el análisis completo"""
        if not self.load_data():
            print("Could not load datasets")
            return
        
        print(f"\n{'='*60}")
        print("HOURLY TIME SERIES ANALYSIS")
        print("Training: < 2024 | Validation: >= 2024")
        print("Predictions: 5, 10, 15 days (120, 240, 360 hours)")
        print(f"{'='*60}")
        
        for station_name, df in self.datasets.items():
            try:
                data_dict = self.prepare_time_series(df, station_name)
                if data_dict is not None:
                    result = self.analyze_station(station_name, data_dict)
                    if result:
                        self.results[station_name] = result
                print("\n" + "="*60 + "\n")
            except Exception as e:
                print(f"Error processing {station_name}: {str(e)}")
                continue

if __name__ == "__main__":
    print("HOURLY ARIMA PREDICTOR - AIR QUALITY")
    print("Last 50 hours + Multi-day predictions with natural variability")
    print("=" * 60)
    
    predictor = AirQualityPredictor()
    predictor.run_analysis()