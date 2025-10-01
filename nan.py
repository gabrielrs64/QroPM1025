# Cargamos las librerías
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
import warnings
warnings.filterwarnings('ignore')

# Función de detección de outliers (mantener igual)
def detectar_outliers(serie, umbral=3):
    z_scores = np.abs(stats.zscore(serie.dropna()))
    return z_scores > umbral

def detectar_valores_repetidos(serie, max_repe=5):
    """
    Detecta runs de valores constantes repetidos más de 'max_repe' veces.
    """
    # Identificar cambios en la serie
    cambios = serie != serie.shift(1)
    grupos = cambios.cumsum()
    
    # Calcular longitud de cada grupo
    longitud_grupos = serie.groupby(grupos).transform('size')
    
    # Máscara para valores repetidos más de max_repe veces
    mask_repetidos = (longitud_grupos > max_repe) & (~serie.isna())
    
    return mask_repetidos

# FUNCIONES MEJORADAS PARA DETECTAR ESCALADAS

def detectar_escaladas_simples(serie, ventana=6, umbral_cambio=15, max_variacion=3):
    """
    Detecta escaladas constantes basándose en cambios abruptos sostenidos.
    """
    if len(serie) < ventana * 2:
        return pd.Series(False, index=serie.index)
    
    mascara_escaladas = pd.Series(False, index=serie.index)
    
    for i in range(ventana, len(serie) - ventana + 1):
        # Ventana anterior y posterior
        ventana_anterior = serie.iloc[i-ventana:i]
        ventana_posterior = serie.iloc[i:i+ventana]
        
        # Verificar que ambas ventanas tengan suficientes datos no NaN
        if ventana_anterior.isna().sum() > ventana * 0.5 or ventana_posterior.isna().sum() > ventana * 0.5:
            continue
        
        # Calcular cambio medio
        cambio = ventana_posterior.mean() - ventana_anterior.mean()
        
        # Verificar si es un cambio abrupto y sostenido
        if abs(cambio) >= umbral_cambio:
            # Verificar estabilidad en ambas ventanas
            std_anterior = ventana_anterior.std()
            std_posterior = ventana_posterior.std()
            
            # Ambas ventanas deben ser relativamente estables
            if std_anterior <= max_variacion and std_posterior <= max_variacion:
                # Marcar la ventana posterior como escalada
                mascara_escaladas.iloc[i:i+ventana] = True
    
    return mascara_escaladas

def detectar_escaladas_por_diferencias(serie, umbral_diferencia=8, min_consecutivos=4):
    """
    Detecta escaladas basándose en diferencias consecutivas constantes.
    """
    diferencias = serie.diff()
    mascara = pd.Series(False, index=serie.index)
    
    # Encontrar secuencias de diferencias constantes
    for i in range(1, len(diferencias) - min_consecutivos + 1):
        ventana_dif = diferencias.iloc[i:i+min_consecutivos]
        
        # Saltar si hay NaN
        if ventana_dif.isna().any():
            continue
            
        # Verificar si todas las diferencias son similares y significativas
        mean_diff = ventana_dif.mean()
        std_diff = ventana_dif.std()
        
        if (abs(mean_diff) >= umbral_diferencia and
            std_diff < abs(mean_diff) * 0.5):  # Baja variación relativa
            
            mascara.iloc[i:i+min_consecutivos] = True
    
    return mascara

def detectar_tendencia_mejorada(serie, window=10, slope_threshold=0.4, consistency_threshold=0.6):
    """
    Versión mejorada con parámetros más sensibles para PM.
    """
    n = len(serie)
    if n < window:
        return pd.Series(False, index=serie.index)

    sospechosos = pd.Series(False, index=serie.index)
    
    for start in range(0, n - window + 1):
        ventana = serie.iloc[start:start + window]
        
        # Saltar si hay demasiados NaN
        if ventana.isna().sum() > window * 0.4:
            continue
            
        # Interpolar NaN dentro de la ventana
        ventana_clean = ventana.interpolate()
        
        if len(ventana_clean) < 3:
            continue
            
        # Calcular pendiente
        x = np.arange(len(ventana_clean))
        try:
            slope, intercept = np.polyfit(x, ventana_clean.values, 1)
        except:
            continue
            
        # Calcular consistencia de la tendencia
        diffs = np.diff(ventana_clean)
        if len(diffs) == 0:
            continue
            
        if slope > 0:
            consistent_count = np.sum(diffs > 0)
        else:
            consistent_count = np.sum(diffs < 0)
            
        consistency = consistent_count / len(diffs)
        
        # Criterio más sensible para PM
        if (abs(slope) >= slope_threshold and consistency >= consistency_threshold):
            sospechosos.iloc[start:start + window] = True
    
    return sospechosos

# FUNCIÓN PRINCIPAL MEJORADA
def identificar_valores_problematicos_mejorada(serie, umbral_outlier=3, max_repe=5, 
                                             trend_window=10, trend_slope=0.4, trend_consistency=0.6):
    """
    Identifica valores problemáticos con detección MEJORADA de escaladas.
    """
    print(f"Procesando serie con {len(serie)} valores...")
    
    # 1. Outliers (mantener igual)
    outliers_mask = detectar_outliers(serie, umbral=umbral_outlier)
    print(f"Outliers detectados: {outliers_mask.sum()}")
    
    # 2. Valores repetidos (mantener igual)
    repetidos_mask = detectar_valores_repetidos(serie, max_repe=max_repe)
    print(f"Valores repetidos detectados: {repetidos_mask.sum()}")
    
    # 3. DETECCIÓN MEJORADA DE ESCALADAS (combinar múltiples métodos)
    print("Detectando escaladas con múltiples métodos...")
    
    # Método 1: Tendencia mejorada
    tendencias_mask1 = detectar_tendencia_mejorada(serie, window=trend_window,
                                                 slope_threshold=trend_slope,
                                                 consistency_threshold=trend_consistency)
    print(f"Escaladas método 1: {tendencias_mask1.sum()}")
    
    # Método 2: Detección simple por ventanas
    tendencias_mask2 = detectar_escaladas_simples(serie, ventana=8, umbral_cambio=12, max_variacion=4)
    print(f"Escaladas método 2: {tendencias_mask2.sum()}")
    
    # Método 3: Por diferencias consecutivas
    tendencias_mask3 = detectar_escaladas_por_diferencias(serie, umbral_diferencia=10, min_consecutivos=3)
    print(f"Escaladas método 3: {tendencias_mask3.sum()}")
    
    # Combinar todas las máscaras de escaladas
    tendencias_mask_combined = tendencias_mask1 | tendencias_mask2 | tendencias_mask3
    print(f"Escaladas totales detectadas: {tendencias_mask_combined.sum()}")
    
    # Combinar todas las máscaras (outliers + repetidos + escaladas)
    mascara_total = outliers_mask | repetidos_mask | tendencias_mask_combined
    
    # Crear serie limpia
    serie_limpia = serie.copy()
    serie_limpia[mascara_total] = np.nan
    
    # Estadísticas detalladas
    estadisticas = {
        'total_valores': len(serie),
        'valores_originales': serie.count(),
        'outliers_detectados': outliers_mask.sum(),
        'repetidos_detectados': repetidos_mask.sum(),
        'escaladas_detectadas': tendencias_mask_combined.sum(),
        'total_problematicos': mascara_total.sum(),
        'valores_finales': serie_limpia.count(),
        'porcentaje_eliminado': (mascara_total.sum() / len(serie)) * 100
    }
    
    return serie_limpia, estadisticas, mascara_total

# Función de procesamiento MEJORADA
def procesar_archivo(nombre_archivo, columna='PM25'):
    try:
        # Cargar datos desde Excel
        df = pd.read_excel(nombre_archivo)
        print(f"\n{'='*50}")
        print(f"Procesando: {nombre_archivo}")
        print(f"{'='*50}")
        
        # Buscar columna adecuada
        if columna in df.columns:
            serie = df[columna]
        else:
            # Buscar cualquier columna que contenga PM
            pm_columns = [col for col in df.columns if 'PM' in col.upper()]
            if pm_columns:
                serie = df[pm_columns[0]]
                columna = pm_columns[0]
                print(f"Usando columna: {columna}")
            else:
                # Usar primera columna numérica
                numeric_cols = df.select_dtypes(include=[np.number]).columns
                if len(numeric_cols) > 0:
                    serie = df[numeric_cols[0]]
                    columna = numeric_cols[0]
                    print(f"Usando columna numérica: {columna}")
                else:
                    raise ValueError("No se encontraron columnas numéricas")
        
        # Estadísticas iniciales
        print(f"Valores totales: {len(serie)}")
        print(f"Valores faltantes iniciales: {serie.isna().sum()}")
        print(f"Valores cero: {(serie == 0).sum()}")
        print(f"Rango de valores: [{serie.min():.2f}, {serie.max():.2f}]")
        print(f"Media: {serie.mean():.2f}, Desviación: {serie.std():.2f}")
        
        # AJUSTAR PARÁMETROS SEGÚN EL TIPO DE DATOS
        if 'PM10' in columna.upper():
            # Parámetros para PM10 (valores generalmente más altos)
            trend_window = 12
            trend_slope = 0.8
            umbral_escalada = 20
        else:
            # Parámetros para PM2.5 (valores generalmente más bajos)
            trend_window = 10
            trend_slope = 0.4
            umbral_escalada = 12
        
        # Identificar valores problemáticos con la función MEJORADA
        serie_limpia, estadisticas, mascara_problematicos = identificar_valores_problematicos_mejorada(
            serie, 
            umbral_outlier=3,
            max_repe=5,
            trend_window=trend_window,
            trend_slope=trend_slope,
            trend_consistency=0.6
        )
        
        # Mostrar estadísticas detalladas
        print(f"\n--- ESTADÍSTICAS DE DETECCIÓN MEJORADA ---")
        print(f"Outliers detectados: {estadisticas['outliers_detectados']}")
        print(f"Valores repetidos detectados: {estadisticas['repetidos_detectados']}")
        print(f"Escaladas detectadas: {estadisticas['escaladas_detectadas']}")
        print(f"Total valores problemáticos: {estadisticas['total_problematicos']}")
        print(f"Porcentaje eliminado: {estadisticas['porcentaje_eliminado']:.2f}%")
        print(f"Valores finales válidos: {estadisticas['valores_finales']}")
        print(f"Porcentaje conservado: {100 - estadisticas['porcentaje_eliminado']:.2f}%")
        
        # Crear DataFrame limpio
        df_limpio = df.copy()
        df_limpio[columna] = serie_limpia
        
        # Guardar resultados
        nombre_salida = nombre_archivo.replace('.xlsx', '_limpio.xlsx')
        df_limpio.to_excel(nombre_salida, index=False)
        print(f"\nArchivo guardado: {nombre_salida}")
        
        return {
            'df_original': df,
            'df_limpio': df_limpio,
            'serie_original': serie,
            'serie_limpia': serie_limpia,
            'estadisticas': estadisticas,
            'mascara_problematicos': mascara_problematicos,
            'archivo_salida': nombre_salida
        }
        
    except Exception as e:
        print(f"Error procesando {nombre_archivo}: {e}")
        import traceback
        traceback.print_exc()
        return None

# Procesar todos los archivos
def procesar_todos_archivos():
    archivos = [
        "C - PM25.xlsx",
        "CP - PM25.xlsx", 
        "CP - PM10.xlsx",
        "EG - PM25.xlsx",
        "FO - PM25.xlsx",
        "SJ - PM25.xlsx"
    ]
    
    resultados = {}
    
    for archivo in archivos:
        # Determinar tipo de columna
        if 'PM10' in archivo:
            columna = 'PM10'
        else:
            columna = 'PM25'
            
        resultado = procesar_archivo(archivo, columna)
        
        if resultado:
            resultados[archivo] = resultado
            
    return resultados

# Visualización de resultados MEJORADA
def visualizar_resultados(resultados):
    for archivo, datos in resultados.items():
        fig, axes = plt.subplots(2, 2, figsize=(16, 12))
        fig.suptitle(f'Detección MEJORADA de Valores Problemáticos: {archivo}', fontsize=16)
        
        # Serie temporal antes/después
        axes[0, 0].plot(datos['serie_original'].index, datos['serie_original'].values, 
                       'b-', alpha=0.7, label='Original', linewidth=1)
        axes[0, 0].plot(datos['serie_limpia'].index, datos['serie_limpia'].values, 
                       'go', alpha=0.6, label='Válidos', markersize=3, markeredgewidth=0)
        
        # Marcar valores eliminados
        problematicos_idx = datos['serie_original'].index[datos['mascara_problematicos']]
        axes[0, 0].scatter(problematicos_idx, datos['serie_original'].loc[problematicos_idx], 
                         color='red', s=20, label='Eliminados', alpha=0.8, marker='x')
        
        axes[0, 0].set_title('Serie Temporal - Valores Eliminados (X) vs Válidos (○)')
        axes[0, 0].legend()
        axes[0, 0].grid(True, alpha=0.3)
        axes[0, 0].set_ylabel('Valor PM')
        
        # Histograma comparativo
        axes[0, 1].hist(datos['serie_original'].dropna(), alpha=0.6, bins=30, 
                       label='Original', density=True, color='blue', edgecolor='black')
        axes[0, 1].hist(datos['serie_limpia'].dropna(), alpha=0.6, bins=30, 
                       label='Limpio', density=True, color='green', edgecolor='black')
        axes[0, 1].set_title('Distribución Comparativa')
        axes[0, 1].legend()
        axes[0, 1].set_ylabel('Densidad')
        axes[0, 1].grid(True, alpha=0.3)
        
        # Boxplot comparativo
        datos_plot = [datos['serie_original'].dropna(), datos['serie_limpia'].dropna()]
        axes[1, 0].boxplot(datos_plot, labels=['Original', 'Limpio'], patch_artist=True)
        axes[1, 0].set_title('Comparación de Distribuciones (Boxplot)')
        axes[1, 0].set_ylabel('Valor PM')
        axes[1, 0].grid(True, alpha=0.3)
        
        # Texto con estadísticas detalladas
        stats_text = f"""
        ESTADÍSTICAS DE DETECCIÓN:
        
        Valores totales: {datos['estadisticas']['total_valores']}
        Valores problemáticos: {datos['estadisticas']['total_problematicos']}
        Valores finales: {datos['estadisticas']['valores_finales']}
        
        Porcentaje eliminado: {datos['estadisticas']['porcentaje_eliminado']:.2f}%
        Porcentaje conservado: {100 - datos['estadisticas']['porcentaje_eliminado']:.2f}%
        
        DESGLOSE DE DETECCIÓN:
        - Outliers: {datos['estadisticas']['outliers_detectados']}
        - Valores repetidos: {datos['estadisticas']['repetidos_detectados']}
        - Escaladas: {datos['estadisticas']['escaladas_detectadas']}
        
        ESTADÍSTICAS ORIGINALES:
        - Media: {datos['serie_original'].mean():.2f}
        - Desv. std: {datos['serie_original'].std():.2f}
        - Máximo: {datos['serie_original'].max():.2f}
        
        ESTADÍSTICAS LIMPIAS:
        - Media: {datos['serie_limpia'].mean():.2f}
        - Desv. std: {datos['serie_limpia'].std():.2f}
        - Máximo: {datos['serie_limpia'].max():.2f}
        """
        
        axes[1, 1].text(0.05, 0.95, stats_text, transform=axes[1, 1].transAxes, 
                       fontsize=9, verticalalignment='top', fontfamily='monospace',
                       bbox=dict(boxstyle="round,pad=0.3", facecolor="lightgray", alpha=0.7))
        axes[1, 1].set_title('Resumen Detallado')
        axes[1, 1].axis('off')
        
        plt.tight_layout()
        plt.savefig(f'{archivo.replace(".xlsx", "_deteccion_mejorada.png")}', 
                   dpi=300, bbox_inches='tight')
        plt.close()
        
        print(f"Gráfico guardado: {archivo.replace('.xlsx', '_deteccion_mejorada.png')}")

# Función para generar reporte consolidado
def generar_reporte_consolidado(resultados):
    """Genera un reporte Excel con todos los resultados"""
    with pd.ExcelWriter('reporte_deteccion_mejorada.xlsx') as writer:
        
        # Resumen ejecutivo
        resumen_data = []
        for archivo, datos in resultados.items():
            resumen_data.append({
                'Archivo': archivo,
                'Total Valores': datos['estadisticas']['total_valores'],
                'Valores Problemáticos': datos['estadisticas']['total_problematicos'],
                'Valores Finales': datos['estadisticas']['valores_finales'],
                '% Eliminado': datos['estadisticas']['porcentaje_eliminado'],
                'Outliers': datos['estadisticas']['outliers_detectados'],
                'Repetidos': datos['estadisticas']['repetidos_detectados'],
                'Escaladas': datos['estadisticas']['escaladas_detectadas']
            })
        
        df_resumen = pd.DataFrame(resumen_data)
        df_resumen.to_excel(writer, sheet_name='Resumen Ejecutivo', index=False)
        
        # Datos detallados por archivo
        for archivo, datos in resultados.items():
            # Crear DataFrame con detecciones
            df_detalle = pd.DataFrame({
                'Original': datos['serie_original'],
                'Limpio': datos['serie_limpia'],
                'Es_Problematico': datos['mascara_problematicos']
            })
            df_detalle.to_excel(writer, sheet_name=archivo[:31], index=True)
    
    print("Reporte consolidado guardado: 'reporte_deteccion_mejorada.xlsx'")

# Ejecución principal
if __name__ == "__main__":
    print("INICIANDO PROCESO DE DETECCIÓN MEJORADA")
    print("Detección mejorada de outliers, valores repetidos y ESCALADAS")
    print("=" * 60)
    
    resultados = procesar_todos_archivos()
    
    if resultados:
        print(f"\n{'='*60}")
        print("GENERANDO GRÁFICOS Y REPORTES...")
        print(f"{'='*60}")
        
        visualizar_resultados(resultados)
        generar_reporte_consolidado(resultados)
        
        print(f"\n{'='*60}")
        print("PROCESO COMPLETADO EXITOSAMENTE")
        print(f"{'='*60}")
        
        # Resumen final
        print("\nRESUMEN FINAL:")
        for archivo, datos in resultados.items():
            print(f"\n● {archivo}")
            print(f"  Valores eliminados: {datos['estadisticas']['total_problematicos']}")
            print(f"  Valores finales: {datos['estadisticas']['valores_finales']}")
            print(f"  Porcentaje conservado: {100 - datos['estadisticas']['porcentaje_eliminado']:.1f}%")
            print(f"  Archivo limpio: {datos['archivo_salida']}")
        
        print(f"\nReporte generado: 'reporte_deteccion_mejorada.xlsx'")
        
    else:
        print("ERROR: No se procesaron archivos correctamente")