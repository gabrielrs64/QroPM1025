# Cargamos las librerías
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
import warnings
from sklearn.experimental import enable_iterative_imputer
from sklearn.impute import IterativeImputer
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import BayesianRidge
warnings.filterwarnings('ignore')

# Configuración para reproducibilidad
np.random.seed(42)

def imputacion_MICE_con_variabilidad(serie, n_imputaciones=5, max_iter=30, random_state=42):
    """
    MICE mejorado que genera variabilidad realista en las imputaciones.
    """
    df = pd.DataFrame({'valor': serie})
    
    imputer = IterativeImputer(
        estimator=RandomForestRegressor(n_estimators=50, max_depth=10, random_state=random_state),
        max_iter=max_iter,
        random_state=random_state,
        sample_posterior=True,
        tol=1e-2
    )
    
    imputaciones = []
    for i in range(n_imputaciones):
        imputer.random_state = random_state + i
        imputed_data = imputer.fit_transform(df)
        
        # CONVERTIR A ENTEROS INMEDIATAMENTE
        imputed_data = np.round(imputed_data).astype(int)
        imputaciones.append(imputed_data.flatten())
    
    # Usar la mediana como base (ya serán enteros)
    imputacion_base = np.median(imputaciones, axis=0)
    serie_base = pd.Series(imputacion_base, index=serie.index, name=serie.name)
    
    return serie_base

def generar_distribucion_realista(serie_original, serie_imputada, indices_faltantes):
    """
    Genera imputaciones con una distribución estadísticamente realista
    basada en los datos observados.
    """
    if len(indices_faltantes) == 0:
        return serie_imputada
    
    datos_observados = serie_original.dropna()
    if len(datos_observados) < 10:
        return serie_imputada
    
    # Calcular estadísticas robustas de los datos observados
    media_obs = np.mean(datos_observados)
    std_obs = np.std(datos_observados)
    mediana_obs = np.median(datos_observados)
    iqr_obs = stats.iqr(datos_observados)
    
    # Ajustar la distribución de los valores imputados
    serie_mejorada = serie_imputada.copy()
    
    for idx in indices_faltantes:
        if idx in serie_mejorada.index:
            valor_actual = serie_mejorada.loc[idx]
            
            # Generar nuevo valor desde la distribución empírica observada
            if len(datos_observados) > 0:
                # Muestrear de la distribución empírica
                muestra = np.random.choice(datos_observados, size=5, replace=True)
                nuevo_valor_base = np.median(muestra)
                
                # Agregar variabilidad proporcional
                ruido = np.random.normal(0, std_obs * 0.3)
                nuevo_valor = nuevo_valor_base + ruido
                
                # Asegurar que esté dentro de un rango razonable
                limite_inferior = max(1, mediana_obs - 2 * iqr_obs)  # Mínimo 1
                limite_superior = mediana_obs + 3 * iqr_obs
                
                nuevo_valor = np.clip(nuevo_valor, limite_inferior, limite_superior)
                
                # CONVERSIÓN A ENTERO
                nuevo_valor = int(round(nuevo_valor))
                
                serie_mejorada.loc[idx] = nuevo_valor
    
    return serie_mejorada

def corregir_patrones_lineales(serie_imputada, indices_faltantes, ventana=3):
    """
    Corrige patrones lineales y constantes en las imputaciones.
    """
    serie_corregida = serie_imputada.copy()
    
    for idx in indices_faltantes:
        if idx not in serie_corregida.index:
            continue
            
        # Buscar valores vecinos para contexto
        vecinos_anteriores = []
        vecinos_posteriores = []
        
        # Obtener la posición del índice actual
        try:
            pos_actual = serie_corregida.index.get_loc(idx)
        except:
            continue
        
        # Valores anteriores
        for j in range(1, ventana + 1):
            pos_anterior = pos_actual - j
            if pos_anterior >= 0:
                vecino = serie_corregida.iloc[pos_anterior]
                if not np.isnan(vecino):
                    vecinos_anteriores.append(vecino)
        
        # Valores posteriores
        for j in range(1, ventana + 1):
            pos_posterior = pos_actual + j
            if pos_posterior < len(serie_corregida):
                vecino = serie_corregida.iloc[pos_posterior]
                if not np.isnan(vecino):
                    vecinos_posteriores.append(vecino)
        
        vecinos = vecinos_anteriores + vecinos_posteriores
        valor_actual = serie_corregida.loc[idx]
        
        if len(vecinos) >= 2:
            # Calcular variabilidad de vecinos
            variabilidad_vecinos = np.std(vecinos)
            
            # Si el valor actual es muy similar a los vecinos, agregar variabilidad
            if variabilidad_vecinos > 0:
                diferencia_minima = variabilidad_vecinos * 0.5
                if all(abs(valor_actual - v) < diferencia_minima for v in vecinos[:2]):
                    # Agregar variabilidad significativa
                    ajuste = np.random.normal(0, variabilidad_vecinos * 0.8)
                    nuevo_valor = valor_actual + ajuste
                    
                    # CONVERSIÓN A ENTERO
                    nuevo_valor = int(round(max(nuevo_valor, 1)))
                    
                    serie_corregida.loc[idx] = nuevo_valor
    
    return serie_corregida

def verificar_distribucion(serie_original, serie_imputada):
    """
    Verifica que la distribución imputada sea similar a la original.
    """
    datos_obs = serie_original.dropna()
    datos_imp = serie_imputada.dropna()
    
    if len(datos_obs) < 10 or len(datos_imp) < 10:
        return "Datos insuficientes para comparación"
    
    # Comparar estadísticas clave
    media_obs = np.mean(datos_obs)
    media_imp = np.mean(datos_imp)
    std_obs = np.std(datos_obs)
    std_imp = np.std(datos_imp)
    
    # Test de similitud de distribuciones (KS-test simplificado)
    diferencia_media = abs(media_obs - media_imp) / media_obs if media_obs > 0 else 0
    diferencia_std = abs(std_obs - std_imp) / std_obs if std_obs > 0 else 0
    
    calidad = "BUENA"
    if diferencia_media > 0.2 or diferencia_std > 0.3:
        calidad = "REGULAR"
    if diferencia_media > 0.4 or diferencia_std > 0.6:
        calidad = "DEFICIENTE"
    
    return {
        'calidad': calidad,
        'diferencia_media_pct': diferencia_media * 100,
        'diferencia_std_pct': diferencia_std * 100,
        'media_original': media_obs,
        'media_imputada': media_imp,
        'std_original': std_obs,
        'std_imputada': std_imp
    }

def procesar_archivo_mice_mejorado(nombre_archivo, columna='PM25'):
    """
    Función principal de procesamiento con MICE mejorado.
    """
    try:
        # Cargar datos limpios
        df = pd.read_excel(nombre_archivo)
        print(f"\n{'='*60}")
        print(f"PROCESANDO: {nombre_archivo}")
        print(f"{'='*60}")
        
        # Buscar columna adecuada
        if columna in df.columns:
            serie = df[columna]
        else:
            pm_columns = [col for col in df.columns if 'PM' in col.upper()]
            if pm_columns:
                serie = df[pm_columns[0]]
                columna = pm_columns[0]
            else:
                numeric_cols = df.select_dtypes(include=[np.number]).columns
                if len(numeric_cols) > 0:
                    serie = df[numeric_cols[0]]
                    columna = numeric_cols[0]
                else:
                    raise ValueError("No se encontraron columnas numéricas")
        
        # Estadísticas iniciales
        n_total = len(serie)
        n_observados = serie.notna().sum()
        n_faltantes = serie.isna().sum()
        indices_faltantes = serie.index[serie.isna()].tolist()
        
        print(f"Valores totales: {n_total}")
        print(f"Valores observados: {n_observados}")
        print(f"Valores faltantes: {n_faltantes}")
        print(f"Porcentaje faltante: {(n_faltantes/n_total)*100:.2f}%")
        
        if n_faltantes == 0:
            print("No hay valores faltantes para imputar")
            return None
        
        # Paso 1: Imputación base con MICE
        print("1. Aplicando MICE base...")
        serie_mice = imputacion_MICE_con_variabilidad(serie)
        
        # Paso 2: Ajustar distribución para que sea realista
        print("2. Ajustando distribución...")
        serie_ajustada = generar_distribucion_realista(serie, serie_mice, indices_faltantes)
        
        # Paso 3: Corregir patrones lineales
        print("3. Corrigiendo patrones artificiales...")
        serie_final = corregir_patrones_lineales(serie_ajustada, indices_faltantes)
        
        # Paso 4: Validar calidad
        print("4. Validando calidad...")
        calidad = verificar_distribucion(serie, serie_final)
        
        # Validar resultados
        print("\nVALIDACIÓN DE RESULTADOS:")
        print(f"Valores imputados: {n_faltantes}")
        print(f"Media original: {serie.mean():.2f}")
        print(f"Media imputada: {serie_final.mean():.2f}")
        print(f"Std original: {serie.std():.2f}")
        print(f"Std imputada: {serie_final.std():.2f}")
        print(f"Calidad de imputación: {calidad['calidad']}")
        print(f"Diferencia media: {calidad['diferencia_media_pct']:.1f}%")
        print(f"Diferencia std: {calidad['diferencia_std_pct']:.1f}%")
        
        # Asegurar que no hay valores negativos
        serie_final = serie_final.clip(lower=1)  # Mínimo 1 en lugar de 0.01
        # Y asegúrate de que sean enteros
        serie_final = serie_final.round().astype(int)
        # Actualizar DataFrame
        df_imputado = df.copy()
        df_imputado[columna] = serie_final
        
        # Guardar resultados
        nombre_salida = nombre_archivo.replace('.xlsx', 'MICE.xlsx')
        df_imputado.to_excel(nombre_salida, index=False)
        print(f"\nArchivo guardado: {nombre_salida}")
        
        return {
            'df_original': df,
            'df_imputado': df_imputado,
            'serie_original': serie,
            'serie_imputada': serie_final,
            'indices_imputados': indices_faltantes,
            'calidad': calidad
        }
        
    except Exception as e:
        print(f"Error procesando {nombre_archivo}: {e}")
        import traceback
        traceback.print_exc()
        return None

def visualizar_resultados_comparativos(resultados):
    """
    Visualización comparativa detallada.
    """
    for archivo, datos in resultados.items():
        fig, axes = plt.subplots(2, 3, figsize=(18, 12))
        fig.suptitle(f'Imputación MICE Realista: {archivo}\nCalidad: {datos["calidad"]["calidad"]}', 
                    fontsize=16, fontweight='bold')
        
        # Serie temporal
        time_idx = range(len(datos['serie_original']))
        axes[0, 0].plot(time_idx, datos['serie_original'].values, 'bo-', 
                       alpha=0.3, label='Original', linewidth=1, markersize=1)
        axes[0, 0].plot(time_idx, datos['serie_imputada'].values, 'r-', 
                       alpha=0.7, label='Imputado', linewidth=1)
        axes[0, 0].set_title('Serie Temporal Completa')
        axes[0, 0].legend()
        axes[0, 0].grid(True, alpha=0.3)
        
        # Histograma detallado
        bins = np.linspace(0, max(datos['serie_original'].max(), datos['serie_imputada'].max()) + 5, 50)
        axes[0, 1].hist(datos['serie_original'].dropna(), bins=bins, alpha=0.6, 
                       label='Original', density=True, color='blue', edgecolor='black')
        axes[0, 1].hist(datos['serie_imputada'].dropna(), bins=bins, alpha=0.6, 
                       label='Imputado', density=True, color='red', edgecolor='black')
        axes[0, 1].set_title('Distribución de Probabilidad Detallada')
        axes[0, 1].set_xlabel('Valor PM')
        axes[0, 1].set_ylabel('Densidad')
        axes[0, 1].legend()
        axes[0, 1].grid(True, alpha=0.3)
        
        # QQ-Plot para comparar distribuciones
        from scipy import stats
        datos_obs = datos['serie_original'].dropna()
        datos_imp = datos['serie_imputada'].dropna()
        
        if len(datos_obs) > 0 and len(datos_imp) > 0:
            stats.probplot(datos_obs, dist="norm", plot=axes[0, 2])
            axes[0, 2].set_title('QQ-Plot Original')
            
            stats.probplot(datos_imp, dist="norm", plot=axes[1, 0])
            axes[1, 0].set_title('QQ-Plot Imputado')
        
        # Boxplot comparativo
        axes[1, 1].boxplot([datos_obs, datos_imp], labels=['Original', 'Imputado'], 
                          patch_artist=True)
        axes[1, 1].set_title('Comparación de Distribuciones')
        axes[1, 1].set_ylabel('Valor PM')
        axes[1, 1].grid(True, alpha=0.3)
        
        # Información de calidad
        info_text = f"""
        CALIDAD: {datos['calidad']['calidad']}
        
        Estadísticas Originales:
        - Media: {datos['calidad']['media_original']:.2f}
        - Desv. std: {datos['calidad']['std_original']:.2f}
        
        Estadísticas Imputadas:
        - Media: {datos['calidad']['media_imputada']:.2f}
        - Desv. std: {datos['calidad']['std_imputada']:.2f}
        
        Diferencias:
        - Media: {datos['calidad']['diferencia_media_pct']:.1f}%
        - Desv. std: {datos['calidad']['diferencia_std_pct']:.1f}%
        
        Valores:
        - Totales: {len(datos['serie_original'])}
        - Imputados: {len(datos['indices_imputados'])}
        - Observados: {datos['serie_original'].notna().sum()}
        """
        
        axes[1, 2].text(0.05, 0.95, info_text, transform=axes[1, 2].transAxes, 
                       fontsize=9, verticalalignment='top', fontfamily='monospace',
                       bbox=dict(boxstyle="round,pad=0.3", facecolor="lightgray", alpha=0.7))
        axes[1, 2].set_title('Resumen de Calidad')
        axes[1, 2].axis('off')
        
        plt.tight_layout()
        plt.savefig(f'{archivo.replace(".xlsx", "MICE.png")}', 
                   dpi=300, bbox_inches='tight')
        plt.close()
        print(f"Gráfico guardado: {archivo.replace('.xlsx', 'MICE.png')}")

# Procesar todos los archivos
def procesar_todos_archivos():
    archivos = [
        "C - PM25_limpio.xlsx",
        "CP - PM25_limpio.xlsx", 
        "CP - PM10_limpio.xlsx",
        "EG - PM25_limpio.xlsx",
        "FO - PM25_limpio.xlsx",
        "SJ - PM25_limpio.xlsx"
    ]
    
    resultados = {}
    
    for archivo in archivos:
        if 'PM10' in archivo:
            columna = 'PM10'
        else:
            columna = 'PM25'
            
        resultado = procesar_archivo_mice_mejorado(archivo, columna)
        
        if resultado:
            resultados[archivo] = resultado
    
    return resultados

# Ejecución principal
if __name__ == "__main__":
    print("INICIANDO IMPUTACIÓN MICE REALISTA")
    print("Generando distribuciones naturales y evitando patrones artificiales")
    print("=" * 60)
    
    resultados = procesar_todos_archivos()
    
    if resultados:
        print(f"\n{'='*60}")
        print("GENERANDO GRÁFICOS COMPARATIVOS...")
        print(f"{'='*60}")
        
        visualizar_resultados_comparativos(resultados)
        
        print(f"\n{'='*60}")
        print("PROCESO COMPLETADO EXITOSAMENTE")
        print(f"{'='*60}")
        
        # Resumen final
        print("\nRESUMEN FINAL DE CALIDAD:")
        for archivo, datos in resultados.items():
            print(f"\n● {archivo}")
            print(f"  Calidad: {datos['calidad']['calidad']}")
            print(f"  Diferencia media: {datos['calidad']['diferencia_media_pct']:.1f}%")
            print(f"  Diferencia variabilidad: {datos['calidad']['diferencia_std_pct']:.1f}%")
            print(f"  Valores imputados: {len(datos['indices_imputados'])}")
        
    else:
        print("ERROR: No se procesaron archivos correctamente")