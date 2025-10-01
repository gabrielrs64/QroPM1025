# Cargamos las librerías
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import pymc as pm
import arviz as az
from scipy import stats
import warnings
warnings.filterwarnings('ignore')

# Función de detección de outliers (cambié el nombre para evitar conflicto)
def detectar_outliers(serie, umbral=3):
    z_scores = np.abs(stats.zscore(serie.dropna()))
    return z_scores > umbral

def ceros_consecutivos(serie, max_ceros=5):
    contador = 0
    indices = []

    for i, valor in enumerate(serie):
        if valor == 0:
            contador += 1
            if contador > max_ceros:
                indices.append(serie.index[i])  # usar índice real
        else:
            contador = 0
    return indices


# Preparar datos
def preparar_datos(serie):
    outliers_mask = detectar_outliers(serie)
    ceros = ceros_consecutivos(serie)
    
    indices_prob = set()
    
    # Añadir outliers
    outliers_indices = serie.index[outliers_mask] if outliers_mask.any() else []
    indices_prob.update(outliers_indices)
    
    # Añadir ceros consecutivos
    indices_prob.update(ceros)
    
    # Crear máscara
    mascara = pd.Series(False, index=serie.index)
    for idx in indices_prob:
        if idx in mascara.index:
            mascara.loc[idx] = True
    
    return mascara, list(indices_prob)

def imputacion_mcmc(serie, mascara, n_iter=10, n_burn=10, n_chains=1):
    # Crear array para valores observados
    y_obs = serie.copy().values
    y_missing = mascara.values
    
    # Índices de valores faltantes
    missing_indices = np.where(y_missing)[0]
    print(f"Imputando {len(missing_indices)} valores...")

    with pm.Model() as model:
        # Priors simples
        mu = pm.Normal('mu', mu=np.nanmean(y_obs), sigma=np.nanstd(y_obs) * 2)
        sigma = pm.HalfNormal('sigma', sigma=np.nanstd(y_obs) + 1e-6)

        # Datos observados
        obs_indices = np.where(~np.isnan(y_obs) & ~y_missing)[0]
        pm.Normal('obs', mu=mu, sigma=sigma, observed=y_obs[obs_indices])

        # Datos faltantes
        # Datos faltantes (antes tenías Normal)
        y_missing_var = pm.TruncatedNormal('y_missing', mu=mu, sigma=sigma, lower=0, shape=len(missing_indices))

        # ⚡ Usar Metropolis en lugar de NUTS
        step = pm.Metropolis()

        trace = pm.sample(
            draws=n_iter,
            tune=n_burn,
            chains=n_chains,
            step=step,
            cores=1,
            progressbar=True,
            return_inferencedata=True
        )

    # Promediar imputaciones
    samples = trace.posterior['y_missing'].values.reshape(-1, len(missing_indices))
    imputaciones = np.mean(samples, axis=0)

    # Crear serie imputada
    y_imputed = y_obs.copy()
    y_imputed[missing_indices] = imputaciones

    return y_imputed, trace

# Función de procesamiento corregida
def procesar_archivo(nombre_archivo, columna='PM25'):
    try:
        # Cargar datos desde Excel (no CSV)
        df = pd.read_excel(nombre_archivo)
        print(f"\nProcesando: {nombre_archivo}")
        
        # Buscar columna adecuada
        if columna in df.columns:
            serie = df[columna]
        else:
            # Buscar cualquier columna que contenga PM
            pm_columns = [col for col in df.columns if 'PM' in col.upper()]
            if pm_columns:
                serie = df[pm_columns[0]]
                columna = pm_columns[0]
            else:
                # Usar primera columna numérica
                numeric_cols = df.select_dtypes(include=[np.number]).columns
                serie = df[numeric_cols[0]]
                columna = numeric_cols[0]
        
        # Estadísticas iniciales
        print(f"Columna analizada: {columna}")
        print(f"Valores totales: {len(serie)}")
        print(f"Valores faltantes: {serie.isna().sum()}")
        print(f"Valores cero: {(serie == 0).sum()}")
        
        # Preparar datos
        mascara, indices_prob = preparar_datos(serie)
        print(f"Valores a imputar: {mascara.sum()}")
        
        if mascara.sum() > 0:
            # Aplicar MCMC
            y_imputed, trace = imputacion_mcmc(serie, mascara)
            
            # Crear serie imputada
            serie_imputada = pd.Series(y_imputed, index=serie.index, name=columna)
            
            # Actualizar DataFrame
            df_imputado = df.copy()
            df_imputado[columna] = serie_imputada
            
            # Guardar resultados
            nombre_salida = nombre_archivo.replace('.xlsx', '_imputado_mcmc.xlsx')
            df_imputado.to_excel(nombre_salida, index=False)
            print(f"Archivo guardado: {nombre_salida}")
            
            return {
                'df_original': df,
                'df_imputado': df_imputado,
                'serie_original': serie,
                'serie_imputada': serie_imputada,
                'trace': trace,
                'indices_imputados': indices_prob
            }
        else:
            print("No hay valores para imputar")
            return None
            
    except Exception as e:
        print(f"Error procesando {nombre_archivo}: {e}")
        import traceback
        traceback.print_exc()
        return None

# Procesar todos los archivos
def procesar_todos_archivos():
    archivos = [
        "C - PM25.xlsx",
        "CP - PM10.xlsx",
        "EG - PM25.xlsx",
        "FO - PM25.xlsx",
        "SJ - PM25.xlsx"
    ]
    
    resultados = {}
    
    for archivo in archivos:
        print(f"\n{'='*60}")
        print(f"PROCESANDO: {archivo}")
        print(f"{'='*60}")
        
        # Determinar tipo de columna
        if 'PM10' in archivo:
            columna = 'PM10'
        else:
            columna = 'PM25'
            
        resultado = procesar_archivo(archivo, columna)
        
        if resultado:
            resultados[archivo] = resultado
            
            # Estadísticas finales
            print(f"Valores imputados: {len(resultado['indices_imputados'])}")
            print(f"Media original: {resultado['serie_original'].mean():.2f}")
            print(f"Media imputada: {resultado['serie_imputada'].mean():.2f}")
    
    return resultados

# Visualización corregida
def visualizar_resultados_mcmc(resultados):
    for archivo, datos in resultados.items():
        fig, axes = plt.subplots(2, 2, figsize=(15, 10))
        fig.suptitle(f'MCMC Imputation: {archivo}', fontsize=16)
        
        # Serie temporal
        axes[0, 0].plot(datos['serie_original'], 'b-', alpha=0.6, label='Original', linewidth=1)
        axes[0, 0].plot(datos['serie_imputada'], 'r-', alpha=0.8, label='Imputado', linewidth=1.5)
        axes[0, 0].set_title('Serie Temporal')
        axes[0, 0].legend()
        axes[0, 0].grid(True, alpha=0.3)
        
        # Histograma
        axes[0, 1].hist(datos['serie_original'].dropna(), alpha=0.6, bins=30, label='Original', density=True)
        axes[0, 1].hist(datos['serie_imputada'].dropna(), alpha=0.6, bins=30, label='Imputado', density=True)
        axes[0, 1].set_title('Distribución')
        axes[0, 1].legend()
        
        # Boxplot
        axes[1, 0].boxplot([datos['serie_original'].dropna(), datos['serie_imputada'].dropna()], 
                          labels=['Original', 'Imputado'])
        axes[1, 0].set_title('Comparación')
        
        # Traceplot
        try:
            az.plot_trace(datos['trace'], var_names=['mu', 'sigma'], ax=axes[1, 1])
            axes[1, 1].set_title('Diagnóstico MCMC')
        except:
            axes[1, 1].text(0.5, 0.5, 'Diagnóstico no disponible', ha='center', va='center')
        
        plt.tight_layout()
        plt.savefig(f'{archivo.replace(".xlsx", "_diagnostic.png")}', dpi=300)
        plt.close()

# Generar reporte corregido
def generar_reporte_mcmc(resultados):
    reporte_data = []
    for archivo, datos in resultados.items():
        reporte_data.append({
            'Archivo': archivo,
            'Total_Valores': len(datos['serie_original']),
            'Valores_Imputados': len(datos['indices_imputados']),
            'Media_Original': datos['serie_original'].mean(),
            'Media_Imputada': datos['serie_imputada'].mean(),
            'Desviacion_Original': datos['serie_original'].std(),
            'Desviacion_Imputada': datos['serie_imputada'].std()
        })
    
    df_reporte = pd.DataFrame(reporte_data)
    df_reporte.to_excel('reporte_imputacion_mcmc.xlsx', index=False)
    return df_reporte

# Ejecución principal
if __name__ == "__main__":
    print("Iniciando proceso de imputación MCMC...")
    
    # Instalar g++ si es necesario (para Windows)
    try:
        import subprocess
        subprocess.run(['conda', 'install', 'gxx', '-y'], check=True)
        print("g++ instalado correctamente")
    except:
        print("No se pudo instalar g++ automaticamente")
        print("Puedes instalar manualmente: conda install gxx")
    
    resultados = procesar_todos_archivos()
    
    if resultados:
        visualizar_resultados_mcmc(resultados)
        reporte = generar_reporte_mcmc(resultados)
        print("\nReporte generado: 'reporte_imputacion_mcmc.xlsx'")
        print("\n¡Proceso completado exitosamente!")
    else:
        print("No se procesaron archivos correctamente")