import pandas as pd
import matplotlib.pyplot as plt

# Lista de archivos
archivos = [
        "MICE - C - PM25.xlsx",
        "MICE - CP - PM10.xlsx",
        "MICE - CP - PM25.xlsx",
        "MICE - EG - PM25.xlsx",
        "MICE - FO - PM25.xlsx",    
        "MICE - SJ - PM25.xlsx"
]

# Crear una figura con subgráficos
fig, axes = plt.subplots(2, 3, figsize=(15, 10))  # 2 filas, 3 columnas
axes = axes.flatten()  # Convertir a array 1D para fácil acceso

# Procesar cada archivo
for i, archivo in enumerate(archivos):
    try:
        # Cargar cada archivo individualmente
        df = pd.read_excel(archivo)
        
        print(f"\n=== Archivo: {archivo} ===")
        print("Columnas disponibles:", df.columns.tolist())
        
        # Buscar columnas de fecha y valor automáticamente
        fecha_col = None
        valor_col = None
        
        # Buscar columna de fecha
        for col in df.columns:
            if 'fecha' in col.lower() or 'date' in col.lower() or 'time' in col.lower():
                fecha_col = col
                break
        if fecha_col is None:
            # Si no encuentra, usar la primera columna que parezca datetime
            for col in df.columns:
                if df[col].dtype == 'object':
                    try:
                        pd.to_datetime(df[col].head())
                        fecha_col = col
                        break
                    except:
                        continue
        
        # Buscar columna de valores (PM)
        for col in df.columns:
            if 'pm' in col.lower() or 'valor' in col.lower() or 'value' in col.lower():
                valor_col = col
                break
        if valor_col is None:
            # Usar primera columna numérica
            numeric_cols = df.select_dtypes(include=['number']).columns
            if len(numeric_cols) > 0:
                valor_col = numeric_cols[0]
            else:
                valor_col = df.columns[1]  # Segunda columna como fallback
        
        print(f"Usando columna fecha: {fecha_col}")
        print(f"Usando columna valor: {valor_col}")
        
        # Convertir y ordenar
        df[fecha_col] = pd.to_datetime(df[fecha_col])
        df = df.sort_values(fecha_col)
        
        # Graficar en subplot correspondiente
        ax = axes[i]
        ax.plot(df[fecha_col], df[valor_col], label=valor_col, linewidth=1)
        ax.set_xlabel("Fecha")
        ax.set_ylabel("Valor PM")
        ax.set_title(f"{archivo.replace('.xlsx', '')}")
        ax.grid(True, alpha=0.3)
        ax.tick_params(axis='x', rotation=45)
        
        print(f"✓ Gráfica generada para {archivo}")
        
    except Exception as e:
        print(f"✗ Error procesando {archivo}: {e}")
        # Limpiar subplot si hay error
        axes[i].text(0.5, 0.5, f'Error\n{archivo}', ha='center', va='center')
        axes[i].set_title(f"Error: {archivo}")

# Ocultar subplot vacío si hay número impar de archivos
for j in range(len(archivos), len(axes)):
    axes[j].set_visible(False)

plt.tight_layout()
plt.show()

# Versión alternativa: gráficas individuales separadas
print("\n" + "="*50)
print("GRÁFICAS INDIVIDUALES:")
print("="*50)

for archivo in archivos:
    try:
        df = pd.read_excel(archivo)
        
        # Buscar columnas (misma lógica que arriba)
        fecha_col = [col for col in df.columns if 'fecha' in col.lower() or 'date' in col.lower()][0]
        valor_col = [col for col in df.columns if 'pm' in col.lower() or 'valor' in col.lower()][0]
        
        df[fecha_col] = pd.to_datetime(df[fecha_col])
        df = df.sort_values(fecha_col)
        
        plt.figure(figsize=(10, 4))
        plt.plot(df[fecha_col], df[valor_col], linewidth=1)
        #el limite inferior de la gráfica es 0
        plt.ylim(bottom=0)
        plt.xlabel("Fecha")
        plt.ylabel(valor_col)
        plt.title(f"Serie temporal - {archivo.replace('.xlsx', '')}")
        plt.grid(True, alpha=0.3)
        plt.xticks(rotation=45)
        plt.tight_layout()
        plt.show()
        
    except Exception as e:
        print(f"Error en gráfica individual de {archivo}: {e}")