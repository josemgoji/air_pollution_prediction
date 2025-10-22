import pandas as pd

# Leer los archivos CSV
file1 = 'data/raw/Datos_SO2_2021_20241.csv'
file2 = 'data/raw/Datos_SO2_2021_2024.csv'

df1 = pd.read_csv(file1)
df2 = pd.read_csv(file2)

# Convertir la columna 'datetime' a formato datetime
df1['datetime'] = pd.to_datetime(df1['datetime'])
df2['datetime'] = pd.to_datetime(df2['datetime'])

# Concatenar los DataFrames
df_combined = pd.concat([df1, df2], ignore_index=True)

# Eliminar duplicados basados en 'datetime', manteniendo la primera ocurrencia
df_combined = df_combined.drop_duplicates(subset='datetime', keep='first')

# Ordenar por datetime para asegurar el orden cronológico
df_combined = df_combined.sort_values('datetime').reset_index(drop=True)

# Guardar el nuevo archivo
output_file = 'data/raw/Datos_SO2_2021_2024_combined.csv'
df_combined.to_csv(output_file, index=False)

print(f"Archivo combinado guardado en: {output_file}")
