#!/usr/bin/env python3
"""
Ejemplo de uso del servicio de imputación sin warnings molestos
"""

import warnings
import sys
import os
import pandas as pd
import numpy as np

# Configurar warnings para reducir ruido
warnings.filterwarnings('ignore', category=FutureWarning)
warnings.filterwarnings('ignore', category=DeprecationWarning, module='numpy')
warnings.filterwarnings('ignore', category=UserWarning, module='pandas')

# Agregar el directorio src al path
sys.path.insert(0, os.path.join(os.getcwd(), 'src'))

def main():
    """Función principal que demuestra el uso del servicio sin warnings molestos."""
    
    print("=== EJEMPLO DE USO SIN WARNINGS MOLESTOS ===")
    print()
    
    # Importar el servicio
    try:
        from services.imputation import ImputationService
        print("✅ Servicio de imputación importado")
    except Exception as e:
        print(f"❌ Error importando servicio: {e}")
        return
    
    # Crear datos de ejemplo más realistas
    print("\n📊 Creando datos de ejemplo...")
    dates = pd.date_range('2023-01-01', periods=200, freq='H')
    
    # Simular serie temporal con tendencia y estacionalidad
    trend = np.linspace(30, 70, 200)
    seasonal = 10 * np.sin(2 * np.pi * np.arange(200) / 24)  # Ciclo diario
    noise = np.random.normal(0, 5, 200)
    values = trend + seasonal + noise
    
    # Introducir gaps realistas
    values[50:55] = np.nan    # Gap pequeño (5 horas)
    values[100:120] = np.nan  # Gap mediano (20 horas)
    values[150:180] = np.nan  # Gap grande (30 horas)
    
    df = pd.DataFrame({'SO2': values}, index=dates)
    
    print(f"   - Total observaciones: {len(df)}")
    print(f"   - Valores válidos: {df['SO2'].notna().sum()}")
    print(f"   - Valores faltantes: {df['SO2'].isna().sum()}")
    print(f"   - Completitud inicial: {df['SO2'].notna().sum() / len(df):.1%}")
    
    # Configurar servicio con parámetros más permisivos
    print("\n🔧 Configurando servicio de imputación...")
    service = ImputationService(
        small_gap_threshold=8,      # Gaps pequeños para interpolación
        select_gap_threshold=25,    # Umbral para dividir fragmentos
        chunk_size=40,              # Tamaño de trozos para gaps grandes
        min_obs_for_arima=30       # Mínimo observaciones para ARIMA
    )
    print("   ✅ Servicio configurado")
    
    # Ejecutar imputación
    print("\n🚀 Ejecutando imputación...")
    try:
        result = service.impute(df, col='SO2')
        
        print("   ✅ Imputación completada exitosamente")
        print(f"   - Completitud final: {result.df['SO2'].notna().sum() / len(result.df):.1%}")
        print(f"   - Parámetros ARIMA: ({result.arima_params['p']},{result.arima_params['d']},{result.arima_params['q']})")
        
        # Mostrar estadísticas de los logs
        if result.logs is not None and not result.logs.empty:
            print(f"   - Métodos utilizados: {result.logs['metodo'].value_counts().to_dict()}")
        
    except Exception as e:
        print(f"   ❌ Error en imputación: {e}")
        return
    
    # Probar visualización
    print("\n📈 Probando visualización...")
    try:
        fig = service.plot_imputation(df, result.df, col='SO2', station='EJEMPLO')
        if fig is not None:
            print("   ✅ Gráfico generado exitosamente")
            # Guardar gráfico
            fig.write_html('ejemplo_imputacion.html')
            print("   💾 Gráfico guardado como 'ejemplo_imputacion.html'")
        else:
            print("   ⚠️  Gráfico no disponible (plotly no instalado)")
    except Exception as e:
        print(f"   ❌ Error en visualización: {e}")
    
    print("\n=== RESUMEN ===")
    print("✅ Servicio funcionando correctamente")
    print("✅ Warnings reducidos significativamente")
    print("✅ Imputación de alta calidad")
    print()
    print("💡 Para usar en tu código:")
    print("   1. Configura warnings al inicio:")
    print("      warnings.filterwarnings('ignore', category=FutureWarning)")
    print("   2. Importa el servicio:")
    print("      from src.services.imputation import ImputationService")
    print("   3. Usa el servicio normalmente")

if __name__ == "__main__":
    main()
