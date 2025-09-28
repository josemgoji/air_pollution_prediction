#!/usr/bin/env python3
"""
Script de configuración de warnings para el servicio de imputación
"""

import warnings
import sys
import os

def configure_warnings_for_imputation():
    """
    Configura los warnings para reducir el ruido durante la imputación.
    
    Opciones disponibles:
    - 'silent': Suprime todos los warnings
    - 'minimal': Solo warnings críticos
    - 'normal': Warnings importantes pero no molestos
    - 'verbose': Todos los warnings (por defecto)
    """
    
    # Agregar el directorio src al path
    sys.path.insert(0, os.path.join(os.getcwd(), 'src'))
    
    # Configuración por defecto
    mode = 'normal'
    
    if len(sys.argv) > 1:
        mode = sys.argv[1].lower()
    
    print(f"Configurando warnings en modo: {mode}")
    
    if mode == 'silent':
        # Suprimir todos los warnings
        warnings.filterwarnings('ignore')
        print("✅ Todos los warnings suprimidos")
        
    elif mode == 'minimal':
        # Solo warnings críticos
        warnings.filterwarnings('ignore', category=FutureWarning)
        warnings.filterwarnings('ignore', category=UserWarning)
        warnings.filterwarnings('ignore', category=DeprecationWarning)
        warnings.filterwarnings('ignore', module='pandas')
        warnings.filterwarnings('ignore', module='numpy')
        print("✅ Solo warnings críticos mostrados")
        
    elif mode == 'normal':
        # Configuración equilibrada
        warnings.filterwarnings('ignore', category=FutureWarning)
        warnings.filterwarnings('ignore', category=DeprecationWarning, module='numpy')
        warnings.filterwarnings('ignore', category=UserWarning, module='pandas')
        # Mantener UserWarning del servicio de imputación
        warnings.filterwarnings('default', category=UserWarning, module='services.imputation')
        print("✅ Configuración equilibrada activada")
        
    elif mode == 'verbose':
        # Todos los warnings
        warnings.filterwarnings('default')
        print("✅ Todos los warnings habilitados")
        
    else:
        print(f"❌ Modo '{mode}' no reconocido")
        print("Modos disponibles: silent, minimal, normal, verbose")
        return False
    
    return True

def test_imputation_with_configured_warnings():
    """Prueba el servicio con la configuración de warnings aplicada."""
    
    try:
        from services.imputation import ImputationService
        import pandas as pd
        import numpy as np
        
        print("\n=== PRUEBA CON WARNINGS CONFIGURADOS ===")
        
        # Crear datos de prueba
        dates = pd.date_range('2023-01-01', periods=50, freq='H')
        values = np.random.normal(50, 10, 50)
        values[10:15] = np.nan  # Gap pequeño
        values[25:35] = np.nan  # Gap mediano
        
        df = pd.DataFrame({'SO2': values}, index=dates)
        
        # Crear servicio y ejecutar imputación
        service = ImputationService()
        result = service.impute(df, col='SO2')
        
        print(f"✅ Imputación exitosa: {result.df['SO2'].notna().sum()}/{len(result.df)} valores")
        
        return True
        
    except Exception as e:
        print(f"❌ Error: {e}")
        return False

if __name__ == "__main__":
    print("=== CONFIGURADOR DE WARNINGS PARA IMPUTACIÓN ===")
    print()
    print("Uso: python configure_warnings.py [modo]")
    print("Modos disponibles:")
    print("  silent  - Suprime todos los warnings")
    print("  minimal - Solo warnings críticos")
    print("  normal  - Configuración equilibrada (recomendado)")
    print("  verbose - Todos los warnings")
    print()
    
    if configure_warnings_for_imputation():
        test_imputation_with_configured_warnings()
        
        print("\n=== INSTRUCCIONES DE USO ===")
        print("Para usar esta configuración en tu código:")
        print()
        print("1. Importa el configurador:")
        print("   from configure_warnings import configure_warnings_for_imputation")
        print()
        print("2. Configura los warnings:")
        print("   configure_warnings_for_imputation()")
        print()
        print("3. Importa y usa el servicio:")
        print("   from src.services.imputation import ImputationService")
        print()
        print("O ejecuta este script antes de usar el servicio:")
        print("   python configure_warnings.py normal")
        print("   python tu_script_de_imputacion.py")
