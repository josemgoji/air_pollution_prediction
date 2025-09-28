#!/usr/bin/env python3
"""
Ejemplo de uso de los nuevos criterios de selección de fragmentos en ImputationService.

Este script demuestra cómo usar los diferentes criterios:
1. density: Densidad de observaciones
2. completeness: Completitud temporal  
3. arima_quality: Calidad de ajuste ARIMA potencial
4. length: Longitud (criterio original)
"""

import pandas as pd
import numpy as np
from src.services.imputation import ImputationService

def create_sample_data():
    """Crea datos de ejemplo con diferentes patrones de gaps."""
    # Crear fechas de ejemplo
    dates = pd.date_range('2021-01-01', '2021-12-31', freq='H')
    
    # Crear serie con diferentes patrones de gaps
    np.random.seed(42)
    data = np.random.normal(50, 10, len(dates))
    
    # Introducir gaps de diferentes tamaños
    # Gap pequeño (5 horas) - debería ser imputado por interpolación
    data[100:105] = np.nan
    
    # Gap mediano (15 horas) - debería ser imputado por ARIMA
    data[500:515] = np.nan
    
    # Gap grande (30 horas) - debería dividirse en chunks
    data[1000:1030] = np.nan
    
    # Gap muy grande (60 horas) - debería dividirse en chunks
    data[2000:2060] = np.nan
    
    # Crear DataFrame
    df = pd.DataFrame({
        'target': data
    }, index=dates)
    
    return df

def test_criteria(df):
    """Prueba todos los criterios de selección."""
    criteria = ['length', 'density', 'completeness', 'arima_quality', 'composite']
    
    print("=" * 80)
    print("COMPARACIÓN DE CRITERIOS DE SELECCIÓN DE FRAGMENTOS")
    print("=" * 80)
    
    for criterion in criteria:
        print(f"\n{'='*20} CRITERIO: {criterion.upper()} {'='*20}")
        
        # Crear servicio con criterio específico
        if criterion == "composite":
            # Usar pesos personalizados para el criterio compuesto
            custom_weights = {
                'length': 0.3,      # Priorizar longitud
                'density': 0.3,      # Priorizar densidad
                'completeness': 0.2,  # Moderada completitud
                'arima_quality': 0.2  # Moderada calidad ARIMA
            }
            imputer = ImputationService(
                small_gap_threshold=9,
                select_gap_threshold=20,
                chunk_size=50,
                min_obs_for_arima=50,
                fragment_selection_criteria=criterion,
                fragment_weights=custom_weights
            )
        else:
            imputer = ImputationService(
                small_gap_threshold=9,
                select_gap_threshold=20,
                chunk_size=50,
                min_obs_for_arima=50,
                fragment_selection_criteria=criterion
            )
        
        try:
            # Ejecutar imputación
            result = imputer.impute(df, col='target')
            
            # Mostrar información del fragmento seleccionado
            selected_fragment = next(
                (f for f in result.arima_params['all_fragments'] if f['is_selected']), 
                None
            )
            
            if selected_fragment:
                print(f"\nFragmento seleccionado:")
                print(f"  Fechas: {selected_fragment['start_date']} a {selected_fragment['end_date']}")
                print(f"  Longitud: {selected_fragment['length']} observaciones")
                print(f"  Densidad: {selected_fragment['density_score']:.4f}")
                print(f"  Completitud: {selected_fragment['completeness_score']:.4f}")
                print(f"  Calidad ARIMA: {selected_fragment['arima_quality_score']:.4f}")
            
            # Mostrar parámetros ARIMA
            print(f"\nParámetros ARIMA ajustados:")
            print(f"  Orden: ({result.arima_params['p']}, {result.arima_params['d']}, {result.arima_params['q']})")
            
        except Exception as e:
            print(f"Error con criterio {criterion}: {e}")

def compare_weight_configurations(df):
    """Compara diferentes configuraciones de pesos para el criterio compuesto."""
    print(f"\n{'='*20} COMPARACIÓN DE CONFIGURACIONES DE PESOS {'='*20}")
    
    weight_configs = {
        "Equilibrado": {
            'length': 0.25,
            'density': 0.25,
            'completeness': 0.25,
            'arima_quality': 0.25
        },
        "Priorizar Longitud": {
            'length': 0.5,
            'density': 0.2,
            'completeness': 0.15,
            'arima_quality': 0.15
        },
        "Priorizar Densidad": {
            'length': 0.2,
            'density': 0.5,
            'completeness': 0.15,
            'arima_quality': 0.15
        },
        "Priorizar ARIMA": {
            'length': 0.2,
            'density': 0.2,
            'completeness': 0.2,
            'arima_quality': 0.4
        },
        "Priorizar Completitud": {
            'length': 0.2,
            'density': 0.2,
            'completeness': 0.4,
            'arima_quality': 0.2
        }
    }
    
    results = {}
    for config_name, weights in weight_configs.items():
        print(f"\n--- Configuración: {config_name} ---")
        print(f"Pesos: {weights}")
        
        imputer = ImputationService(
            fragment_selection_criteria="composite",
            fragment_weights=weights
        )
        
        try:
            result = imputer.impute(df, col='target')
            selected_fragment = next(
                (f for f in result.arima_params['all_fragments'] if f['is_selected']), 
                None
            )
            
            if selected_fragment:
                results[config_name] = {
                    'fragment_id': selected_fragment['fragment_id'],
                    'length': selected_fragment['length'],
                    'density': selected_fragment['density_score'],
                    'completeness': selected_fragment['completeness_score'],
                    'arima_quality': selected_fragment['arima_quality_score']
                }
                print(f"Fragmento seleccionado: {selected_fragment['fragment_id']}")
                print(f"  Longitud: {selected_fragment['length']}")
                print(f"  Densidad: {selected_fragment['density_score']:.4f}")
                print(f"  Completitud: {selected_fragment['completeness_score']:.4f}")
                print(f"  Calidad ARIMA: {selected_fragment['arima_quality_score']:.4f}")
        except Exception as e:
            print(f"Error: {e}")
    
    # Resumen comparativo
    print(f"\n{'='*20} RESUMEN COMPARATIVO {'='*20}")
    print(f"{'Configuración':<20} {'Frag.':<6} {'Long.':<6} {'Dens.':<8} {'Comp.':<8} {'ARIMA':<8}")
    print("-" * 70)
    for config_name, metrics in results.items():
        print(f"{config_name:<20} "
              f"{metrics['fragment_id']:<6} "
              f"{metrics['length']:<6} "
              f"{metrics['density']:<8.4f} "
              f"{metrics['completeness']:<8.4f} "
              f"{metrics['arima_quality']:<8.4f}")

def compare_all_fragments(df):
    """Compara todos los fragmentos disponibles con todos los criterios."""
    print(f"\n{'='*20} COMPARACIÓN COMPLETA DE FRAGMENTOS {'='*20}")
    
    # Usar criterio por defecto para obtener información de todos los fragmentos
    imputer = ImputationService()
    result = imputer.impute(df, col='target')
    
    fragments = result.arima_params['all_fragments']
    
    print(f"\n{'ID':<3} {'Fechas':<25} {'Long.':<6} {'Dens.':<8} {'Comp.':<8} {'ARIMA':<8} {'Sel.':<4}")
    print("-" * 80)
    
    for fragment in fragments:
        print(f"{fragment['fragment_id']:<3} "
              f"{fragment['start_date'].strftime('%Y-%m-%d')} a {fragment['end_date'].strftime('%Y-%m-%d'):<25} "
              f"{fragment['length']:<6} "
              f"{fragment['density_score']:<8.4f} "
              f"{fragment['completeness_score']:<8.4f} "
              f"{fragment['arima_quality_score']:<8.4f} "
              f"{'✓' if fragment['is_selected'] else '':<4}")

if __name__ == "__main__":
    # Crear datos de ejemplo
    df = create_sample_data()
    
    print("Datos de ejemplo creados:")
    print(f"  Total observaciones: {len(df)}")
    print(f"  Observaciones faltantes: {df['target'].isna().sum()}")
    print(f"  Porcentaje faltante: {df['target'].isna().sum() / len(df) * 100:.2f}%")
    
    # Probar todos los criterios
    test_criteria(df)
    
    # Comparar configuraciones de pesos
    compare_weight_configurations(df)
    
    # Comparar todos los fragmentos
    compare_all_fragments(df)
