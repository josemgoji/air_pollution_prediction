#!/usr/bin/env python3
"""
Ejemplo simple y configurable del modelo recursivo.
Modifica las variables de configuración según tus necesidades.
"""

from pathlib import Path
import json
import tempfile
import os
from src.models.train.recursive.model import (
    GenericRecursiveTunedService,
    print_metrics_by_horizon,
    create_xgboost_builder,
    create_random_forest_builder,
)


def main():
    """
    Ejemplo configurable del modelo recursivo.
    """
    print("=" * 80)
    print("MODELO RECURSIVO - EJEMPLO CONFIGURABLE")
    print("=" * 80)

    # ========== CONFIGURACIÓN ==========
    # Modifica estas variables según tus necesidades:

    # 1. Archivo de datos
    DATA_FILE = "data/stage/SO2/enrichment_exogenous/enriched_CEN-TRAF_exogenous.csv"

    # 2. ¿Usar variables exógenas?
    USE_EXOGENOUS = True  # True = usar exógenas, False = solo target + datetime

    # 3. Lista de columnas exógenas originales (las que se conservarán en predicción)
    # IMPORTANTE: Estas deben ser las columnas exógenas ORIGINALES del CSV enriched
    # El CSV enriched ya tiene feature engineering, solo especifica las exógenas base
    EXOGENOUS_COLUMNS = [
        "DViento_SSR",
        "HAire10_SSR",
        "P_SSR",
        "TAire10_SSR",
        "VViento_SSR",
    ]

    # 4. ¿Usar JSON de variables seleccionadas?
    USE_SELECTED_FEATURES = True  # True = usar JSON, False = usar todas las features

    # 5. Ruta del JSON (si USE_SELECTED_FEATURES = True)
    JSON_PATH = "data/stage/SO2/selected/selected_cols_CEN-TRAF_lasso_grid_wmape.json"  # Cambia por tu ruta

    # 6. Modelo a usar
    MODEL_TYPE = "random_forest"  # "xgboost" o "random_forest" - Random Forest para testing rápido

    # 7. Configuración de entrenamiento
    N_TRIALS = 1  # Solo 1 trial para testing rápido
    METRIC = "wmape"
    RANDOM_STATE = 42

    # ========== VALIDACIÓN ==========
    if not Path(DATA_FILE).exists():
        print(f"❌ Archivo de datos no encontrado: {DATA_FILE}")
        return

    if USE_SELECTED_FEATURES and not Path(JSON_PATH).exists():
        print(f"❌ JSON no encontrado: {JSON_PATH}")
        print("💡 Cambia JSON_PATH o pon USE_SELECTED_FEATURES = False")
        return

    # ========== CONFIGURAR FEATURES ==========
    if USE_SELECTED_FEATURES:
        # Usar JSON existente
        with open(JSON_PATH, "r") as f:
            json_data = json.load(f)

        # Manejar diferentes formatos de JSON
        if isinstance(json_data, dict):
            selected_features = json_data.get("selected_features", [])
        elif isinstance(json_data, list):
            selected_features = json_data
        else:
            print(f"❌ Formato de JSON no reconocido: {type(json_data)}")
            return

        print(f"📄 Usando JSON: {JSON_PATH}")
        print(f"📋 Features del JSON: {len(selected_features)}")
    else:
        # Usar features manuales (ejemplo básico)
        selected_features = [
            "target_lag1",
            "target_lag2",
            "target_lag24",
            "target_roll24_mean",
            "target_roll24_std",
            "hour",
            "dow",
            "is_weekend",
            "is_holiday",
            "target_stl_trend",
            "target_stl_season",
        ]
        print(f"📋 Usando features manuales: {len(selected_features)}")

    print(f"🔧 Features seleccionadas: {selected_features}")

    # ========== CREAR JSON TEMPORAL ==========
    json_data = {
        "selected_features": selected_features,
        "use_exogenous": USE_EXOGENOUS,
        "model_type": MODEL_TYPE,
    }

    with tempfile.NamedTemporaryFile(mode="w", suffix=".json", delete=False) as f:
        json.dump(json_data, f, indent=2)
        temp_json_path = f.name

    print(f"📄 JSON temporal creado: {temp_json_path}")

    try:
        # ========== CREAR SERVICIO ==========
        service = GenericRecursiveTunedService(
            use_exogenous=USE_EXOGENOUS,
            exogenous_columns=EXOGENOUS_COLUMNS if USE_EXOGENOUS else None,
            n_trials=N_TRIALS,
            metric=METRIC,
            random_state=RANDOM_STATE,
        )

        # ========== CREAR BUILDER ==========
        if MODEL_TYPE == "xgboost":
            builder = create_xgboost_builder(
                random_state=RANDOM_STATE,
                n_jobs=-1,
                verbosity=0,
                tree_method="hist",
            )
            print("🚀 Usando XGBoost")
        else:
            builder = create_random_forest_builder(
                random_state=RANDOM_STATE,
                n_jobs=-1,
                verbosity=0,
            )
            print("🌲 Usando Random Forest")

        # ========== ENTRENAR MODELO ==========
        print("\n🏃 Entrenando modelo...")
        print(f"   - Exógenas: {'Sí' if USE_EXOGENOUS else 'No'}")
        if USE_EXOGENOUS:
            print(f"   - Columnas exógenas: {EXOGENOUS_COLUMNS}")
            print("   - En predicción: se conservarán valores reales de exógenas")
        print(f"   - Features seleccionadas: {len(selected_features)}")
        print(f"   - Trials: {N_TRIALS}")
        print(f"   - Métrica: {METRIC}")

        result = service.fit_with_optuna(
            features_csv=DATA_FILE,
            estimator_builder=builder,
            selected_features_path=temp_json_path,
        )

        # ========== RESULTADOS ==========
        print("\n📊 RESULTADOS DE ENTRENAMIENTO:")
        print(
            f"   - Mejor {METRIC.upper()} en validación: {result.notes['val_best_value']:.4f}"
        )
        print(f"   - Features usadas: {len(result.feature_columns)}")
        print(f"   - Mejores parámetros: {result.best_params}")

        # ========== EVALUACIÓN RECURSIVA ==========
        print("\n🔄 Evaluando recursivamente en test...")
        print("   - Prediciendo H horizontes paso a paso")
        print("   - Creando features engineering en cada paso")

        eval_results = service.evaluate_recursive_on_test(
            features_csv=DATA_FILE,
            trained_model=result.model,
            feature_columns=result.feature_columns,
        )

        # ========== MÉTRICAS FINALES ==========
        print("\n📈 MÉTRICAS EN TEST (recursivo):")
        for metric in ["rmse", "mape", "wmape"]:
            value = eval_results["metrics_block"][metric]
            print(f"   - {metric.upper()}: {value:.4f}")

        # Mostrar métricas por horizonte
        print_metrics_by_horizon(eval_results, max_horizons=15)

        # ========== RESUMEN ==========
        print("\n" + "=" * 80)
        print("✅ ENTRENAMIENTO COMPLETADO")
        print("=" * 80)
        print(f"📁 Datos: {DATA_FILE}")
        print(f"🔧 Exógenas: {'Sí' if USE_EXOGENOUS else 'No'}")
        if USE_EXOGENOUS:
            print(f"🔧 Columnas exógenas: {EXOGENOUS_COLUMNS}")
        print(f"📋 Features: {len(selected_features)}")
        print(f"🤖 Modelo: {MODEL_TYPE}")
        print(f"📊 WMAPE final: {eval_results['metrics_block']['wmape']:.4f}")
        print("=" * 80)

        return result, eval_results

    finally:
        # Limpiar archivo temporal
        os.unlink(temp_json_path)
        print("\n🧹 Archivo temporal eliminado")


if __name__ == "__main__":
    try:
        result, eval_results = main()
        print("\n🎉 ¡Ejemplo completado exitosamente!")
    except Exception as e:
        print(f"\n❌ Error: {e}")
        import traceback

        traceback.print_exc()
