# src/models/train/lgbm/multioutput.py
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Any, Optional, List, Tuple

import json
import numpy as np
import pandas as pd
import optuna
import joblib
from lightgbm import LGBMRegressor
import lightgbm as lgb

from src.utils.metrics import rmse, mape_safe, wmape
from src.services.data_preparation import DataPreparationService


# -----------------------------
# Resultado
# -----------------------------
@dataclass
class TrainResultMultiOutput:
    models: List[LGBMRegressor]  # lista de modelos por horizonte [h=1..H]
    best_params: Dict[str, Any]
    metric: str
    horizons: int
    # métricas promedio
    val_metric_mean: float
    test_rmse_mean: float
    test_mape_mean: float
    test_wmape_mean: float
    # métricas por horizonte (opcional, útil para diagnóstico)
    val_metric_per_h: List[float]
    test_rmse_per_h: List[float]
    test_mape_per_h: List[float]
    test_wmape_per_h: List[float]
    study: optuna.Study
    feature_columns: List[str]
    target_col: str
    time_col: str


# -----------------------------
# Servicio LGBM Multi-Output
# -----------------------------
class LightGBMMultiOutputTrainingService:
    """
    Entrena H modelos LightGBM (uno por cada horizonte 1..H).
    - Construye y_{t+h} por 'lead' (shift negativo).
    - Selecciona hiperparámetros con Optuna minimizando la métrica media en validación.
    - Reentrena en train+val con los mejores hiperparámetros.
    - Evalúa en test devolviendo métricas por horizonte y su promedio.
    """

    def __init__(
        self,
        random_state: int = 42,
        n_trials: int = 50,
        timeout: Optional[int] = None,
        n_jobs: int = -1,
        model_output_path: Optional[str] = None,
        verbosity: int = -1,  # LightGBM: -1 (silencio)
        metric: str = "wmape",  # "wmape" | "mape" | "rmse"
        horizons: int = 72,
        time_col: str = "datetime",
        target_col: str = "target",
        early_stopping_rounds: int = 50,
    ):
        self.random_state = random_state
        self.n_trials = n_trials
        self.timeout = timeout
        self.n_jobs = n_jobs
        self.model_output_path = model_output_path
        self.verbosity = verbosity
        self.metric = metric
        self.horizons = int(horizons)
        self.time_col = time_col
        self.target_col = target_col
        self.early_stopping_rounds = early_stopping_rounds

        self._feature_columns: List[str] = []

    # -------------------------
    # Métrica externa
    # -------------------------
    def _get_metric_function(self):
        metric_functions = {"wmape": wmape, "mape": mape_safe, "rmse": rmse}
        if self.metric not in metric_functions:
            raise ValueError(
                f"Metric '{self.metric}' not supported. Available: {list(metric_functions.keys())}"
            )
        return metric_functions[self.metric]

    # -------------------------
    # Construcción de targets y{t+h}
    # -------------------------
    def _build_multi_targets(
        self, df: pd.DataFrame, feature_cols: List[str]
    ) -> Tuple[pd.DataFrame, List[np.ndarray]]:
        """
        Para un DataFrame dado, crea H columnas objetivo por horizonte como lead:
            y_{t+h} = target.shift(-h)
        Devuelve X (solo feature_cols) y lista de vectores y_h (longitud H).
        Filtra filas con NaN en cualquiera de los objetivos.
        """
        work = df.copy()
        # crear objetivos por horizonte
        target_arrays = []
        for h in range(1, self.horizons + 1):
            work[f"__y_t+{h}__"] = work[self.target_col].shift(-h)

        # filtrar filas válidas
        y_cols = [f"__y_t+{h}__" for h in range(1, self.horizons + 1)]
        work = work.dropna(subset=y_cols).reset_index(drop=True)

        X = work[feature_cols].copy()
        for h in range(1, self.horizons + 1):
            target_arrays.append(work[f"__y_t+{h}__"].to_numpy(dtype=float))

        return X, target_arrays

    # -------------------------
    # Entrenamiento de H modelos con/sin early stopping (callbacks)
    # -------------------------
    def _fit_h_models(
        self,
        params: Dict[str, Any],
        X_tr: pd.DataFrame,
        y_tr_list: List[np.ndarray],
        X_val: Optional[pd.DataFrame],
        y_val_list: Optional[List[np.ndarray]],
        use_early_stopping: bool = True,
    ) -> List[LGBMRegressor]:
        models: List[LGBMRegressor] = []
        for h in range(self.horizons):
            model = LGBMRegressor(
                **{
                    **params,
                    "objective": "regression",
                    "random_state": self.random_state
                    + h,  # semilla distinta por horizonte
                    "n_jobs": self.n_jobs,
                    "verbosity": self.verbosity,
                }
            )
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                if use_early_stopping:
                    # usar callbacks para compatibilidad con versiones donde fit no acepta early_stopping_rounds
                    cbs = []
                    if self.early_stopping_rounds and self.early_stopping_rounds > 0:
                        cbs.append(
                            lgb.early_stopping(
                                self.early_stopping_rounds, verbose=False
                            )
                        )
                    cbs.append(
                        lgb.log_evaluation(-1)
                    )  # usa 50 si quieres ver logs cada 50 iters
                    model.fit(
                        X_tr,
                        y_tr_list[h],
                        eval_set=[(X_val, y_val_list[h])],  # type: ignore[arg-type]
                        callbacks=cbs,
                    )
                else:
                    model.fit(X_tr, y_tr_list[h])

            models.append(model)
        return models

    # -------------------------
    # Predicción con lista de modelos
    # -------------------------
    def _predict_h_models(
        self, models: List[LGBMRegressor], X: pd.DataFrame
    ) -> List[np.ndarray]:
        preds: List[np.ndarray] = []
        for m in models:
            num_it = getattr(m, "best_iteration_", None)
            preds.append(m.predict(X, num_iteration=num_it))
        return preds

    # -------------------------
    # Métricas por horizonte + promedio
    # -------------------------
    def _eval_metrics_mean(
        self, y_true_list: List[np.ndarray], y_pred_list: List[np.ndarray]
    ) -> Tuple[List[float], List[float], List[float], float, float, float, float]:
        metric_func = self._get_metric_function()
        rmse_list, mape_list, wmape_list, sel_list = [], [], [], []

        for y_true, y_pred in zip(y_true_list, y_pred_list):
            rmse_list.append(float(rmse(y_true, y_pred)))
            mape_list.append(float(mape_safe(y_true, y_pred)))
            wmape_list.append(float(wmape(y_true, y_pred)))
            sel_list.append(float(metric_func(y_true, y_pred)))

        # promedios
        rmse_mean = float(np.mean(rmse_list))
        mape_mean = float(np.mean(mape_list))
        wmape_mean = float(np.mean(wmape_list))
        sel_mean = float(np.mean(sel_list))

        return (
            rmse_list,
            mape_list,
            wmape_list,
            rmse_mean,
            mape_mean,
            wmape_mean,
            sel_mean,
        )

    # -------------------------
    # Optuna objective (métrica media en validación)
    # -------------------------
    def _build_objective(self, X_tr, y_tr_list, X_val, y_val_list):
        metric_func = self._get_metric_function()
        # métrica interna de lightgbm (solo logging)
        lgb_metric_map = {"wmape": "mape", "mape": "mape", "rmse": "rmse"}

        def objective(trial: optuna.Trial) -> float:
            params = {
                "objective": "regression",
                "metric": lgb_metric_map.get(self.metric, "mape"),
                "n_estimators": trial.suggest_int("n_estimators", 400, 2500),
                "learning_rate": trial.suggest_float(
                    "learning_rate", 0.01, 0.2, log=True
                ),
                "max_depth": trial.suggest_int("max_depth", -1, 18),  # -1 = ilimitado
                "num_leaves": trial.suggest_int("num_leaves", 31, 512),
                "min_child_samples": trial.suggest_int("min_child_samples", 5, 80),
                "min_split_gain": trial.suggest_float("min_split_gain", 0.0, 1.0),
                "reg_alpha": trial.suggest_float("reg_alpha", 0.0, 2.0),
                "reg_lambda": trial.suggest_float("reg_lambda", 0.0, 2.0),
                "subsample": trial.suggest_float("subsample", 0.6, 1.0),
                "colsample_bytree": trial.suggest_float("colsample_bytree", 0.6, 1.0),
                "random_state": self.random_state,
                "n_jobs": self.n_jobs,
                "verbosity": self.verbosity,
            }

            # Entrenar H modelos con early stopping (callbacks)
            models = self._fit_h_models(
                params, X_tr, y_tr_list, X_val, y_val_list, use_early_stopping=True
            )

            # Predecir validación y promediar métrica de selección
            y_val_pred_list = self._predict_h_models(models, X_val)
            sel_vals = [
                float(metric_func(y_true, y_pred))
                for y_true, y_pred in zip(y_val_list, y_val_pred_list)
            ]
            return float(np.mean(sel_vals))

        return objective

    # -------------------------
    # API principal
    # -------------------------
    def fit_from_features_csv(
        self,
        features_csv: str | Path,
        selected_json: str | Path,  # JSON con lista de columnas (features)
        save_model: bool = True,
    ) -> TrainResultMultiOutput:
        """
        - Carga y separa train/val/test con DataPreparationService.
        - Construye y_{t+h} por split (sin fuga).
        - Optimiza hiperparámetros por métrica media en validación.
        - Reentrena modelos en train+val y evalúa en test.
        """
        data_prep = DataPreparationService()
        train_df, val_df, test_df = data_prep.load_and_split(features_csv)

        # columnas seleccionadas (robusto)
        json_path = Path(selected_json)
        if not json_path.exists():
            raise FileNotFoundError(f"No se encontró el archivo JSON: {json_path}")
        try:
            selected_cols = json.loads(json_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError as e:
            raise ValueError(f"Error al leer {json_path}: JSON inválido -> {e}")
        if not (
            isinstance(selected_cols, list)
            and all(isinstance(c, str) for c in selected_cols)
        ):
            raise ValueError(
                f"{json_path} debe ser un JSON con lista de strings (nombres de columnas)."
            )
        self._feature_columns = list(selected_cols)

        # X e y_{t+h} por split
        X_tr, y_tr_list = self._build_multi_targets(train_df, self._feature_columns)
        X_val, y_val_list = self._build_multi_targets(val_df, self._feature_columns)
        X_te, y_te_list = self._build_multi_targets(test_df, self._feature_columns)

        # Optuna
        study = optuna.create_study(
            direction="minimize", study_name=f"lgbm_multiout_{self.metric}"
        )
        study.optimize(
            self._build_objective(X_tr, y_tr_list, X_val, y_val_list),
            n_trials=self.n_trials,
            timeout=self.timeout,
            show_progress_bar=False,
        )
        best_params = study.best_params

        # Refit final en train+val (sin early stopping / sin callbacks)
        X_trval = pd.concat([X_tr, X_val], axis=0)
        y_trval_list = [
            np.concatenate([y_tr_list[h], y_val_list[h]]) for h in range(self.horizons)
        ]

        final_models = self._fit_h_models(
            best_params,
            X_trval,
            y_trval_list,
            X_val=None,
            y_val_list=None,
            use_early_stopping=False,
        )

        # Evaluación en test
        y_te_pred_list = self._predict_h_models(final_models, X_te)
        (
            te_rmse_list,
            te_mape_list,
            te_wmape_list,
            te_rmse_mean,
            te_mape_mean,
            te_wmape_mean,
            _,
        ) = self._eval_metrics_mean(y_te_list, y_te_pred_list)

        # Métrica de validación promedio (del mejor trial)
        val_metric_mean = float(study.best_value)

        # Guardado
        if save_model:
            out_path = Path(self.model_output_path or "models/lgbm_multioutput.pkl")
            out_path.parent.mkdir(parents=True, exist_ok=True)
            payload = {
                "models": final_models,
                "best_params": best_params,
                "meta": {
                    "metric": self.metric,
                    "horizons": self.horizons,
                    "feature_columns": self._feature_columns,
                    "time_col": self.time_col,
                    "target_col": self.target_col,
                    "val_metric_mean": val_metric_mean,
                    "test_rmse_mean": te_rmse_mean,
                    "test_mape_mean": te_mape_mean,
                    "test_wmape_mean": te_wmape_mean,
                    "test_rmse_per_h": te_rmse_list,
                    "test_mape_per_h": te_mape_list,
                    "test_wmape_per_h": te_wmape_list,
                },
            }
            joblib.dump(payload, out_path)

        return TrainResultMultiOutput(
            models=final_models,
            best_params=best_params,
            metric=self.metric,
            horizons=self.horizons,
            val_metric_mean=val_metric_mean,
            test_rmse_mean=te_rmse_mean,
            test_mape_mean=te_mape_mean,
            test_wmape_mean=te_wmape_mean,
            val_metric_per_h=[],  # si necesitas, podemos devolver por-horizonte en el objective
            test_rmse_per_h=te_rmse_list,
            test_mape_per_h=te_mape_list,
            test_wmape_per_h=te_wmape_list,
            study=study,
            feature_columns=self._feature_columns,
            target_col=self.target_col,
            time_col=self.time_col,
        )
