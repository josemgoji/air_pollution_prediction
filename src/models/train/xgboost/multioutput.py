# src/models/train/xgboost/multioutput.py
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Any, Optional, List, Tuple

import numpy as np
import pandas as pd
import optuna
import joblib
from xgboost import XGBRegressor

from src.utils.metrics import rmse, mape_safe, wmape
from src.services.data_preparation import DataPreparationService
import json


# -----------------------------
# Resultado
# -----------------------------
@dataclass
class TrainResultMultiOutput:
    models: List[XGBRegressor]  # lista de modelos por horizonte [h=1..H]
    best_params: Dict[str, Any]
    metric: str
    horizons: int
    # métricas promedio
    val_metric_mean: float
    test_rmse_mean: float
    test_mape_mean: float
    test_wmape_mean: float
    # métricas por horizonte
    val_metric_per_h: List[float]
    test_rmse_per_h: List[float]
    test_mape_per_h: List[float]
    test_wmape_per_h: List[float]
    study: optuna.Study
    feature_columns: List[str]
    target_col: str
    time_col: str


# -----------------------------
# Servicio XGBoost Multi-Output
# -----------------------------
class XGBoostMultiOutputTrainingService:
    """
    Entrena H modelos XGBoost (uno por horizonte 1..H).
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
        verbosity: int = 0,  # XGBoost: 0 (silencio)
        metric: str = "wmape",  # "wmape" | "mape" | "rmse"
        horizons: int = 72,
        time_col: str = "datetime",
        target_col: str = "target",
        early_stopping_rounds: int = 50,
        tree_method: Optional[str] = None,  # e.g., "hist" | "gpu_hist"
        device: Optional[str] = None,  # e.g., "cpu" | "cuda"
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
        self.tree_method = tree_method
        self.device = device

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
        Crea H columnas objetivo por horizonte como lead:
            y_{t+h} = target.shift(-h)
        Devuelve X (solo feature_cols) y lista de vectores y_h (longitud H).
        Filtra filas con NaN en cualquiera de los objetivos.
        """
        work = df.copy()
        for h in range(1, self.horizons + 1):
            work[f"__y_t+{h}__"] = work[self.target_col].shift(-h)

        y_cols = [f"__y_t+{h}__" for h in range(1, self.horizons + 1)]
        work = work.dropna(subset=y_cols).reset_index(drop=True)

        X = work[feature_cols].copy()
        target_arrays = [work[c].to_numpy(dtype=float) for c in y_cols]
        return X, target_arrays

    # -------------------------
    # Fit de H modelos (con/ sin early stopping)
    # -------------------------
    def _fit_h_models(
        self,
        params: Dict[str, Any],
        X_tr: pd.DataFrame,
        y_tr_list: List[np.ndarray],
        X_val: Optional[pd.DataFrame],
        y_val_list: Optional[List[np.ndarray]],
        use_early_stopping: bool = True,
    ) -> List[XGBRegressor]:
        models: List[XGBRegressor] = []
        for h in range(self.horizons):
            model = XGBRegressor(
                **{
                    **params,
                    "objective": "reg:squarederror",
                    "random_state": self.random_state + h,  # semilla distinta
                    "n_jobs": self.n_jobs,
                    "verbosity": self.verbosity,
                    **({"tree_method": self.tree_method} if self.tree_method else {}),
                    **({"device": self.device} if self.device else {}),
                }
            )
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                if use_early_stopping and X_val is not None and y_val_list is not None:
                    model.fit(
                        X_tr,
                        y_tr_list[h],
                        eval_set=[(X_val, y_val_list[h])],
                        eval_metric="rmse",  # solo para early stopping/log
                        verbose=False,
                        early_stopping_rounds=(
                            self.early_stopping_rounds
                            if self.early_stopping_rounds
                            and self.early_stopping_rounds > 0
                            else None
                        ),
                    )
                else:
                    model.fit(X_tr, y_tr_list[h], verbose=False)

            models.append(model)
        return models

    # -------------------------
    # Predicción con lista de modelos (usa best_iteration si existe)
    # -------------------------
    @staticmethod
    def _predict_h_models(
        models: List[XGBRegressor], X: pd.DataFrame
    ) -> List[np.ndarray]:
        preds: List[np.ndarray] = []
        for m in models:
            if getattr(m, "best_iteration", None) is not None:
                preds.append(m.predict(X, iteration_range=(0, m.best_iteration + 1)))
            else:
                preds.append(m.predict(X))
        return preds

    # -------------------------
    # Métricas por horizonte + promedios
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

        return (
            rmse_list,
            mape_list,
            wmape_list,
            float(np.mean(rmse_list)),
            float(np.mean(mape_list)),
            float(np.mean(wmape_list)),
            float(np.mean(sel_list)),
        )

    # -------------------------
    # Optuna objective (métrica media en validación)
    # -------------------------
    def _build_objective(self, X_tr, y_tr_list, X_val, y_val_list):
        metric_func = self._get_metric_function()

        def objective(trial: optuna.Trial) -> float:
            params = {
                "n_estimators": trial.suggest_int("n_estimators", 400, 2500),
                "learning_rate": trial.suggest_float(
                    "learning_rate", 0.01, 0.2, log=True
                ),
                "max_depth": trial.suggest_int("max_depth", 3, 16),
                "min_child_weight": trial.suggest_float("min_child_weight", 1.0, 20.0),
                "subsample": trial.suggest_float("subsample", 0.6, 1.0),
                "colsample_bytree": trial.suggest_float("colsample_bytree", 0.6, 1.0),
                "reg_alpha": trial.suggest_float("reg_alpha", 0.0, 2.0),
                "reg_lambda": trial.suggest_float("reg_lambda", 0.0, 2.0),
                "gamma": trial.suggest_float("gamma", 0.0, 1.0),
            }

            models = self._fit_h_models(
                params, X_tr, y_tr_list, X_val, y_val_list, use_early_stopping=True
            )
            y_val_pred_list = self._predict_h_models(models, X_val)

            sel_vals = [
                float(metric_func(yv, yp))
                for yv, yp in zip(y_val_list, y_val_pred_list)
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

        selected_cols = json.loads(Path(selected_json).read_text(encoding="utf-8"))
        if not (
            isinstance(selected_cols, list)
            and all(isinstance(c, str) for c in selected_cols)
        ):
            raise ValueError(
                f"{selected_json} debe ser un JSON con lista de strings (nombres de columnas)."
            )
        self._feature_columns = list(selected_cols)

        # X e y_{t+h} por split
        X_tr, y_tr_list = self._build_multi_targets(train_df, self._feature_columns)
        X_val, y_val_list = self._build_multi_targets(val_df, self._feature_columns)
        X_te, y_te_list = self._build_multi_targets(test_df, self._feature_columns)

        # Optuna
        study = optuna.create_study(
            direction="minimize", study_name=f"xgb_multiout_{self.metric}"
        )
        study.optimize(
            self._build_objective(X_tr, y_tr_list, X_val, y_val_list),
            n_trials=self.n_trials,
            timeout=self.timeout,
            show_progress_bar=False,
        )
        best_params = study.best_params

        # Refit final en train+val (sin early stopping)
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
            _sel_mean_unused,
        ) = self._eval_metrics_mean(y_te_list, y_te_pred_list)

        # Métrica de selección en validación (promedio) desde Optuna
        val_metric_mean = float(study.best_value)

        # Guardado
        if save_model:
            out_path = Path(self.model_output_path or "models/xgb_multioutput.pkl")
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
            val_metric_per_h=[],  # opcional: podrías recolectarlo dentro del objective
            test_rmse_per_h=te_rmse_list,
            test_mape_per_h=te_mape_list,
            test_wmape_per_h=te_wmape_list,
            study=study,
            feature_columns=self._feature_columns,
            target_col=self.target_col,
            time_col=self.time_col,
        )
