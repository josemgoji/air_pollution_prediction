import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Any, Optional, List, Union

import json
import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestRegressor
import optuna
import joblib

from src.utils.metrics import rmse, mape_safe, wmape
from src.services.data_preparation import DataPreparationService


# ------------------------- Result container ------------------------- #
@dataclass
class TrainResultMulti:
    model: RandomForestRegressor
    best_params: Dict[str, Any]
    metric: str  # métrica usada en selección (promedio sobre H)
    val_metric_mean: float  # promedio en validación
    test_rmse_mean: float  # promedio en test
    test_mape_mean: float  # promedio en test
    test_wmape_mean: float  # promedio en test
    study: optuna.Study
    selected_feature_names: List[str]
    horizons: int


# ------------------------- Service ------------------------- #
class RandomForestMultiOutputTrainingService:
    """
    Entrena un RandomForestRegressor **multi-output** que predice H horizontes a la vez: [y(t+1) ... y(t+H)].

    - Usa SOLO las columnas seleccionadas como X (lista o JSON).
    - Construye Y con shape (n-H, H), alineando X a las primeras (n-H) filas.
    - Optuna minimiza una métrica **promedio** sobre los H horizontes (wmape|mape|rmse).
    - Reentrena con train+val y evalúa en test (promedio sobre H).
    - `predict_next_h(...)` recibe UNA fila con exactamente las selected features y devuelve np.ndarray (H,).
    """

    def __init__(
        self,
        random_state: int = 42,
        n_trials: int = 40,
        timeout: Optional[int] = None,
        n_jobs: int = -1,
        model_output_path: Optional[str] = None,
        verbosity: int = 0,
        metric: str = "wmape",  # 'wmape' | 'mape' | 'rmse'
        horizons: int = 72,
        time_col: str = "datetime",
        target_col: str = "target",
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

        self._selected_feature_names: List[str] = []

    # ----------------- helpers ----------------- #
    def _agg_metric_over_horizons(
        self, y_true: np.ndarray, y_pred: np.ndarray, metric: str
    ) -> float:
        """
        Calcula el promedio de la métrica por horizonte.
        y_true, y_pred: shape (n, H)
        """
        if y_true.ndim != 2 or y_pred.ndim != 2:
            raise ValueError("Se espera y_true/y_pred con shape (n, H).")
        H = y_true.shape[1]
        vals = []
        for h in range(H):
            if metric == "wmape":
                vals.append(wmape(y_true[:, h], y_pred[:, h]))
            elif metric == "mape":
                vals.append(mape_safe(y_true[:, h], y_pred[:, h]))
            elif metric == "rmse":
                vals.append(rmse(y_true[:, h], y_pred[:, h]))
            else:
                raise ValueError("Métrica no soportada ('wmape'|'mape'|'rmse').")
        return float(np.mean(vals))

    def _load_selected_features(
        self, selected_json_or_list: Union[str, Path, List[str]]
    ) -> List[str]:
        """
        Acepta:
        - Ruta JSON con lista de strings
        - O directamente una lista de strings
        """
        if isinstance(selected_json_or_list, (list, tuple)):
            data = list(selected_json_or_list)
        else:
            raw = Path(selected_json_or_list).read_text(encoding="utf-8")
            data = json.loads(raw)

        if (
            not isinstance(data, list)
            or not data
            or not all(isinstance(x, str) for x in data)
        ):
            raise ValueError(
                "selected features debe ser una lista (o JSON de lista) de strings no vacía."
            )

        # Elimina duplicados preservando orden
        seen = set()
        out: List[str] = []
        for f in data:
            if f not in seen:
                seen.add(f)
                out.append(f)
        return out

    def _build_multioutput_targets(self, df: pd.DataFrame) -> np.ndarray:
        """
        Devuelve Y con shape (n-H, H) donde la col h es y(t+1+h-1).
        """
        y = df[self.target_col].values
        n = len(y)
        H = self.horizons
        if n <= H:
            raise ValueError(
                f"No hay suficientes filas ({n}) para construir horizontes ({H})."
            )
        Y = np.stack([y[i + 1 : n - H + i + 1] for i in range(H)], axis=1)
        return Y

    def _align_features_with_targets(
        self, df: pd.DataFrame, feature_cols: List[str]
    ) -> pd.DataFrame:
        """
        Recorta df a las primeras (n-H) filas y devuelve X solo con feature_cols.
        (Asume pipeline consistente; sin validaciones adicionales costosas.)
        """
        n = len(df)
        H = self.horizons
        if n <= H:
            raise ValueError(
                f"No hay suficientes filas ({n}) para recortar últimas {H} y alinear con Y."
            )
        X = df.iloc[: n - H].copy()
        X = X[feature_cols]
        return X

    def _build_objective(self, X_tr, Y_tr, X_val, Y_val):
        def objective(trial: optuna.Trial) -> float:
            params = {
                "n_estimators": trial.suggest_int("n_estimators", 150, 700),
                "max_depth": trial.suggest_int("max_depth", 5, 28),
                "min_samples_split": trial.suggest_int("min_samples_split", 2, 30),
                "min_samples_leaf": trial.suggest_int("min_samples_leaf", 1, 20),
                "max_features": trial.suggest_categorical(
                    "max_features", [1.0, "sqrt", "log2"]
                ),
                "bootstrap": trial.suggest_categorical("bootstrap", [True, False]),
                "random_state": self.random_state,
                "n_jobs": self.n_jobs,
                "verbose": self.verbosity,
            }
            model = RandomForestRegressor(**params)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                model.fit(X_tr, Y_tr)

            Yv_pred = model.predict(X_val)
            return self._agg_metric_over_horizons(Y_val, Yv_pred, self.metric)

        return objective

    # ----------------- API principal ----------------- #
    def fit_from_features_csv(
        self,
        features_csv: str | Path,
        selected_json_or_list: Union[str, Path, List[str]],
        save_model: bool = True,
    ) -> TrainResultMulti:
        """
        - Lee CSV con TODAS las columnas (feature engineering ya aplicado).
        - Lee lista de columnas seleccionadas (ruta JSON o lista).
        - Split temporal (train/val/test) vía DataPreparationService.
        - Construye Y multi-output y alinea X (recorta últimas H).
        - Optuna -> best_params; refit con train+val; test promedio sobre H.
        """
        # 1) Split temporal
        data_prep = DataPreparationService()
        train_df, val_df, test_df = data_prep.load_and_split(features_csv)

        # 2) Cargar columnas seleccionadas
        selected_cols = self._load_selected_features(selected_json_or_list)
        self._selected_feature_names = selected_cols

        # 3) Limpieza mínima (quita filas con NaN en selected_cols o target)
        def _clean(df: pd.DataFrame) -> pd.DataFrame:
            keep = [c for c in selected_cols if c in df.columns] + [self.target_col]
            return df.dropna(subset=keep).copy()

        train_df = _clean(train_df)
        val_df = _clean(val_df)
        test_df = _clean(test_df)

        # 4) X/Y por split
        Y_tr = self._build_multioutput_targets(train_df)
        X_tr = self._align_features_with_targets(train_df, selected_cols)

        Y_val = self._build_multioutput_targets(val_df)
        X_val = self._align_features_with_targets(val_df, selected_cols)

        Y_te = self._build_multioutput_targets(test_df)
        X_te = self._align_features_with_targets(test_df, selected_cols)

        # 5) Optuna
        study = optuna.create_study(
            direction="minimize", study_name=f"rf_multiout_{self.metric}"
        )
        study.optimize(
            self._build_objective(X_tr, Y_tr, X_val, Y_val),
            n_trials=self.n_trials,
            timeout=self.timeout,
            show_progress_bar=False,
        )
        best_params = study.best_params
        best_val_metric_mean = study.best_value

        # 6) Refit con train+val
        X_trval = pd.concat([X_tr, X_val], axis=0)
        Y_trval = np.vstack([Y_tr, Y_val])

        final_model = RandomForestRegressor(
            random_state=self.random_state,
            n_jobs=self.n_jobs,
            verbose=self.verbosity,
            **best_params,
        )
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            final_model.fit(X_trval, Y_trval)

        # 7) Evaluación (promedio sobre H)
        Yp = final_model.predict(X_te)
        test_rmse_mean = self._agg_metric_over_horizons(Y_te, Yp, metric="rmse")
        test_mape_mean = self._agg_metric_over_horizons(Y_te, Yp, metric="mape")
        test_wmape_mean = self._agg_metric_over_horizons(Y_te, Yp, metric="wmape")

        # 8) Guardado
        if save_model:
            out_path = Path(self.model_output_path or "models/rf_multioutput.pkl")
            out_path.parent.mkdir(parents=True, exist_ok=True)
            joblib.dump(
                {
                    "model": final_model,
                    "best_params": best_params,
                    "metrics": {
                        "selection_metric": self.metric,
                        f"val_{self.metric}_mean": float(best_val_metric_mean),
                        "test_rmse_mean": float(test_rmse_mean),
                        "test_mape_mean": float(test_mape_mean),
                        "test_wmape_mean": float(test_wmape_mean),
                    },
                    "selected_feature_names": list(X_tr.columns),
                    "target_horizons": self.horizons,
                    "time_col": self.time_col,
                    "target_col": self.target_col,
                },
                out_path,
            )

        return TrainResultMulti(
            model=final_model,
            best_params=best_params,
            metric=self.metric,
            val_metric_mean=float(best_val_metric_mean),
            test_rmse_mean=float(test_rmse_mean),
            test_mape_mean=float(test_mape_mean),
            test_wmape_mean=float(test_wmape_mean),
            study=study,
            selected_feature_names=list(X_tr.columns),
            horizons=self.horizons,
        )

    # ----------------- Inferencia ----------------- #
    def predict_next_h(
        self, model: RandomForestRegressor, last_row_df: pd.DataFrame
    ) -> np.ndarray:
        """
        Predice H horizontes de golpe a partir de UNA última fila con EXACTAMENTE
        las columnas de `self._selected_feature_names`. Devuelve np.ndarray (H,).
        """
        if not self._selected_feature_names:
            raise ValueError(
                "Entrena el servicio o asigna self._selected_feature_names antes de predecir."
            )
        X_pred = last_row_df[self._selected_feature_names]
        if X_pred.shape[0] != 1:
            X_pred = X_pred.tail(1)
        return model.predict(X_pred.values)[0]  # shape (H,)
