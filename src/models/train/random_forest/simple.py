import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Any, Optional, List

import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestRegressor
import optuna
import joblib

from src.utils.metrics import rmse, mape_safe, wmape
from src.services.data_preparation import DataPreparationService
from src.services.feature_engineering import (
    LagFeatures,
    RollingStats,
    STLFeatures,
    DateTimeFeatures,
)


@dataclass
class TrainResultRecursive:
    model: RandomForestRegressor
    best_params: Dict[str, Any]
    metric: str
    val_metric: float
    test_rmse: float
    test_mape: float
    test_wmape: float
    study: optuna.Study
    feature_columns: List[str]
    target_col: str
    time_col: str


class RandomForestRecursiveTrainingService:
    """
    Entrena un RandomForestRegressor para one-step-ahead.
    `predict_future` proyecta H pasos recursivamente recalculando DateTime/Lags/Rollings/STL
    con el mismo esquema del entrenamiento y filtrando exactamente a `selected_cols`.
    No hay detección automática de columnas: tú controlas `feature_columns` y `selected_cols`.
    """

    def __init__(
        self,
        random_state: int = 42,
        n_trials: int = 50,
        timeout: Optional[int] = None,
        n_jobs: int = -1,
        model_output_path: Optional[str] = None,
        verbosity: int = 0,
        metric: str = "wmape",
        time_col: str = "datetime",
        target_col: str = "target",
        country_holidays: str = "CO",
    ):
        self.random_state = random_state
        self.n_trials = n_trials
        self.timeout = timeout
        self.n_jobs = n_jobs
        self.model_output_path = model_output_path
        self.verbosity = verbosity
        self.metric = metric
        self.time_col = time_col
        self.target_col = target_col
        self.country_holidays = country_holidays
        self._feature_columns: List[str] = []

    # -------- Métrica --------
    def _get_metric_function(self):
        metric_functions = {"wmape": wmape, "mape": mape_safe, "rmse": rmse}
        if self.metric not in metric_functions:
            raise ValueError(
                f"Metric '{self.metric}' not supported. Available: {list(metric_functions.keys())}"
            )
        return metric_functions[self.metric]

    # -------- Optuna --------
    def _build_objective(self, X_tr, y_tr, X_val, y_val):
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
                model.fit(X_tr, y_tr)

            y_val_pred = model.predict(X_val)
            metric_func = self._get_metric_function()
            return metric_func(y_val, y_val_pred)

        return objective

    # -------- Entrenamiento (siempre recibiendo feature_columns) --------
    def fit_from_features_csv(
        self,
        features_csv: str | Path,
        feature_columns: List[str],  # SIEMPRE las pasas tú
        save_model: bool = True,
    ) -> TrainResultRecursive:
        """
        Entrena one-step-ahead usando EXACTAMENTE las columnas pasadas en `feature_columns`.
        Se asume pipeline consistente (sin chequeos adicionales).
        """
        data_prep = DataPreparationService()
        train_df, val_df, test_df = data_prep.load_and_split(features_csv)

        X_tr, y_tr = data_prep.prepare_features_and_target(train_df, self.target_col)
        X_val, y_val = data_prep.prepare_features_and_target(val_df, self.target_col)
        X_te, y_te = data_prep.prepare_features_and_target(test_df, self.target_col)

        # Usar directamente tus columnas
        cols = list(feature_columns)
        X_tr = X_tr[cols]
        X_val = X_val[cols]
        X_te = X_te[cols]

        # Guardar columnas para uso posterior
        self._feature_columns = cols

        # Optuna
        study = optuna.create_study(
            direction="minimize", study_name=f"rf_rec_{self.metric}"
        )
        study.optimize(
            self._build_objective(X_tr, y_tr, X_val, y_val),
            n_trials=self.n_trials,
            timeout=self.timeout,
            show_progress_bar=False,
        )
        best_params = study.best_params
        best_val_metric = study.best_value

        # Refit con train+val
        X_trval = pd.concat([X_tr, X_val], axis=0)
        y_trval = pd.concat([y_tr, y_val], axis=0)

        final_model = RandomForestRegressor(
            random_state=self.random_state,
            n_jobs=self.n_jobs,
            verbose=self.verbosity,
            **best_params,
        )
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            final_model.fit(X_trval, y_trval)

        # Evaluación one-step en test
        y_hat = final_model.predict(X_te)
        test_rmse_ = rmse(y_te, y_hat)
        test_mape_ = mape_safe(y_te, y_hat)
        test_wmape_ = wmape(y_te, y_hat)

        if save_model:
            out_path = Path(self.model_output_path or "models/best_rf_recursive.pkl")
            out_path.parent.mkdir(parents=True, exist_ok=True)
            joblib.dump(
                {
                    "model": final_model,
                    "best_params": best_params,
                    "metrics": {
                        "selection_metric": self.metric,
                        f"val_{self.metric}": float(best_val_metric),
                        "test_rmse": float(test_rmse_),
                        "test_mape": float(test_mape_),
                        "test_wmape": float(test_wmape_),
                    },
                    "feature_columns": self._feature_columns,
                    "time_col": self.time_col,
                    "target_col": self.target_col,
                },
                out_path,
            )

        return TrainResultRecursive(
            model=final_model,
            best_params=best_params,
            metric=self.metric,
            val_metric=float(best_val_metric),
            test_rmse=float(test_rmse_),
            test_mape=float(test_mape_),
            test_wmape=float(test_wmape_),
            study=study,
            feature_columns=self._feature_columns,
            target_col=self.target_col,
            time_col=self.time_col,
        )

    # -------- Predicción recursiva (re-usa tus transformadores) --------
    def predict_future(
        self,
        model: RandomForestRegressor,
        history_df: pd.DataFrame,  # histórico con [self.time_col, self.target_col] (+ exógenas si tienes)
        selected_cols: List[
            str
        ],  # columnas EXACTAS que usa el modelo (feature selection)
        n_lags: int = 0,  # número de lags (si 0, no se generan)
        roll_windows: tuple = (),  # p.ej. (3,6,12,24,48,72); vacío -> no rolling
        use_stl: bool = False,  # True si en selected_cols hay columnas STL
        stl_period: int = 24,
        n_steps: int = 72,
        freq: str = "H",
    ) -> pd.DataFrame:
        """
        Proyecta n_steps hacia adelante reusando tus transformadores:
        DateTimeFeatures -> LagFeatures(n_lags) -> RollingStats(roll_windows) -> (opcional) STLFeatures.
        Se asume pipeline consistente (sin validaciones adicionales).
        """
        hist = history_df.copy()
        hist[self.time_col] = pd.to_datetime(hist[self.time_col])
        hist = hist.sort_values(self.time_col).reset_index(drop=True)

        # Exógenas = cualquier columna distinta a tiempo/target (se forward-fillean al futuro)
        exog_cols = [
            c for c in hist.columns if c not in [self.time_col, self.target_col]
        ]

        # Instancia EXACTA de tus transformadores
        dt_tf = DateTimeFeatures(
            time_col=self.time_col,
            country_holidays=self.country_holidays,
            drop_time_col=False,
        )
        lag_tf = (
            LagFeatures(target_col=self.target_col, lags=range(1, n_lags + 1))
            if n_lags > 0
            else None
        )
        rol_tf = (
            RollingStats(target_col=self.target_col, windows=roll_windows)
            if len(roll_windows) > 0
            else None
        )
        stl_tf = STLFeatures(
            target_col=self.target_col, period=stl_period, enabled=use_stl
        )

        offset = pd.tseries.frequencies.to_offset(freq)
        base_dt = hist[self.time_col].iloc[-1]

        preds, times = [], []

        for step in range(1, n_steps + 1):
            future_dt = base_dt + offset * step

            # 1) Fila futura "en crudo": target NaN; exógenas = último valor conocido
            new_raw = {self.time_col: future_dt, self.target_col: np.nan}
            for c in exog_cols:
                new_raw[c] = hist[c].iloc[-1]
            hist = pd.concat([hist, pd.DataFrame([new_raw])], ignore_index=True)

            # 2) Re-aplicar transformadores a TODO el hist (sin recortes ni dropna)
            fe = dt_tf.transform(hist)
            if lag_tf is not None:
                fe = lag_tf.transform(fe)
            if rol_tf is not None:
                fe = rol_tf.transform(fe)
            if use_stl:
                fe = stl_tf.transform(fe)

            # 3) Tomar la última fila transformada (futuro), alinear a selected_cols
            X_pred = fe.iloc[[-1]][selected_cols].copy()
            X_pred = X_pred.fillna(0.0)  # relleno simple para primeros pasos

            # 4) Predecir y escribir la predicción en el histórico
            y_hat = float(model.predict(X_pred)[0])
            hist.loc[hist.index[-1], self.target_col] = y_hat

            preds.append(y_hat)
            times.append(future_dt)

        return pd.DataFrame({self.time_col: times, "target_pred": preds})
