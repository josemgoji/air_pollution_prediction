import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Any, Optional, List

import pandas as pd
import numpy as np
import optuna
import joblib
from lightgbm import LGBMRegressor
import lightgbm as lgb  # para callbacks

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
    model: LGBMRegressor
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


class LightGBMRecursiveTrainingService:
    """
    Entrena un LGBMRegressor para one-step-ahead.
    Usa callbacks de LightGBM para early stopping (compatibles con versiones donde
    LGBMRegressor.fit no acepta early_stopping_rounds como argumento).
    """

    def __init__(
        self,
        random_state: int = 42,
        n_trials: int = 50,
        timeout: Optional[int] = None,
        n_jobs: int = -1,
        model_output_path: Optional[str] = None,
        verbosity: int = -1,  # LGBM silente
        metric: str = "wmape",
        time_col: str = "datetime",
        target_col: str = "target",
        country_holidays: str = "CO",
        early_stopping_rounds: int = 50,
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
        self.early_stopping_rounds = early_stopping_rounds
        self._feature_columns: List[str] = []

    # -------- Métrica externa --------
    def _get_metric_function(self):
        metric_functions = {"wmape": wmape, "mape": mape_safe, "rmse": rmse}
        if self.metric not in metric_functions:
            raise ValueError(
                f"Metric '{self.metric}' not supported. Available: {list(metric_functions.keys())}"
            )
        return metric_functions[self.metric]

    # -------- Helper: fit con callbacks --------
    def _fit_with_callbacks(self, model: LGBMRegressor, X_tr, y_tr, X_val, y_val):
        callbacks = []
        if self.early_stopping_rounds and self.early_stopping_rounds > 0:
            callbacks.append(
                lgb.early_stopping(self.early_stopping_rounds, verbose=False)
            )
        # silenciar logs internos; cambia -1 por un entero para ver logs cada N iteraciones
        callbacks.append(lgb.log_evaluation(-1))
        model.fit(
            X_tr,
            y_tr,
            eval_set=[(X_val, y_val)],
            callbacks=callbacks,
        )

    # -------- Optuna --------
    def _build_objective(self, X_tr, y_tr, X_val, y_val):
        metric_func = self._get_metric_function()

        # mapeo solo para logging interno de LGBM (no afecta selección externa)
        lgb_metric_map = {"wmape": "mape", "mape": "mape", "rmse": "rmse"}

        def objective(trial: optuna.Trial) -> float:
            params = {
                "objective": "regression",
                "metric": lgb_metric_map.get(self.metric, "mape"),
                "random_state": self.random_state,
                "n_jobs": self.n_jobs,
                "verbosity": self.verbosity,
                # hiperparámetros
                "n_estimators": trial.suggest_int("n_estimators", 400, 3000),
                "learning_rate": trial.suggest_float(
                    "learning_rate", 0.01, 0.2, log=True
                ),
                "max_depth": trial.suggest_int("max_depth", -1, 20),
                "num_leaves": trial.suggest_int("num_leaves", 15, 512),
                "min_child_samples": trial.suggest_int("min_child_samples", 5, 100),
                "min_split_gain": trial.suggest_float("min_split_gain", 0.0, 1.0),
                "reg_alpha": trial.suggest_float("reg_alpha", 0.0, 2.0),
                "reg_lambda": trial.suggest_float("reg_lambda", 0.0, 2.0),
                "subsample": trial.suggest_float("subsample", 0.6, 1.0),
                "colsample_bytree": trial.suggest_float("colsample_bytree", 0.6, 1.0),
            }

            model = LGBMRegressor(**params)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                self._fit_with_callbacks(model, X_tr, y_tr, X_val, y_val)

            y_val_pred = model.predict(
                X_val, num_iteration=getattr(model, "best_iteration_", None)
            )
            return float(metric_func(y_val, y_val_pred))

        return objective

    # -------- Entrenamiento (recibe feature_columns) --------
    def fit_from_features_csv(
        self,
        features_csv: str | Path,
        feature_columns: List[str],
        save_model: bool = True,
    ) -> TrainResultRecursive:
        data_prep = DataPreparationService()
        train_df, val_df, test_df = data_prep.load_and_split(features_csv)

        X_tr, y_tr = data_prep.prepare_features_and_target(train_df, self.target_col)
        X_val, y_val = data_prep.prepare_features_and_target(val_df, self.target_col)
        X_te, y_te = data_prep.prepare_features_and_target(test_df, self.target_col)

        cols = list(feature_columns)
        X_tr = X_tr[cols]
        X_val = X_val[cols]
        X_te = X_te[cols]
        self._feature_columns = cols

        study = optuna.create_study(
            direction="minimize", study_name=f"lgbm_rec_{self.metric}"
        )
        study.optimize(
            self._build_objective(X_tr, y_tr, X_val, y_val),
            n_trials=self.n_trials,
            timeout=self.timeout,
            show_progress_bar=False,
        )
        best_params = study.best_params
        best_val_metric = float(study.best_value)

        # Refit final en train+val SIN early stopping
        lgb_metric_map = {"wmape": "mape", "mape": "mape", "rmse": "rmse"}
        X_trval = pd.concat([X_tr, X_val], axis=0)
        y_trval = pd.concat([y_tr, y_val], axis=0)

        final_model = LGBMRegressor(
            objective="regression",
            metric=lgb_metric_map.get(self.metric, "mape"),
            random_state=self.random_state,
            n_jobs=self.n_jobs,
            verbosity=self.verbosity,
            **best_params,
        )
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            final_model.fit(X_trval, y_trval)

        # Evaluación one-step en test
        y_hat = final_model.predict(
            X_te, num_iteration=getattr(final_model, "best_iteration_", None)
        )
        test_rmse_ = float(rmse(y_te, y_hat))
        test_mape_ = float(mape_safe(y_te, y_hat))
        test_wmape_ = float(wmape(y_te, y_hat))

        if save_model:
            out_path = Path(self.model_output_path or "models/best_lgbm_recursive.pkl")
            out_path.parent.mkdir(parents=True, exist_ok=True)
            joblib.dump(
                {
                    "model": final_model,
                    "best_params": best_params,
                    "metrics": {
                        "selection_metric": self.metric,
                        f"val_{self.metric}": best_val_metric,
                        "test_rmse": test_rmse_,
                        "test_mape": test_mape_,
                        "test_wmape": test_wmape_,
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
            val_metric=best_val_metric,
            test_rmse=test_rmse_,
            test_mape=test_mape_,
            test_wmape=test_wmape_,
            study=study,
            feature_columns=self._feature_columns,
            target_col=self.target_col,
            time_col=self.time_col,
        )

    # -------- Predicción recursiva --------
    def predict_future(
        self,
        model: LGBMRegressor,
        history_df: pd.DataFrame,
        selected_cols: List[str],
        n_lags: int = 0,
        roll_windows: tuple = (),
        use_stl: bool = False,
        stl_period: int = 24,
        n_steps: int = 72,
        freq: str = "H",
    ) -> pd.DataFrame:
        hist = history_df.copy()
        hist[self.time_col] = pd.to_datetime(hist[self.time_col])
        hist = hist.sort_values(self.time_col).reset_index(drop=True)

        exog_cols = [
            c for c in hist.columns if c not in [self.time_col, self.target_col]
        ]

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

            new_raw = {self.time_col: future_dt, self.target_col: np.nan}
            for c in exog_cols:
                new_raw[c] = hist[c].iloc[-1]
            hist = pd.concat([hist, pd.DataFrame([new_raw])], ignore_index=True)

            fe = dt_tf.transform(hist)
            if lag_tf is not None:
                fe = lag_tf.transform(fe)
            if rol_tf is not None:
                fe = rol_tf.transform(fe)
            if use_stl:
                fe = stl_tf.transform(fe)

            X_pred = fe.iloc[[-1]][selected_cols].copy()
            X_pred = X_pred.fillna(0.0)

            y_hat = float(
                model.predict(
                    X_pred, num_iteration=getattr(model, "best_iteration_", None)
                )[0]
            )
            hist.loc[hist.index[-1], self.target_col] = y_hat

            preds.append(y_hat)
            times.append(future_dt)

        return pd.DataFrame({self.time_col: times, "target_pred": preds})
