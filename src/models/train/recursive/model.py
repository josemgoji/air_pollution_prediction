
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Any, Optional, List, Callable, Sequence

import numpy as np
import pandas as pd
import optuna
from sklearn.base import RegressorMixin

from src.utils.metrics import rmse, mape_safe, wmape
from src.services.data_preparation import DataPreparationService
from src.services.feature_engineering import (
    LagFeatures,
    RollingStats,
    STLFeatures,
    DateTimeFeatures,
)


# ============ Helpers exógenas ============


def _hold_last(hist: pd.DataFrame, col: str) -> float:
    """Mantiene el último valor observado de una columna exógena en hist."""
    if col in hist.columns and not hist[col].dropna().empty:
        return float(hist[col].dropna().iloc[-1])
    return 0.0


def _cumulative_metrics(
    y_true: np.ndarray, y_pred: np.ndarray
) -> Dict[str, List[float]]:
    """
    Métricas acumuladas por horizonte k=1..H:
    calcula la métrica usando los primeros k puntos (no promedia horizontes).
    """
    H = len(y_true)
    out = {"rmse": [], "mape": [], "wmape": []}
    for k in range(1, H + 1):
        yt = y_true[:k]
        yp = y_pred[:k]
        out["rmse"].append(float(rmse(yt, yp)))
        out["mape"].append(float(mape_safe(yt, yp)))
        out["wmape"].append(float(wmape(yt, yp)))
    return out


# ============ Resultados ============


@dataclass
class TrainResultRecursiveTuned:
    model: RegressorMixin
    best_params: Dict[str, Any]
    study: optuna.Study
    feature_columns: List[str]
    metric: str
    time_col: str
    target_col: str
    notes: Dict[str, Any]


# ============ Servicio ============


class GenericRecursiveTunedService:
    """
    - Tunea hiperparámetros con Optuna en VALIDACIÓN (one-step).
    - Reentrena con TRAIN+VAL.
    - Evalúa TEST de forma recursiva (todo el bloque), con métricas del tramo completo
      y métricas acumuladas por horizonte (1..H).
    - Recalcula DateTime/Lags/Rolling/STL en cada paso (sin fuga).
    """

    def __init__(
        self,
        *,
        time_col: str = "datetime",
        target_col: str = "target",
        metric: str = "wmape",  # métrica de selección/reporting: "wmape" | "mape" | "rmse"
        country_holidays: str = "CO",
        # ingeniería del target
        lags: Sequence[int] = tuple(range(1, 73)),
        roll_windows: Sequence[int] = (3, 6, 12, 24, 48, 72),
        use_stl: bool = True,
        stl_period: int = 24,
        # optuna
        n_trials: int = 40,
        timeout: Optional[int] = None,
        direction: str = "minimize",
        random_state: int = 42,
        n_jobs_model: int = -1,
        verbose_model: int = 0,
    ):
        self.time_col = time_col
        self.target_col = target_col
        self.metric = metric
        self.country_holidays = country_holidays
        self.lags = list(lags)
        self.roll_windows = list(roll_windows)
        self.use_stl = use_stl
        self.stl_period = stl_period

        self.n_trials = n_trials
        self.timeout = timeout
        self.direction = direction
        self.random_state = random_state
        self.n_jobs_model = n_jobs_model
        self.verbose_model = verbose_model

        self._feature_columns: List[str] = []

    # ---------- Métrica ----------
    def _get_metric_function(self):
        metric_functions = {"wmape": wmape, "mape": mape_safe, "rmse": rmse}
        if self.metric not in metric_functions:
            raise ValueError(
                f"Metric '{self.metric}' not supported. Available: {list(metric_functions.keys())}"
            )
        return metric_functions[self.metric]

    # ---------- Feature Engineering del TARGET ----------
    def _apply_target_feature_transforms(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Aplica: DateTimeFeatures -> LagFeatures -> RollingStats -> (opcional) STLFeatures
        con el mismo esquema que usas en tu pipeline.
        """
        fe = df.copy()

        fe = (
            DateTimeFeatures(
                time_col=self.time_col,
                country_holidays=self.country_holidays,
                drop_time_col=False,
            )
            .fit(fe, None)
            .transform(fe)
        )

        if len(self.lags) > 0:
            fe = (
                LagFeatures(target_col=self.target_col, lags=self.lags)
                .fit(fe, None)
                .transform(fe)
            )

        if len(self.roll_windows) > 0:
            fe = (
                RollingStats(
                    target_col=self.target_col, windows=tuple(self.roll_windows)
                )
                .fit(fe, None)
                .transform(fe)
            )

        fe = (
            STLFeatures(
                target_col=self.target_col, period=self.stl_period, enabled=self.use_stl
            )
            .fit(fe, None)
            .transform(fe)
        )
        return fe

    # ---------- Tuning con Optuna (en VALIDACIÓN one-step) ----------
    def _build_objective(
        self,
        X_tr: pd.DataFrame,
        y_tr: pd.Series,
        X_val: pd.DataFrame,
        y_val: pd.Series,
        estimator_builder: Optional[Callable[[optuna.Trial], RegressorMixin]],
    ):
        metric_func = self._get_metric_function()

        # builder por defecto: RandomForest
        def default_builder(trial: optuna.Trial) -> RegressorMixin:
            from sklearn.ensemble import RandomForestRegressor

            return RandomForestRegressor(
                n_estimators=trial.suggest_int("n_estimators", 200, 900),
                max_depth=trial.suggest_int("max_depth", 6, 28),
                min_samples_split=trial.suggest_int("min_samples_split", 2, 30),
                min_samples_leaf=trial.suggest_int("min_samples_leaf", 1, 20),
                max_features=trial.suggest_categorical(
                    "max_features", [1.0, "sqrt", "log2"]
                ),
                bootstrap=trial.suggest_categorical("bootstrap", [True, False]),
                random_state=self.random_state,
                n_jobs=self.n_jobs_model,
                verbose=self.verbose_model,
            )

        builder = estimator_builder or default_builder

        def objective(trial: optuna.Trial) -> float:
            model = builder(trial)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                model.fit(X_tr, y_tr)
            yv_pred = model.predict(X_val)
            return float(
                metric_func(
                    y_val.to_numpy(dtype=float), np.asarray(yv_pred, dtype=float)
                )
            )

        return objective

    # ---------- FIT + TUNE ----------
    def fit_with_optuna(
        self,
        *,
        features_csv: str | Path,
        feature_columns: List[str],
        estimator_builder: Optional[Callable[[optuna.Trial], RegressorMixin]] = None,
        study_name: Optional[str] = None,
        save_artifact_path: Optional[str | Path] = None,
    ) -> TrainResultRecursiveTuned:
        """
        - Carga train/val/test con DataPreparationService.
        - Tunea en VALIDACIÓN (one-step) con las columnas EXACTAS que indiques.
        - Reentrena con TRAIN+VAL y devuelve el modelo final listo para inferencia recursiva en TEST.
        """
        data_prep = DataPreparationService()
        train_df, val_df, test_df = data_prep.load_and_split(features_csv)

        X_tr, y_tr = data_prep.prepare_features_and_target(train_df, self.target_col)
        X_val, y_val = data_prep.prepare_features_and_target(val_df, self.target_col)

        cols = list(feature_columns)
        X_tr = X_tr[cols]
        X_val = X_val[cols]
        self._feature_columns = cols

        # Optuna
        study = optuna.create_study(
            direction=self.direction,
            study_name=study_name or f"recursive_tuned_{self.metric}",
        )
        study.optimize(
            self._build_objective(X_tr, y_tr, X_val, y_val, estimator_builder),
            n_trials=self.n_trials,
            timeout=self.timeout,
            show_progress_bar=False,
        )
        best_params = study.best_params

        # Reconstruir el mejor estimador
        if estimator_builder is not None:
            # Reconstruye usando trial-agnostic: crea un "fake trial-like" dict -> kwargs
            # Asumimos que el builder extrae params del trial; aquí creamos desde best_params si el builder lo permite.
            # Si tu builder necesita obligatoriamente `trial`, puedes también pasar un builder_alt_from_params().
            # Para generalidad, intentamos un fallback genérico:
            best_model = estimator_builder(optuna.trial.FixedTrial(best_params))
        else:
            from sklearn.ensemble import RandomForestRegressor

            best_model = RandomForestRegressor(
                **best_params,
                random_state=self.random_state,
                n_jobs=self.n_jobs_model,
                verbose=self.verbose_model,
            )

        # Refit con TRAIN+VAL
        X_trval = pd.concat([X_tr, X_val], axis=0)
        y_trval = pd.concat([y_tr, y_val], axis=0)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            best_model.fit(X_trval, y_trval)

        # Guardar artefacto opcional
        if save_artifact_path:
            out_path = Path(save_artifact_path)
            out_path.parent.mkdir(parents=True, exist_ok=True)
            from joblib import dump

            dump(
                {
                    "model": best_model,
                    "best_params": best_params,
                    "study_best_value": float(study.best_value),
                    "feature_columns": self._feature_columns,
                    "time_col": self.time_col,
                    "target_col": self.target_col,
                    "lags": self.lags,
                    "roll_windows": self.roll_windows,
                    "use_stl": self.use_stl,
                    "stl_period": self.stl_period,
                },
                out_path,
            )

        return TrainResultRecursiveTuned(
            model=best_model,
            best_params=best_params,
            study=study,
            feature_columns=self._feature_columns,
            metric=self.metric,
            time_col=self.time_col,
            target_col=self.target_col,
            notes={"val_best_value": float(study.best_value)},
        )

    # ---------- Evaluación recursiva en TEST + trazabilidad por horizonte ----------
    def evaluate_recursive_on_test(
        self,
        *,
        features_csv: str | Path,
        trained_model: RegressorMixin,
        feature_columns: List[str],
        # Exógenas desconocidas a futuro (si quieres usarlas)
        unknown_future_cols: Sequence[str] = (),
        scenario_generators: Optional[
            Dict[str, Callable[[pd.DataFrame, int, pd.Timestamp], float]]
        ] = None,
        # Arrancar la recursión desde el final de TRAIN (default) o desde TRAIN+VAL si prefieres
        start_from_train_plus_val: bool = False,
    ) -> Dict[str, Any]:
        """
        Predice TODO TEST de manera recursiva (paso a paso) y calcula:
        - Métrica del bloque completo.
        - Métricas acumuladas por horizonte (1..H).
        Devuelve también el DataFrame con predicciones alineado con verdad.
        """
        scenario_generators = scenario_generators or {}

        data_prep = DataPreparationService()
        train_df, val_df, test_df = data_prep.load_and_split(features_csv)

        # Hist inicial
        hist = (
            pd.concat([train_df, val_df], axis=0)
            if start_from_train_plus_val
            else train_df
        ).copy()
        hist = hist.sort_values(self.time_col).reset_index(drop=True)

        test_sorted = test_df.copy().sort_values(self.time_col).reset_index(drop=True)

        # Exógenas históricas (todas menos tiempo/target)
        exog_hist_cols = [
            c for c in hist.columns if c not in [self.time_col, self.target_col]
        ]
        test_exog_cols = [
            c for c in test_sorted.columns if c not in [self.time_col, self.target_col]
        ]

        unknown_in_use = list(unknown_future_cols)

        preds: List[float] = []
        times: List[pd.Timestamp] = []

        for i in range(len(test_sorted)):
            row_test = test_sorted.iloc[i]
            future_dt = pd.to_datetime(row_test[self.time_col])

            # 1) Fila futura con conocidas (de test) y desconocidas (escenario/hold-last)
            new_row: Dict[str, Any] = {
                self.time_col: future_dt,
                self.target_col: np.nan,
            }

            # conocidas (si existe en test -> usar ese valor; si no -> hold-last histórico)
            for col in exog_hist_cols:
                if col in test_exog_cols:
                    new_row[col] = row_test[col]
                else:
                    new_row[col] = _hold_last(hist, col)

            # unknown explícitas
            for col in unknown_in_use:
                gen = scenario_generators.get(col)
                if gen is not None:
                    new_row[col] = float(gen(hist, i + 1, future_dt))
                else:
                    new_row[col] = _hold_last(hist, col)

            # anexar a histórico
            hist = pd.concat([hist, pd.DataFrame([new_row])], ignore_index=True)

            # 2) Recalcular features del target sobre TODO hist extendido
            fe_all = self._apply_target_feature_transforms(hist)

            # 3) Alinear EXACTAMENTE a las columnas del modelo (rellena faltantes con 0.0)
            X_last = (
                fe_all.iloc[[-1]]
                .reindex(columns=feature_columns, fill_value=0.0)
                .astype(float)
            )

            # 4) Predecir y realimentar
            y_hat = float(trained_model.predict(X_last)[0])
            hist.loc[hist.index[-1], self.target_col] = y_hat

            preds.append(y_hat)
            times.append(future_dt)

        # Construir DF de predicciones y alinear con verdad test
        pred_df = pd.DataFrame({self.time_col: times, "target_pred": preds})
        merged = pd.merge(
            pred_df,
            test_sorted[[self.time_col, self.target_col]],
            on=self.time_col,
            how="inner",
        )

        y_true = merged[self.target_col].to_numpy(dtype=float)
        y_pred = merged["target_pred"].to_numpy(dtype=float)

        # Métrica del tramo completo
        metric_func = self._get_metric_function()
        metrics_block = {
            "rmse": float(rmse(y_true, y_pred)),
            "mape": float(mape_safe(y_true, y_pred)),
            "wmape": float(wmape(y_true, y_pred)),
            self.metric: float(metric_func(y_true, y_pred)),
            "n_points": int(len(merged)),
        }

        # Métricas acumuladas por horizonte 1..H (trazabilidad)
        cumulative = _cumulative_metrics(
            y_true, y_pred
        )  # dict con listas rmse/mape/wmape

        return {
            "metrics_block": metrics_block,  # métricas de TODO el tramo test
            "cumulative_by_h": cumulative,  # métricas acumuladas por k=1..H
            "predictions": merged,  # [time_col, target_pred, target]
            "feature_columns": feature_columns,
            "time_col": self.time_col,
            "target_col": self.target_col,
        }
