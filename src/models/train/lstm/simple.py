# src/models/train/lstm/recursive.py
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Any, Optional, List, Tuple

import json
import numpy as np
import pandas as pd
import joblib
import optuna

# --- TensorFlow / Keras ---
try:
    import tensorflow as tf
    from tensorflow.keras import layers, models, callbacks, optimizers
except Exception as e:
    raise ImportError(
        "TensorFlow/Keras no está instalado. Instala con: pip install tensorflow"
    ) from e

from sklearn.preprocessing import StandardScaler

from src.utils.metrics import rmse, mape_safe, wmape
from src.services.data_preparation import DataPreparationService
from src.services.feature_engineering import (
    DateTimeFeatures,  # opcional en predict_future
)


# =============================
# Resultado
# =============================
@dataclass
class TrainResultRecursiveLSTM:
    model_path: str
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
    lookback: int
    scalers_path: Optional[str]


# =============================
# Servicio LSTM One-step (recursivo)
# =============================
class LSTMRecursiveTrainingService:
    """
    Entrena una LSTM para predicción one-step-ahead.
    Luego permite pronosticar múltiples pasos por realimentación (recursivo).
    """

    def __init__(
        self,
        random_state: int = 42,
        n_trials: int = 40,
        timeout: Optional[int] = None,
        model_output_path: Optional[str] = None,  # .keras
        verbosity: int = 0,  # 0: silente, 1: barra Keras
        metric: str = "wmape",  # "wmape" | "mape" | "rmse"
        time_col: str = "datetime",
        target_col: str = "target",
        # calendario (solo si usas DateTimeFeatures en predict_future)
        country_holidays: str = "CO",
        # entrenamiento
        max_epochs: int = 10,
        early_stopping_patience: int = 10,
        # escalado
        scale_features: bool = True,
        scale_target: bool = True,
        # búsqueda lookback y demás hp
        lookback_min: int = 24,
        lookback_max: int = 96,
        batch_min: int = 32,
        batch_max: int = 256,
    ):
        self.random_state = random_state
        self.n_trials = n_trials
        self.timeout = timeout
        self.model_output_path = model_output_path
        self.verbosity = verbosity
        self.metric = metric
        self.time_col = time_col
        self.target_col = target_col
        self.country_holidays = country_holidays
        self.max_epochs = max_epochs
        self.early_stopping_patience = early_stopping_patience
        self.scale_features = scale_features
        self.scale_target = scale_target
        self.lookback_min = lookback_min
        self.lookback_max = lookback_max
        self.batch_min = batch_min
        self.batch_max = batch_max

        self._feature_columns: List[str] = []
        self._n_features: int = 0

        # reproducibilidad
        tf.keras.utils.set_random_seed(self.random_state)

    # -------- Métrica externa --------
    def _get_metric_function(self):
        metric_functions = {"wmape": wmape, "mape": mape_safe, "rmse": rmse}
        if self.metric not in metric_functions:
            raise ValueError(
                f"Metric '{self.metric}' not supported. Available: {list(metric_functions.keys())}"
            )
        return metric_functions[self.metric]

    # -------- Secuencias X(3D) y y(1D) one-step --------
    def _make_sequences(
        self, X_df: pd.DataFrame, y_ser: pd.Series, lookback: int
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Crea:
          X: (N, lookback, F) con ventanas de features
          y: (N,)  con y_{t+1} (one-step)
        """
        Xvals = X_df.to_numpy(dtype=float)
        yvals = y_ser.to_numpy(dtype=float)

        n = len(X_df)
        L = lookback
        if n <= L:
            raise ValueError(
                f"Datos insuficientes para lookback={L}. Filas disponibles={n}."
            )

        seq_X, seq_y = [], []
        # ventana termina en i, target en i+1
        for i in range(L - 1, n - 1):
            xw = Xvals[i - L + 1 : i + 1, :]
            yt = yvals[i + 1]
            if np.any(np.isnan(xw)) or np.isnan(yt):
                continue
            seq_X.append(xw)
            seq_y.append(yt)

        return np.asarray(seq_X, dtype=float), np.asarray(seq_y, dtype=float)

    # -------- Escalado --------
    def _fit_scalers(
        self, X_df: pd.DataFrame, y_ser: pd.Series
    ) -> Tuple[Optional[StandardScaler], Optional[StandardScaler]]:
        feat_scaler = StandardScaler() if self.scale_features else None
        y_scaler = StandardScaler() if self.scale_target else None

        if feat_scaler is not None:
            feat_scaler.fit(X_df.to_numpy(dtype=float))
        if y_scaler is not None:
            y_scaler.fit(y_ser.to_numpy(dtype=float).reshape(-1, 1))

        return feat_scaler, y_scaler

    def _apply_scalers(
        self,
        X_df: pd.DataFrame,
        y_ser: pd.Series,
        feat_scaler: Optional[StandardScaler],
        y_scaler: Optional[StandardScaler],
    ) -> Tuple[pd.DataFrame, pd.Series]:
        Xs = X_df.copy()
        ys = y_ser.copy()
        if feat_scaler is not None:
            Xs.loc[:, :] = feat_scaler.transform(Xs.to_numpy(dtype=float))
        if y_scaler is not None:
            ys = pd.Series(
                y_scaler.transform(ys.to_numpy(dtype=float).reshape(-1, 1)).reshape(-1),
                index=ys.index,
                name=ys.name,
            )
        return Xs, ys

    # -------- Modelo Keras --------
    def _build_model(
        self,
        n_features: int,
        lookback: int,
        units1: int,
        units2: int,
        dropout: float,
        lr: float,
    ) -> tf.keras.Model:
        m = models.Sequential(name="lstm_recursive_onestep")
        m.add(layers.Input(shape=(lookback, n_features)))
        m.add(layers.LSTM(units1, return_sequences=(units2 > 0)))
        if units2 > 0:
            m.add(layers.Dropout(dropout))
            m.add(layers.LSTM(units2, return_sequences=False))
        m.add(layers.Dropout(dropout))
        m.add(layers.Dense(64, activation="relu"))
        m.add(layers.Dense(1, activation="linear"))

        opt = optimizers.Adam(learning_rate=lr)
        m.compile(optimizer=opt, loss="mse")
        return m

    # -------- Objetivo Optuna --------
    def _build_objective(
        self,
        X_tr_df: pd.DataFrame, y_tr_ser: pd.Series,
        X_val_df: pd.DataFrame, y_val_ser: pd.Series,
    ):
        metric_func = self._get_metric_function()

        def objective(trial: optuna.Trial) -> float:
            lookback = trial.suggest_int("lookback", self.lookback_min, self.lookback_max, step=8)
            units1 = trial.suggest_int("units1", 32, 256, step=32)
            units2 = trial.suggest_int("units2", 0, 128, step=32)  # 0 = sin segunda capa
            dropout = trial.suggest_float("dropout", 0.0, 0.5)
            lr = trial.suggest_float("lr", 1e-4, 5e-3, log=True)
            batch_size = trial.suggest_int("batch_size", self.batch_min, self.batch_max, step=32)
            epochs = trial.suggest_int("epochs", 5, self.max_epochs, step=1)

            # construir secuencias para este lookback
            X_tr, y_tr = self._make_sequences(X_tr_df, y_tr_ser, lookback)
            X_val, y_val = self._make_sequences(X_val_df, y_val_ser, lookback)

            model = self._build_model(
                n_features=X_tr.shape[2],
                lookback=lookback,
                units1=units1,
                units2=units2,
                dropout=dropout,
                lr=lr,
            )

            es = callbacks.EarlyStopping(
                monitor="val_loss",
                patience=self.early_stopping_patience,
                restore_best_weights=True,
                verbose=0,
            )

            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                model.fit(
                    X_tr, y_tr,
                    validation_data=(X_val, y_val),
                    epochs=epochs,
                    batch_size=batch_size,
                    verbose=0,
                    shuffle=False,
                    callbacks=[es],
                )

            # predicción en validación y métrica seleccionada
            y_hat_val = model.predict(X_val, verbose=0).reshape(-1)
            return float(metric_func(y_val, y_hat_val))

        return objective

    # -------- Entrenamiento --------
    def fit_from_features_csv(
        self,
        features_csv: str | Path,
        feature_columns: List[str],
        save_model: bool = True,
    ) -> TrainResultRecursiveLSTM:
        data_prep = DataPreparationService()
        train_df, val_df, test_df = data_prep.load_and_split(features_csv)

        # tu helper para separar X/y (luego filtramos columnas)
        X_tr_df, y_tr_ser = data_prep.prepare_features_and_target(train_df, self.target_col)
        X_val_df, y_val_ser = data_prep.prepare_features_and_target(val_df, self.target_col)
        X_te_df, y_te_ser = data_prep.prepare_features_and_target(test_df, self.target_col)

        cols = list(feature_columns)
        X_tr_df = X_tr_df[cols].copy()
        X_val_df = X_val_df[cols].copy()
        X_te_df = X_te_df[cols].copy()
        self._feature_columns = cols
        self._n_features = len(cols)

        # escalado fit en train; transform en val/test
        feat_scaler, y_scaler = self._fit_scalers(X_tr_df, y_tr_ser)
        X_tr_s, y_tr_s = self._apply_scalers(X_tr_df, y_tr_ser, feat_scaler, y_scaler)
        X_val_s, y_val_s = self._apply_scalers(X_val_df, y_val_ser, feat_scaler, y_scaler)
        X_te_s,  y_te_s  = self._apply_scalers(X_te_df,  y_te_ser,  feat_scaler, y_scaler)

        # estudio optuna
        study = optuna.create_study(direction="minimize", study_name=f"lstm_rec_{self.metric}")
        study.optimize(
            self._build_objective(X_tr_s, y_tr_s, X_val_s, y_val_s),
            n_trials=self.n_trials,
            timeout=self.timeout,
            show_progress_bar=False,
        )
        best_params = study.best_params
        best_val_metric = float(study.best_value)
        best_lookback = int(best_params["lookback"])

        # refit final en train+val con mejores hp
        X_tr, y_tr = self._make_sequences(
            pd.concat([X_tr_s, X_val_s], axis=0),
            pd.concat([y_tr_s, y_val_s], axis=0),
            best_lookback,
        )

        units1 = int(best_params.get("units1", 128))
        units2 = int(best_params.get("units2", 0))
        dropout = float(best_params.get("dropout", 0.2))
        lr = float(best_params.get("lr", 1e-3))
        batch_size = int(best_params.get("batch_size", 64))
        epochs = int(best_params.get("epochs", 80))

        final_model = self._build_model(
            n_features=self._n_features,
            lookback=best_lookback,
            units1=units1,
            units2=units2,
            dropout=dropout,
            lr=lr,
        )

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            final_model.fit(
                X_tr, y_tr,
                epochs=epochs,
                batch_size=batch_size,
                verbose=0 if self.verbosity == 0 else 1,
                shuffle=False,
            )

        # evaluación one-step en test (con el lookback óptimo)
        X_te_seq, y_te_seq = self._make_sequences(X_te_s, y_te_s, best_lookback)
        y_hat_te_scaled = final_model.predict(X_te_seq, verbose=0).reshape(-1)

        # inversa de y si corresponde
        if self.scale_target and isinstance(y_scaler, StandardScaler):
            y_te_inv = y_scaler.inverse_transform(y_te_seq.reshape(-1, 1)).reshape(-1)
            y_hat_inv = y_scaler.inverse_transform(y_hat_te_scaled.reshape(-1, 1)).reshape(-1)
        else:
            y_te_inv = y_te_seq
            y_hat_inv = y_hat_te_scaled

        test_rmse_ = float(rmse(y_te_inv, y_hat_inv))
        test_mape_ = float(mape_safe(y_te_inv, y_hat_inv))
        test_wmape_ = float(wmape(y_te_inv, y_hat_inv))

        # guardado
        model_path = self.model_output_path or "models/lstm_recursive.keras"
        model_path = str(Path(model_path))
        scalers_path = None

        if save_model:
            out_path = Path(model_path)
            out_path.parent.mkdir(parents=True, exist_ok=True)
            final_model.save(out_path)

            scalers_path = str(out_path.with_suffix(".scalers.pkl"))
            joblib.dump(
                {
                    "feature_scaler": feat_scaler,
                    "target_scaler": y_scaler,
                    "feature_columns": self._feature_columns,
                    "lookback": best_lookback,
                    "time_col": self.time_col,
                    "target_col": self.target_col,
                },
                scalers_path,
            )

            meta_path = out_path.with_suffix(".meta.pkl")
            joblib.dump(
                {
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
                    "lookback": best_lookback,
                    "model_path": model_path,
                    "scalers_path": scalers_path,
                },
                meta_path,
            )

        return TrainResultRecursiveLSTM(
            model_path=model_path,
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
            lookback=best_lookback,
            scalers_path=scalers_path,
        )

    # -------- Predicción recursiva (multi-step) --------
    def predict_future(
        self,
        model: tf.keras.Model,
        history_df: pd.DataFrame,
        selected_cols: List[str],
        lookback: int,
        scalers: Dict[str, Any],  # {"feature_scaler":..., "target_scaler":...}
        n_steps: int = 72,
        freq: str = "H",
        use_calendar_features: bool = False,
    ) -> pd.DataFrame:
        """
        Genera n_steps pronósticos usando el modelo one-step.
        Mantiene exógenas constantes (último valor) y actualiza campos de calendario si se pide.
        """
        hist = history_df.copy()
        hist[self.time_col] = pd.to_datetime(hist[self.time_col])
        hist = hist.sort_values(self.time_col).reset_index(drop=True)

        # escalers
        feat_scaler: Optional[StandardScaler] = scalers.get("feature_scaler")
        y_scaler: Optional[StandardScaler] = scalers.get("target_scaler")

        # columnas
        cols = list(selected_cols)
        if any(c not in hist.columns for c in cols):
            missing = [c for c in cols if c not in hist.columns]
            raise ValueError(f"Faltan columnas en history_df: {missing}")

        # calendario opcional
        dt_tf = None
        if use_calendar_features:
            dt_tf = DateTimeFeatures(
                time_col=self.time_col,
                country_holidays=self.country_holidays,
                drop_time_col=False,
            )

        # offset temporal
        offset = pd.tseries.frequencies.to_offset(freq)
        base_dt = hist[self.time_col].iloc[-1]

        preds, times = [], []

        # loop recursivo
        for step in range(1, n_steps + 1):
            future_dt = base_dt + offset * step

            # si hay features de fecha, recomputarlas
            if dt_tf is not None:
                tmp = dt_tf.transform(hist[[self.time_col]].copy())
                if any(c not in hist.columns for c in tmp.columns if c != self.time_col):
                    # añade las columnas nuevas solo la primera vez
                    for c in tmp.columns:
                        if c == self.time_col:
                            continue
                        if c not in hist.columns:
                            hist[c] = tmp[c].iloc[-1]

            # construir fila futura (manteniendo exógenas constantes = último valor)
            new_row = {self.time_col: future_dt, self.target_col: np.nan}
            for c in cols:
                if c in (self.time_col, self.target_col):
                    continue
                if c in hist.columns:
                    new_row[c] = hist[c].iloc[-1]
            hist = pd.concat([hist, pd.DataFrame([new_row])], ignore_index=True)

            # extraer ventana lookback
            if len(hist) < lookback:
                raise ValueError("history_df no tiene suficientes filas para el lookback especificado.")
            X_win_df = hist.iloc[-lookback:].copy()

            # recalcular features de calendario en toda la ventana si aplica
            if dt_tf is not None:
                tmp_full = dt_tf.transform(X_win_df[[self.time_col]].copy())
                for c in tmp_full.columns:
                    if c == self.time_col:
                        continue
                    X_win_df[c] = tmp_full[c].values

            # seleccionar columnas (asegurar todas existen)
            X_win_df = X_win_df[cols].copy()

            # escalado features
            X_win_np = X_win_df.to_numpy(dtype=float)
            if feat_scaler is not None:
                X_win_np = feat_scaler.transform(X_win_np)

            # dar forma (1, lookback, F)
            X_win = X_win_np.reshape(1, lookback, -1)

            # predecir y_{t+1} escalarizado
            yhat_scaled = float(model.predict(X_win, verbose=0).reshape(-1)[0])

            # inversa y_hat si corresponde
            if y_scaler is not None:
                yhat = float(y_scaler.inverse_transform(np.array(yhat_scaled).reshape(1, -1))[0, 0])
            else:
                yhat = yhat_scaled

            # asignar valor predicho en la última fila
            hist.loc[hist.index[-1], self.target_col] = yhat

            preds.append(yhat)
            times.append(future_dt)

        return pd.DataFrame({self.time_col: times, "target_pred": preds})
