# src/models/train/lstm/multioutput.py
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


# =============================
# Resultado
# =============================
@dataclass
class TrainResultLSTMMultiOutput:
    model_path: str
    best_params: Dict[str, Any]
    metric: str
    horizons: int
    # métricas promedio (sobre H horizontes)
    val_metric_mean: float
    test_rmse_mean: float
    test_mape_mean: float
    test_wmape_mean: float
    # métricas por horizonte
    test_rmse_per_h: List[float]
    test_mape_per_h: List[float]
    test_wmape_per_h: List[float]
    study: optuna.Study
    feature_columns: List[str]
    target_col: str
    time_col: str
    lookback: int
    scalers_path: Optional[str]


# =============================
# Servicio LSTM Multi-Output
# =============================
class LSTMMultiOutputTrainingService:
    """
    Red LSTM sencilla (stack pequeña) que recibe ventanas de longitud 'lookback'
    con features seleccionadas y predice H horizontes futuros del target.

    - Construye secuencias supervisadas sin fuga por split.
    - Optimiza hiperparámetros con Optuna (val_metric_mean sobre validación).
    - Reentrena en train+val con mejores hiperparámetros.
    - Evalúa en test devolviendo métricas por horizonte y promedios.
    """

    def __init__(
        self,
        random_state: int = 42,
        n_trials: int = 30,
        timeout: Optional[int] = None,
        model_output_path: Optional[str] = None,  # ruta .keras
        metric: str = "wmape",  # "wmape" | "mape" | "rmse"
        horizons: int = 72,
        time_col: str = "datetime",
        target_col: str = "target",
        # entrenamiento
        max_epochs: int = 10,
        early_stopping_patience: int = 10,
        # scaling
        scale_features: bool = True,
        scale_target: bool = True,
        # búsqueda lookback
        lookback_min: int = 24,
        lookback_max: int = 96,
        # batch y hidden ranges
        batch_min: int = 32,
        batch_max: int = 256,
    ):
        self.random_state = random_state
        self.n_trials = n_trials
        self.timeout = timeout
        self.model_output_path = model_output_path
        self.metric = metric
        self.horizons = int(horizons)
        self.time_col = time_col
        self.target_col = target_col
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

        # reproducibilidad básica
        try:
            tf.keras.utils.set_random_seed(self.random_state)
        except Exception:
            pass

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
    # Secuencias supervisadas X (3D) y Y (2D con H salidas)
    # -------------------------
    def _make_sequences(
        self, df: pd.DataFrame, feature_cols: List[str], lookback: int
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Crea:
          X: (num_samples, lookback, num_features)
          Y: (num_samples, horizons) donde Y[i, j] = y_{t+1+j}
        Requiere datos suficientes: índice i usa datos [i-lookback+1 .. i] como entrada
        y targets en (i+1 .. i+horizons).
        """
        values_f = df[feature_cols].to_numpy(dtype=float)
        y_full = df[self.target_col].to_numpy(dtype=float)

        n = len(df)
        H = self.horizons
        L = lookback

        max_start = n - H  # última posición cuyo y_{t+H} existe
        if max_start <= L:
            raise ValueError(
                f"No hay suficientes filas para lookback={L} y H={H}. "
                f"Filas={n}. Necesitas al menos lookback + H."
            )

        X_list, Y_list = [], []
        # i será el índice del último punto de la ventana de entrada (t)
        for i in range(L - 1, max_start):
            x_window = values_f[i - L + 1 : i + 1, :]  # shape (L, F)
            y_future = y_full[i + 1 : i + 1 + H]       # shape (H,)
            if np.any(np.isnan(x_window)) or np.any(np.isnan(y_future)):
                continue
            X_list.append(x_window)
            Y_list.append(y_future)

        X = np.asarray(X_list, dtype=float)
        Y = np.asarray(Y_list, dtype=float)
        return X, Y

    # -------------------------
    # Escalado (fit en train, transform en val/test)
    # -------------------------
    def _fit_scalers(
        self, train_df: pd.DataFrame, feature_cols: List[str]
    ) -> Tuple[Optional[StandardScaler], Optional[StandardScaler]]:
        feat_scaler = StandardScaler() if self.scale_features else None
        y_scaler = StandardScaler() if self.scale_target else None

        if feat_scaler is not None:
            feat_scaler.fit(train_df[feature_cols].to_numpy(dtype=float).reshape(-1, len(feature_cols)))
        if y_scaler is not None:
            y_scaler.fit(train_df[[self.target_col]].to_numpy(dtype=float))

        return feat_scaler, y_scaler

    def _apply_scalers(
        self,
        df: pd.DataFrame,
        feature_cols: List[str],
        feat_scaler: Optional[StandardScaler],
        y_scaler: Optional[StandardScaler],
    ) -> pd.DataFrame:
        work = df.copy()
        if feat_scaler is not None:
            Xf = feat_scaler.transform(work[feature_cols].to_numpy(dtype=float))
            work.loc[:, feature_cols] = Xf
        if y_scaler is not None:
            yt = y_scaler.transform(work[[self.target_col]].to_numpy(dtype=float))
            work.loc[:, self.target_col] = yt.reshape(-1)
        return work

    # -------------------------
    # Modelo Keras
    # -------------------------
    def _build_model(
        self,
        n_features: int,
        lookback: int,
        horizons: int,
        units1: int,
        units2: int,
        dropout: float,
        lr: float,
    ) -> tf.keras.Model:
        m = models.Sequential(name="lstm_multi_output")
        m.add(layers.Input(shape=(lookback, n_features)))
        m.add(layers.LSTM(units1, return_sequences=(units2 > 0)))
        if units2 > 0:
            m.add(layers.Dropout(dropout))
            m.add(layers.LSTM(units2, return_sequences=False))
        m.add(layers.Dropout(dropout))
        m.add(layers.Dense(64, activation="relu"))
        m.add(layers.Dense(horizons, activation="linear"))

        opt = optimizers.Adam(learning_rate=lr)
        m.compile(optimizer=opt, loss="mse")
        return m

    # -------------------------
    # Métricas por horizonte + promedio
    # -------------------------
    def _eval_metrics_mean(
        self, y_true_2d: np.ndarray, y_pred_2d: np.ndarray
    ) -> Tuple[List[float], List[float], List[float], float, float, float, float]:
        """
        y_true_2d, y_pred_2d: shape (num_samples, H)
        Calcula métricas por horizonte y promedios.
        """
        metric_func = self._get_metric_function()
        H = y_true_2d.shape[1]

        rmse_list, mape_list, wmape_list, sel_list = [], [], [], []
        for h in range(H):
            y_t = y_true_2d[:, h]
            y_p = y_pred_2d[:, h]
            rmse_list.append(float(rmse(y_t, y_p)))
            mape_list.append(float(mape_safe(y_t, y_p)))
            wmape_list.append(float(wmape(y_t, y_p)))
            sel_list.append(float(metric_func(y_t, y_p)))

        rmse_mean = float(np.mean(rmse_list))
        mape_mean = float(np.mean(mape_list))
        wmape_mean = float(np.mean(wmape_list))
        sel_mean = float(np.mean(sel_list))
        return rmse_list, mape_list, wmape_list, rmse_mean, mape_mean, wmape_mean, sel_mean

    # -------------------------
    # Objetivo Optuna
    # -------------------------
    def _build_objective(
        self,
        X_tr: np.ndarray, Y_tr: np.ndarray,
        X_val: np.ndarray, Y_val: np.ndarray,
        n_features: int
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

            # Ajustar X a lookback propuesto (las secuencias ya fueron creadas con ese lookback)
            # Este objetivo se construye por cada lookback fijo más abajo (ver fit_from_features_csv).
            model = self._build_model(
                n_features=n_features,
                lookback=lookback,
                horizons=self.horizons,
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
                hist = model.fit(
                    X_tr, Y_tr,
                    validation_data=(X_val, Y_val),
                    epochs=epochs,
                    batch_size=batch_size,
                    verbose=0,
                    callbacks=[es],
                    shuffle=False,
                )

            # Predicción en validación y métrica seleccionada (promedio sobre H)
            Y_val_pred = model.predict(X_val, verbose=0)
            # sel_mean sobre H (promediando métrica por horizonte)
            _, _, _, _, _, _, sel_mean = self._eval_metrics_mean(Y_val, Y_val_pred)
            return float(sel_mean)

        return objective

    # -------------------------
    # API principal
    # -------------------------
    def fit_from_features_csv(
        self,
        features_csv: str | Path,
        selected_json: str | Path,  # JSON con lista de columnas (features)
        save_model: bool = True,
    ) -> TrainResultLSTMMultiOutput:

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
        if not (isinstance(selected_cols, list) and all(isinstance(c, str) for c in selected_cols)):
            raise ValueError(f"{json_path} debe ser una lista de strings (nombres de columnas).")

        self._feature_columns = list(selected_cols)
        self._n_features = len(self._feature_columns)
        if self._n_features == 0:
            raise ValueError("No hay columnas de features en selected_json.")

        # Escaladores (fit en train, apply a val/test)
        feat_scaler, y_scaler = self._fit_scalers(train_df, self._feature_columns)
        train_s = self._apply_scalers(train_df, self._feature_columns, feat_scaler, y_scaler)
        val_s   = self._apply_scalers(val_df,   self._feature_columns, feat_scaler, y_scaler)
        test_s  = self._apply_scalers(test_df,  self._feature_columns, feat_scaler, y_scaler)

        # --- Para Optuna, debemos generar secuencias usando lookback variable.
        #     Estrategia: durante optimize, recrearemos secuencias por cada trial's lookback.
        #     Para evitar recomputar demasiado, haremos un pequeño "wrapper" del estudio.
        #
        # Precalculamos límites para validar que hay suficiente data.
        min_needed = max(self.lookback_min, 8) + self.horizons
        if len(train_s) < min_needed or len(val_s) < min_needed:
            raise ValueError(
                f"Datos insuficientes para buscar lookback en [{self.lookback_min}, {self.lookback_max}] "
                f"con H={self.horizons}. Aumenta datos o reduce lookback/H."
            )

        # Creamos un estudio personalizado donde en cada trial recomponemos X/Y según lookback del trial.
        # Para ello, usaremos sampler 'RelativeSampler' por defecto.
        study = optuna.create_study(direction="minimize", study_name=f"lstm_multiout_{self.metric}")

        # Guardamos temporalmente arrays para el último trial (para depurar si deseas)
        last_pack = {"X_tr": None, "Y_tr": None, "X_val": None, "Y_val": None, "lookback": None}

        def objective_wrapper(trial: optuna.Trial) -> float:
            lookback = trial.suggest_int("lookback", self.lookback_min, self.lookback_max, step=8)

            # (Re)construir secuencias para el lookback elegido
            X_tr, Y_tr = self._make_sequences(train_s, self._feature_columns, lookback)
            X_val, Y_val = self._make_sequences(val_s, self._feature_columns, lookback)

            # Necesarias por el objetivo real
            last_pack["X_tr"], last_pack["Y_tr"] = X_tr, Y_tr
            last_pack["X_val"], last_pack["Y_val"] = X_val, Y_val
            last_pack["lookback"] = lookback

            # Construir objetivo real con estas shapes (n_features constante)
            objective = self._build_objective(
                X_tr=X_tr, Y_tr=Y_tr,
                X_val=X_val, Y_val=Y_val,
                n_features=self._n_features,
            )
            return objective(trial)

        study.optimize(
            objective_wrapper,
            n_trials=self.n_trials,
            timeout=self.timeout,
            show_progress_bar=False,
        )

        best_params = study.best_params
        best_lookback = int(best_params["lookback"])

        # --- Refit final en train+val con mejores hiperparámetros
        X_tr, Y_tr = self._make_sequences(train_s, self._feature_columns, best_lookback)
        X_val, Y_val = self._make_sequences(val_s, self._feature_columns, best_lookback)

        X_trval = np.concatenate([X_tr, X_val], axis=0)
        Y_trval = np.concatenate([Y_tr, Y_val], axis=0)

        units1 = int(best_params.get("units1", 128))
        units2 = int(best_params.get("units2", 0))
        dropout = float(best_params.get("dropout", 0.2))
        lr = float(best_params.get("lr", 1e-3))
        batch_size = int(best_params.get("batch_size", 64))
        epochs = int(best_params.get("epochs", 80))

        final_model = self._build_model(
            n_features=self._n_features,
            lookback=best_lookback,
            horizons=self.horizons,
            units1=units1,
            units2=units2,
            dropout=dropout,
            lr=lr,
        )

        # Entrenamos sin validación (ya elegimos hp) o con un pequeño early stopping en train (opcional)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            final_model.fit(
                X_trval, Y_trval,
                epochs=epochs,
                batch_size=batch_size,
                verbose=0,
                shuffle=False,
            )

        # --- Evaluación en test
        X_te, Y_te = self._make_sequences(test_s, self._feature_columns, best_lookback)
        Y_pred_scaled = final_model.predict(X_te, verbose=0)

        # Si se escaló la y, invertir escala para métricas legibles
        if self.scale_target and isinstance(y_scaler, StandardScaler):
            # y_scaler fue ajustado sobre un vector (columna única), así que invertimos por cada horizonte de forma independiente
            # Asumimos la misma escala para todos los horizontes (común en estándar)
            Y_te_inv = y_scaler.inverse_transform(Y_te)
            Y_pred_inv = y_scaler.inverse_transform(Y_pred_scaled)
        else:
            Y_te_inv = Y_te
            Y_pred_inv = Y_pred_scaled

        (
            te_rmse_list,
            te_mape_list,
            te_wmape_list,
            te_rmse_mean,
            te_mape_mean,
            te_wmape_mean,
            _,
        ) = self._eval_metrics_mean(Y_te_inv, Y_pred_inv)

        # Métrica de validación promedio del mejor trial
        val_metric_mean = float(study.best_value)

        # --- Guardado
        model_path = self.model_output_path or "models/lstm_multioutput.keras"
        model_path = str(Path(model_path))
        scalers_path = None

        if save_model:
            out_path = Path(model_path)
            out_path.parent.mkdir(parents=True, exist_ok=True)
            final_model.save(out_path)  # formato .keras por defecto

            # Guardar escaladores y metadatos
            scalers_path = str(out_path.with_suffix(".scalers.pkl"))
            joblib.dump(
                {
                    "feature_scaler": feat_scaler,
                    "target_scaler": y_scaler,
                },
                scalers_path,
            )

            meta_path = out_path.with_suffix(".meta.pkl")
            payload = {
                "best_params": best_params,
                "meta": {
                    "metric": self.metric,
                    "horizons": self.horizons,
                    "feature_columns": self._feature_columns,
                    "time_col": self.time_col,
                    "target_col": self.target_col,
                    "lookback": best_lookback,
                    "val_metric_mean": val_metric_mean,
                    "test_rmse_mean": te_rmse_mean,
                    "test_mape_mean": te_mape_mean,
                    "test_wmape_mean": te_wmape_mean,
                    "test_rmse_per_h": te_rmse_list,
                    "test_mape_per_h": te_mape_list,
                    "test_wmape_per_h": te_wmape_list,
                    "model_path": model_path,
                    "scalers_path": scalers_path,
                },
            }
            joblib.dump(payload, meta_path)

        return TrainResultLSTMMultiOutput(
            model_path=model_path,
            best_params=best_params,
            metric=self.metric,
            horizons=self.horizons,
            val_metric_mean=val_metric_mean,
            test_rmse_mean=te_rmse_mean,
            test_mape_mean=te_mape_mean,
            test_wmape_mean=te_wmape_mean,
            test_rmse_per_h=te_rmse_list,
            test_mape_per_h=te_mape_list,
            test_wmape_per_h=te_wmape_list,
            study=study,
            feature_columns=self._feature_columns,
            target_col=self.target_col,
            time_col=self.time_col,
            lookback=best_lookback,
            scalers_path=scalers_path,
        )
