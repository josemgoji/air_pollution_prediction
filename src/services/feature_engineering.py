from typing import Iterable, Optional

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.pipeline import Pipeline
from statsmodels.tsa.seasonal import STL


class DateTimeFeatures(BaseEstimator, TransformerMixin):
    def __init__(
        self, time_col="ds", country_holidays="CO", drop_time_col=False, tz=None
    ):
        self.time_col = time_col
        self.country_holidays = country_holidays
        self.drop_time_col = drop_time_col
        self.tz = tz

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        X = X.copy()
        X[self.time_col] = pd.to_datetime(X[self.time_col])

        if self.tz:
            X[self.time_col] = (
                X[self.time_col]
                .dt.tz_localize(self.tz, nonexistent="shift_forward", ambiguous="NaT")
                .dt.tz_convert(self.tz)
            )

        dt = X[self.time_col]
        X["year"] = dt.dt.year
        X["month"] = dt.dt.month
        X["day"] = dt.dt.day
        X["hour"] = dt.dt.hour
        X["dow"] = dt.dt.weekday  # 0=lunes
        try:
            X["weekofyear"] = dt.dt.isocalendar().week.astype(int)
        except Exception:
            X["weekofyear"] = dt.dt.week.astype(int)
        X["is_weekend"] = (X["dow"] >= 5).astype(int)
        X["is_month_start"] = dt.dt.is_month_start.astype(int)
        X["is_month_end"] = dt.dt.is_month_end.astype(int)

        try:
            import holidays

            hol = holidays.CountryHoliday(self.country_holidays)
            X["is_holiday"] = dt.dt.date.astype("datetime64").isin(hol).astype(int)
        except Exception:
            X["is_holiday"] = 0

        if self.drop_time_col:
            X = X.drop(columns=[self.time_col])

        return X


class LagFeatures(BaseEstimator, TransformerMixin):
    def __init__(self, target_col="y", lags=range(1, 73)):
        self.target_col = target_col
        self.lags = list(lags)

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        X = X.copy()
        for L in self.lags:
            X[f"{self.target_col}_lag{L}"] = X[self.target_col].shift(L)
        return X


class RollingStats(BaseEstimator, TransformerMixin):
    def __init__(
        self,
        target_col="y",
        windows=(3, 6, 12, 24, 48, 72),
        stats=("mean", "std", "min", "max"),
    ):
        self.target_col = target_col
        self.windows = windows
        self.stats = stats

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        X = X.copy()
        for w in self.windows:
            roll = X[self.target_col].shift(1).rolling(w)
            if "mean" in self.stats:
                X[f"{self.target_col}_roll{w}_mean"] = roll.mean()
            if "std" in self.stats:
                X[f"{self.target_col}_roll{w}_std"] = roll.std(ddof=0)
            if "min" in self.stats:
                X[f"{self.target_col}_roll{w}_min"] = roll.min()
            if "max" in self.stats:
                X[f"{self.target_col}_roll{w}_max"] = roll.max()
        return X


class STLFeatures(BaseEstimator, TransformerMixin):
    def __init__(self, target_col="y", period=24, robust=True):
        self.target_col = target_col
        self.period = period
        self.robust = robust

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        X = X.copy()
        if self.target_col not in X.columns:
            print(
                f"Warning: Target column '{self.target_col}' not found, skipping STL decomposition"
            )
            return X

        series = X[self.target_col].astype(float)
        series_filled = series.interpolate(limit_direction="both")

        if len(series_filled.dropna()) < 2 * self.period:
            print(
                f"Warning: Not enough data points for STL decomposition (need at least {2 * self.period}), skipping"
            )
            return X

        try:
            series_values = (
                series_filled.values
                if hasattr(series_filled, "values")
                else series_filled
            )
            if getattr(series_values, "ndim", 1) > 1:
                series_values = series_values.flatten()

            if "datetime" in X.columns:
                datetime_index = pd.to_datetime(X["datetime"])
                series_for_stl = pd.Series(series_values, index=datetime_index)
            else:
                series_for_stl = pd.Series(series_values)

            series_for_stl = series_for_stl.dropna()

            if len(series_for_stl) < 2 * self.period:
                print(
                    f"Warning: Not enough data points for STL decomposition after cleaning (need at least {2 * self.period}), skipping"
                )
                return X

            res = STL(series_for_stl, period=self.period, robust=self.robust).fit()

            X[f"{self.target_col}_stl_trend"] = res.trend.reindex(X.index, fill_value=0)
            X[f"{self.target_col}_stl_season"] = res.seasonal.reindex(
                X.index, fill_value=0
            )
            X[f"{self.target_col}_stl_resid"] = res.resid.reindex(X.index, fill_value=0)

        except Exception as e:
            print(f"Warning: STL decomposition failed: {e}, skipping")

        return X


class ExogenousRollingStats(BaseEstimator, TransformerMixin):
    """
    Crea estadísticas móviles para variables exógenas **pasadas explícitamente**.
    NO detecta columnas automáticamente; usa la whitelist calculada desde el df base.
    """

    def __init__(
        self,
        *,
        exogenous_cols: list[str],  # requerido
        windows: Iterable[int] = (3, 6, 12, 24, 48, 72),
        stats: Iterable[str] = ("mean", "std", "min", "max"),
    ):
        if not exogenous_cols or not isinstance(exogenous_cols, (list, tuple)):
            raise ValueError(
                "ExogenousRollingStats requiere 'exogenous_cols' (lista de nombres de columnas)."
            )
        self.exogenous_cols = list(exogenous_cols)
        self.windows = tuple(windows)
        self.stats = tuple(stats)
        self._fitted_exog: Optional[list[str]] = None

    def fit(self, X, y=None):
        # Congela la intersección entre la whitelist y las columnas realmente presentes en X
        self._fitted_exog = [c for c in self.exogenous_cols if c in X.columns]
        return self

    def transform(self, X):
        X = X.copy()
        if not self._fitted_exog:
            return X

        new_feats = {}
        for col in self._fitted_exog:
            s = X[col]
            for w in self.windows:
                roll = s.rolling(w)
                if "mean" in self.stats:
                    new_feats[f"{col}_roll{w}_mean"] = roll.mean()
                if "std" in self.stats:
                    new_feats[f"{col}_roll{w}_std"] = roll.std(ddof=0)
                if "min" in self.stats:
                    new_feats[f"{col}_roll{w}_min"] = roll.min()
                if "max" in self.stats:
                    new_feats[f"{col}_roll{w}_max"] = roll.max()

        if new_feats:
            new_df = pd.DataFrame(new_feats, index=X.index)
            X = pd.concat([X, new_df], axis=1)

        return X


class FeatureEngineeringService:
    """
    Construye features con datetime, lags, rolling del target, rolling de exógenas (whitelist) y STL.
    """

    def build_features_from_df(
        self,
        df: pd.DataFrame,
        *,
        time_col_name: str = "datetime",
        target_col_name: str = "SO2",
        stl_period: int = 24,
    ) -> pd.DataFrame:
        # Congela el df base y añade columna de tiempo si el índice es datetime
        if isinstance(df.index, pd.DatetimeIndex):
            df_base = df.copy()
            df_base[time_col_name] = df_base.index
        else:
            df_base = df.copy()

        # Whitelist de exógenas a partir del df base (antes de generar lags/rollings/STL)
        exog_base = (
            df_base.select_dtypes(include=[np.number])
            .columns.difference([target_col_name])
            .tolist()
        )

        pipe = Pipeline(
            steps=[
                (
                    "dt",
                    DateTimeFeatures(
                        time_col=time_col_name,
                        country_holidays="CO",
                        drop_time_col=False,
                    ),
                ),
                (
                    "lags",
                    LagFeatures(target_col=target_col_name, lags=range(1, 73)),
                ),  # 72 lags
                (
                    "roll",
                    RollingStats(
                        target_col=target_col_name, windows=(3, 6, 12, 24, 48, 72)
                    ),
                ),
                (
                    "exog_roll",
                    ExogenousRollingStats(
                        exogenous_cols=exog_base,  # usa solo exógenas del df base
                        windows=(3, 6, 12, 24, 48, 72),
                    ),
                ),
                ("stl", STLFeatures(target_col=target_col_name, period=stl_period)),
            ]
        )

        feat = pipe.fit_transform(df_base)
        feat = feat.dropna().reset_index(drop=True)
        return feat
