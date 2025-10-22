import pandas as pd
import numpy as np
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
            # Fallback for older pandas versions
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

        # Check if we have enough data points for STL
        if len(series_filled.dropna()) < 2 * self.period:
            print(
                f"Warning: Not enough data points for STL decomposition (need at least {2 * self.period}), skipping"
            )
            return X

        try:
            # Ensure the series is 1D and has a proper index
            if hasattr(series_filled, "values"):
                series_values = series_filled.values
            else:
                series_values = series_filled

            # Make sure it's 1D
            if series_values.ndim > 1:
                series_values = series_values.flatten()

            # Create a proper pandas Series with datetime index if available
            if "datetime" in X.columns:
                datetime_index = pd.to_datetime(X["datetime"])
                series_for_stl = pd.Series(series_values, index=datetime_index)
            else:
                series_for_stl = pd.Series(series_values)

            # Remove any remaining NaN values
            series_for_stl = series_for_stl.dropna()

            # Check again after cleaning
            if len(series_for_stl) < 2 * self.period:
                print(
                    f"Warning: Not enough data points for STL decomposition after cleaning (need at least {2 * self.period}), skipping"
                )
                return X

            res = STL(series_for_stl, period=self.period, robust=self.robust).fit()

            # Align the results with the original DataFrame index
            X[f"{self.target_col}_stl_trend"] = res.trend.reindex(X.index, fill_value=0)
            X[f"{self.target_col}_stl_season"] = res.seasonal.reindex(
                X.index, fill_value=0
            )
            X[f"{self.target_col}_stl_resid"] = res.resid.reindex(X.index, fill_value=0)

        except Exception as e:
            print(f"Warning: STL decomposition failed: {e}, skipping")

        return X


class ExogenousRollingStats(BaseEstimator, TransformerMixin):
    def __init__(
        self,
        target_col="y",
        windows=(3, 6, 12, 24, 48, 72),
        stats=("mean", "std", "min", "max"),
    ):
        """
        Creates rolling statistics for exogenous variables (all columns except target and datetime).

        Parameters:
        - target_col: Name of the target column to exclude
        - windows: Rolling window sizes
        - stats: Statistics to compute
        """
        self.target_col = target_col
        self.windows = windows
        self.stats = stats

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        X = X.copy()

        # Get all numeric columns except target and datetime
        numeric_cols = X.select_dtypes(include=[np.number]).columns.tolist()
        exogenous_cols = [
            col
            for col in numeric_cols
            if col != self.target_col
            and col
            not in ["datetime", "year", "month", "day", "hour", "dow", "weekofyear"]
        ]

        # Only process if there are exogenous variables
        if not exogenous_cols:
            return X

        print(
            f"Creating rolling stats for {len(exogenous_cols)} exogenous variables..."
        )

        # Create all rolling features at once to avoid DataFrame fragmentation
        new_features = {}
        for col in exogenous_cols:
            for w in self.windows:
                roll = X[col].rolling(w)
                if "mean" in self.stats:
                    new_features[f"{col}_roll{w}_mean"] = roll.mean()
                if "std" in self.stats:
                    new_features[f"{col}_roll{w}_std"] = roll.std(ddof=0)
                if "min" in self.stats:
                    new_features[f"{col}_roll{w}_min"] = roll.min()
                if "max" in self.stats:
                    new_features[f"{col}_roll{w}_max"] = roll.max()

        # Add all new features at once
        if new_features:
            # Ensure all values are 1D Series
            for key, value in new_features.items():
                if hasattr(value, "values") and value.values.ndim > 1:
                    new_features[key] = (
                        value.iloc[:, 0]
                        if value.shape[1] > 0
                        else pd.Series(index=value.index)
                    )
                elif not isinstance(value, pd.Series):
                    new_features[key] = pd.Series(value, index=X.index)

            new_df = pd.DataFrame(new_features, index=X.index)
            X = pd.concat([X, new_df], axis=1)

        return X


class FeatureEngineeringService:
    """
    Service for feature engineering on time series data.
    Builds features using datetime, lags, rolling stats, and STL decomposition.
    """

    def build_features_from_df(
        self,
        df,
        time_col_name="datetime",
        target_col_name="SO2",
        stl_period=24,
    ):
        """
        Builds features from the input DataFrame.

        Parameters:
        - df: pd.DataFrame with datetime index or time column
        - time_col_name: name of the time column if not index
        - target_col_name: name of the target column
        - stl_period: period for STL decomposition

        Returns:
        - feat: pd.DataFrame with added features
        """
        if isinstance(df.index, pd.DatetimeIndex):
            df_ = df.copy()
            df_[time_col_name] = df_.index
        else:
            df_ = df.copy()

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
                ),  # adjustable
                (
                    "exog_roll",
                    ExogenousRollingStats(
                        target_col=target_col_name,
                        windows=(3, 6, 12, 24, 48, 72),
                    ),
                ),  # rolling stats for exogenous variables
                (
                    "stl",
                    STLFeatures(target_col=target_col_name, period=stl_period),
                ),
            ]
        )

        feat = pipe.fit_transform(df_)

        feat = feat.dropna().reset_index(drop=True)
        return feat
