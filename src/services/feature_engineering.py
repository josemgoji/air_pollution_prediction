import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.pipeline import Pipeline
from statsmodels.tsa.seasonal import STL


class DateTimeFeatures(BaseEstimator, TransformerMixin):
    def __init__(self, time_col='ds', country_holidays='CO', drop_time_col=False, tz=None):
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
            X[self.time_col] = X[self.time_col].dt.tz_localize(self.tz, nonexistent='shift_forward', ambiguous='NaT').dt.tz_convert(self.tz)

        dt = X[self.time_col]

        X['year'] = dt.dt.year
        X['month'] = dt.dt.month
        X['day'] = dt.dt.day
        X['hour'] = dt.dt.hour
        X['dow'] = dt.dt.weekday      # 0=lunes
        X['weekofyear'] = dt.dt.isocalendar().week.astype(int)
        X['is_weekend'] = (X['dow'] >= 5).astype(int)
        X['is_month_start'] = dt.dt.is_month_start.astype(int)
        X['is_month_end'] = dt.dt.is_month_end.astype(int)

        try:
            import holidays
            hol = holidays.CountryHoliday(self.country_holidays)
            X['is_holiday'] = dt.dt.date.astype('datetime64').isin(hol).astype(int)
        except Exception:
            X['is_holiday'] = 0

        if self.drop_time_col:
            X = X.drop(columns=[self.time_col])

        return X


class LagFeatures(BaseEstimator, TransformerMixin):
    def __init__(self, target_col='y', lags=range(1, 73)):
        self.target_col = target_col
        self.lags = list(lags)

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        X = X.copy()
        for L in self.lags:
            X[f'{self.target_col}_lag{L}'] = X[self.target_col].shift(L)
        return X


class RollingStats(BaseEstimator, TransformerMixin):
    def __init__(self, target_col='y', windows=(3, 6, 12, 24, 48, 72), stats=('mean','std','min','max')):
        self.target_col = target_col
        self.windows = windows
        self.stats = stats

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        X = X.copy()
        for w in self.windows:
            roll = X[self.target_col].shift(1).rolling(w)
            if 'mean' in self.stats: 
                X[f'{self.target_col}_roll{w}_mean'] = roll.mean()
            if 'std'  in self.stats: 
                X[f'{self.target_col}_roll{w}_std']  = roll.std(ddof=0)
            if 'min'  in self.stats: 
                X[f'{self.target_col}_roll{w}_min']  = roll.min()
            if 'max'  in self.stats: 
                X[f'{self.target_col}_roll{w}_max']  = roll.max()
        return X


class STLFeatures(BaseEstimator, TransformerMixin):
    def __init__(self, target_col='y', period=24, robust=True, enabled=True):
        self.target_col = target_col
        self.period = period
        self.robust = robust
        self.enabled = enabled

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        X = X.copy()
        if not self.enabled:
            return X
        series = X[self.target_col].astype(float)
        series_filled = series.interpolate(limit_direction='both')
        res = STL(series_filled, period=self.period, robust=self.robust).fit()
        X[f'{self.target_col}_stl_trend'] = res.trend
        X[f'{self.target_col}_stl_season'] = res.seasonal
        X[f'{self.target_col}_stl_resid'] = res.resid
        return X


class FeatureEngineeringService:
    """
    Service for feature engineering on time series data.
    Builds features using datetime, lags, rolling stats, and STL decomposition.
    """

    def build_features_from_df(self, df, time_col_name='datetime', target_col_name='SO2', stl_period=24, use_stl=True):
        """
        Builds features from the input DataFrame.

        Parameters:
        - df: pd.DataFrame with datetime index or time column
        - time_col_name: name of the time column if not index
        - target_col_name: name of the target column
        - stl_period: period for STL decomposition
        - use_stl: whether to use STL features

        Returns:
        - feat: pd.DataFrame with added features
        """
        if isinstance(df.index, pd.DatetimeIndex):
            df_ = df.copy()
            df_[time_col_name] = df_.index
        else:
            df_ = df.copy()

        pipe = Pipeline(steps=[
            ("dt",   DateTimeFeatures(time_col=time_col_name, country_holidays="CO", drop_time_col=False)),
            ("lags", LagFeatures(target_col=target_col_name, lags=range(1, 73))),            # 72 lags
            ("roll", RollingStats(target_col=target_col_name, windows=(3,6,12,24,48,72))),   # adjustable
            ("stl",  STLFeatures(target_col=target_col_name, period=stl_period, enabled=use_stl))
        ])

        feat = pipe.fit_transform(df_)

        feat = feat.dropna().reset_index(drop=True)
        return feat