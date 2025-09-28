import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.feature_selection import RFECV
from sklearn.linear_model import Lasso
from sklearn.model_selection import TimeSeriesSplit, GridSearchCV
from sklearn.metrics import make_scorer
from sklearn.preprocessing import StandardScaler

def mape_safe(y_true, y_pred, eps: float = 1e-8):
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    denom = np.maximum(np.abs(y_true), eps)
    return np.mean(np.abs((y_true - y_pred) / denom))

def wmape(y_true, y_pred, eps=1e-8):
    """Weighted MAPE: sum(|err|)/sum(|y|). Robusta a ceros individuales."""
    y_true = np.asarray(y_true, float)
    y_pred = np.asarray(y_pred, float)
    return np.sum(np.abs(y_true - y_pred)) / (np.sum(np.abs(y_true)) + eps)


def smape(y_true, y_pred, eps=1e-8):
    """sMAPE: 2|err|/(|y|+|y_hat|). También evita explosiones en ceros."""
    y_true = np.asarray(y_true, float)
    y_pred = np.asarray(y_pred, float)
    return np.mean(2.0 * np.abs(y_pred - y_true) / (np.abs(y_true) + np.abs(y_pred) + eps))



class FeatureSelectionService:
    """
    Servicio para selección de características usando RFECV y LassoCV.
    """

    def __init__(self, random_state: int = 15926):
        self.random_state = random_state

    def select_features_rfecv(
        self,
        X: pd.DataFrame,
        y: pd.Series,
        step: int = 2,
        cv_splits: int = 3,
        n_jobs: int = -1
    ) -> list[str]:
        """
        Selección de características usando RFECV con RandomForest.
        """
        rf = RandomForestRegressor(
            n_estimators=10,
            max_depth=5,
            n_jobs=n_jobs,
            random_state=self.random_state
        )

        tscv = TimeSeriesSplit(n_splits=cv_splits)
        mape_scorer = make_scorer(wmape, greater_is_better=False)

        selector = RFECV(
            estimator=rf,
            step=step,
            cv=tscv,
            scoring=mape_scorer,
            n_jobs=n_jobs,
        )

        selector.fit(X, y)
        selected_mask = selector.support_
        selected_cols = X.columns[selected_mask].tolist()

        return selected_cols

    def select_features_lasso(
        self,
        X: pd.DataFrame,
        y: pd.Series,
        alphas: np.ndarray = None,
        cv_splits: int = 3,
        n_jobs: int = -1
    ) -> list[str]:
        """
        Selección de características usando GridSearchCV con Lasso.
        Usa MAPE como métrica de validación cruzada.
        """
        if alphas is None:
            alphas = np.logspace(-4, 1, 20)  # reducido para GridSearch

        # Estandarizar
        scaler = StandardScaler()
        X_scaled = pd.DataFrame(scaler.fit_transform(X), index=X.index, columns=X.columns)

        tscv = TimeSeriesSplit(n_splits=cv_splits)
        mape_scorer = make_scorer(wmape, greater_is_better=False)

        param_grid = {'alpha': alphas}

        grid_search = GridSearchCV(
            Lasso(random_state=self.random_state, max_iter=1000),
            param_grid,
            cv=tscv,
            scoring=mape_scorer,
            n_jobs=n_jobs
        )

        grid_search.fit(X_scaled, y)

        # Mejor modelo
        best_lasso = grid_search.best_estimator_

        # Coefs no cero
        coefs = pd.Series(best_lasso.coef_, index=X.columns)
        selected_cols = coefs[coefs.abs() > 1e-8].index.tolist()

        return selected_cols