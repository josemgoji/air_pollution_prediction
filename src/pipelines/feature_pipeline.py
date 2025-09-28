import pandas as pd
from pathlib import Path

from src.services.feature_engineering import FeatureEngineeringService
from src.services.feature_selection import FeatureSelectionService
from src.constants.parsed_fields import SO2_COL


class FeaturePipeline:
    """
    Pipeline que lee datos limpios de data/stage/SO2, crea features y selecciona características.
    """

    def __init__(self, station: str, stage_dir: str = 'data/stage/SO2'):
        self.station = station
        self.stage_dir = Path(stage_dir)
        self.file_path = self.stage_dir / f'clean_df_{station}.csv'
        self.feature_engineering = FeatureEngineeringService()
        self.feature_selection = FeatureSelectionService()

    def load_data(self) -> pd.DataFrame:
        """
        Carga el CSV limpio. Asume que tiene columna 'datetime' como primera.
        """
        if not self.file_path.exists():
            raise FileNotFoundError(f"Archivo no encontrado: {self.file_path}")

        df = pd.read_csv(self.file_path, usecols=['datetime', 'target'])
        print(df.target.isnull().sum(), "nulos en target")
        return df

    def create_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Crea features usando FeatureEngineeringService.
        """
        # Asumiendo que el target es 'target', pero en el notebook es 'SO2'
        # En el CSV, 'target' es el imputado, 'SO2' es el original
        # Usaremos 'target' como target_col
        df_feat = self.feature_engineering.build_features_from_df(
            df,
            time_col_name='datetime',
            target_col_name='target',  # o 'SO2'?
            stl_period=168,
            use_stl=True
        )
        return df_feat

    def select_features(self, df_feat: pd.DataFrame, method: str = 'rfecv') -> list[str]:
        """
        Selecciona features usando el método especificado.
        method: 'rfecv' o 'lasso' (ambos usan MAPE)
        """
        # Preparar X e y
        exclude_cols = {'target', 'datetime', SO2_COL}  # excluir target y tiempo
        X = df_feat.drop(columns=[c for c in df_feat.columns if c in exclude_cols])
        y = df_feat['target'].astype(float)

        # Imputar NaNs simples
        if X.isna().any().any():
            med = X.median(numeric_only=True)
            X = X.fillna(med).fillna(-1)

        if method == 'rfecv':
            selected_cols = self.feature_selection.select_features_rfecv(X, y)
        elif method == 'lasso':
            selected_cols = self.feature_selection.select_features_lasso(X, y)
        else:
            raise ValueError("method must be 'rfecv' or 'lasso'")

        return selected_cols

    def run(self, method: str = 'rfecv') -> pd.DataFrame:
        """
        Ejecuta el pipeline completo: carga, features, selección.
        Retorna el DataFrame con features seleccionadas.
        """
        df = self.load_data()
        df_feat = self.create_features(df)
        selected_cols = self.select_features(df_feat, method)

        # Crear DataFrame final con datetime, target, y features seleccionadas
        final_cols = ['datetime', 'target'] + selected_cols
        df_final = df_feat[final_cols].copy()

        return df_final

    def save(self, df_final: pd.DataFrame, output_dir: str = 'data/stage/features', method: str = 'rfecv'):
        """
        Guarda el DataFrame final en output_dir con nombre basado en station y method.
        method: 'rfecv' o 'lasso'
        """
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)
        file_name = f'features_{self.station}_{method}.csv'
        df_final.to_csv(output_path / file_name, index=False)
        print(f"Guardado en: {output_path / file_name}")