import pandas as pd
import numpy as np
from src.constants.parsed_fields import (
    PATH, DATE_COLUMN, SAVE_PATH,
    CALIDAD_SO2_PATH, SO2_PATH, METEO_PATH, STAGE_DIR
)

class DataManager:
    """Lee un CSV desde PATH y estandariza a columnas `datetime` y `target`."""

    def __init__(self, path: str = PATH, date_col: str = DATE_COLUMN, save_path: str = SAVE_PATH) -> None:
        self.path = path
        self.date_col = date_col
        self.save_path = save_path

    def load(self, target_col: str, calidad_path: str = CALIDAD_SO2_PATH, pollutant_path: str = SO2_PATH, meteo_path: str = METEO_PATH, stage_dir: str = STAGE_DIR, pollutant_name: str = 'SO2') -> pd.DataFrame:
        """
        Lee el CSV y requiere el nombre de la columna target como argumento.
        También carga datos exógenos y los combina.
        """
        df = pd.read_csv(self.path)

        if self.date_col not in df.columns:
            raise KeyError(f"DATE_COLUMN '{self.date_col}' no existe en el CSV. Columnas: {list(df.columns)}")
        if target_col not in df.columns:
            raise KeyError(f"TARGET '{target_col}' no existe en el CSV. Columnas: {list(df.columns)}")

        # Mantén solo fecha y target
        df = df[[self.date_col, target_col]].copy()

        # Parseo de fecha y target numérico
        df[self.date_col] = pd.to_datetime(df[self.date_col], errors="coerce", infer_datetime_format=True)
        df[target_col] = pd.to_numeric(df[target_col], errors="coerce")

        # Limpieza y estandarización de nombres
        df = df.rename(columns={self.date_col: "datetime", target_col: "target"})
        df = df.sort_values("datetime").reset_index(drop=True)

        # Cargar datos exógenos solo para la estación especificada por target_col
        exogenous_df = self.load_exogenous_data(calidad_path, pollutant_path, meteo_path, target_col, pollutant_name)

        # Combinar con datos exógenos
        df.set_index('datetime', inplace=True)
        merged_df = df.join(exogenous_df, how='left')
        merged_df = merged_df.asfreq("H")
        merged_df.reset_index(inplace=True)

        return merged_df

    def save(self, df: pd.DataFrame = None, path: str = None) -> None:
        """
        Guarda el DataFrame en SAVE_PATH (o en el path dado).
        Si no se pasa un DataFrame, guarda el resultado de load() (requiere pasar el DataFrame).
        """
        if df is None:
            raise ValueError("Debes pasar un DataFrame a guardar, ya que load() requiere target_col.")
        save_path = path if path is not None else self.save_path
        df.to_csv(save_path, index=True)
        
    def load_exogenous_data(
        self,
        calidad_path: str,
        pollutant_path: str,
        meteo_path: str,
        target_col: str,
        pollutant_name: str = 'SO2'
    ) -> pd.DataFrame:
        """
        Lee los datasets de variables exógenas (meteorológicas, pollutant y calidad pollutant),
        procesa y combina en un DataFrame para la estación especificada por target_col.
        Retorna el DataFrame procesado.

        Parameters:
        - calidad_path: Path to the quality data CSV
        - pollutant_path: Path to the pollutant data CSV
        - meteo_path: Path to the meteorological data CSV
        - stage_dir: Directory to save the processed pickles
        - target_col: Nombre de la columna target (e.g., 'CEN-TRAF')
        - pollutant_code: Code for the pollutant (e.g., 'EPM' for SO2)
        - pollutant_name: Name of the pollutant (e.g., 'SO2')
        """
        # Leer los datasets
        calidad = pd.read_csv(calidad_path)
        pollutant = pd.read_csv(pollutant_path)
        meteorolicas = pd.read_csv(meteo_path)

        # Procesar solo para la estación especificada por target_col
        prefix = target_col
        df = meteorolicas[['est'] + [col for col in meteorolicas.columns if prefix in col]].copy()

        # Cambiar los nombres de las columnas usando la primera fila (nombres de variables)
        df.columns = ['datetime'] + list(df.iloc[0][1:])
        df.drop([0, 1], inplace=True)
        df.reset_index(drop=True, inplace=True)

        # Convertir datetime y set index
        df['datetime'] = pd.to_datetime(df['datetime'])
        df.set_index('datetime', inplace=True)

        # Convertir calidad y pollutant a datetime index
        calidad['datetime'] = pd.to_datetime(calidad['datetime'])
        calidad.set_index('datetime', inplace=True)
        pollutant['datetime'] = pd.to_datetime(pollutant['datetime'])
        pollutant.set_index('datetime', inplace=True)

        # Agregar variables del aire
        df[f'Calidad_{pollutant_name}'] = calidad[f'calidad_{prefix}']
        df = df.apply(pd.to_numeric, errors='coerce')
        df.drop(columns=['PLiquida_SSR'], inplace=True)
        df.replace(0, np.nan, inplace=True)

        return df