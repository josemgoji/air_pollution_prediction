import pandas as pd
import numpy as np
from src.constants.parsed_fields import (
    PATH,
    DATE_COLUMN,
    SAVE_PATH,
    SO2_PATH,
    METEO_PATH,
    STAGE_DIR,
)


class DataManager:
    """Lee un CSV desde PATH y estandariza a columnas `datetime` y `target`."""

    def __init__(
        self, path: str = PATH, date_col: str = DATE_COLUMN, save_path: str = SAVE_PATH
    ) -> None:
        self.path = path
        self.date_col = date_col
        self.save_path = save_path

    def load(
        self,
        target_col: str,
        use_exogenous: bool = True,
        pollutant_path: str = SO2_PATH,
        meteo_path: str = METEO_PATH,
        stage_dir: str = STAGE_DIR,
        pollutant_name: str = "SO2",
        include_other_stations: bool = False,
    ) -> pd.DataFrame:
        """
        Lee el CSV y requiere el nombre de la columna target como argumento.
        Opcionalmente carga datos exógenos y los combina.

        Parameters:
        - target_col: Nombre de la columna target
        - use_exogenous: Si True, carga y combina datos exógenos. Si False, solo procesa el CSV original
        - pollutant_path: Path to the pollutant data CSV
        - meteo_path: Path to the meteorological data CSV
        - stage_dir: Directory to save the processed pickles
        - pollutant_name: Name of the pollutant (e.g., 'SO2')
        - include_other_stations: Si True, incluye datos de contaminantes de otras estaciones. Si False, solo incluye datos meteorológicos
        """
        # Cargar solo las columnas necesarias: datetime y la estación específica
        df = pd.read_csv(self.path)

        if self.date_col not in df.columns:
            raise KeyError(
                f"DATE_COLUMN '{self.date_col}' no existe en el CSV. Columnas: {list(df.columns)}"
            )
        if target_col not in df.columns:
            raise KeyError(
                f"TARGET '{target_col}' no existe en el CSV. Columnas: {list(df.columns)}"
            )

        # Seleccionar solo las columnas necesarias: datetime y la estación específica
        df = df[[self.date_col, target_col]].copy()

        # Parseo de fecha y target numérico
        df[self.date_col] = pd.to_datetime(df[self.date_col], errors="coerce")
        df[target_col] = pd.to_numeric(df[target_col], errors="coerce")

        # Limpieza y estandarización de nombres
        df = df.rename(columns={self.date_col: "datetime", target_col: "target"})
        df = df.sort_values("datetime").reset_index(drop=True)

        if use_exogenous:
            # Cargar datos exógenos
            exogenous_df = self.load_exogenous_data(
                pollutant_path,
                meteo_path,
                pollutant_name,
                include_other_stations,
                target_col,
            )

            # Combinar con datos exógenos
            df.set_index("datetime", inplace=True)

            # Alinear los índices de tiempo antes del join
            common_start = max(df.index.min(), exogenous_df.index.min())
            common_end = min(df.index.max(), exogenous_df.index.max())

            # Filtrar ambos datasets al rango común
            df_aligned = df.loc[common_start:common_end]
            exogenous_aligned = exogenous_df.loc[common_start:common_end]

            merged_df = df_aligned.join(exogenous_aligned, how="left")
            merged_df = merged_df.asfreq("h")
            merged_df.reset_index(inplace=True)

            return merged_df
        else:
            # Solo retornar el DataFrame original sin datos exógenos
            return df

    def save(self, df: pd.DataFrame = None, path: str = None) -> None:
        """
        Guarda el DataFrame en SAVE_PATH (o en el path dado).
        Si no se pasa un DataFrame, guarda el resultado de load() (requiere pasar el DataFrame).
        """
        if df is None:
            raise ValueError(
                "Debes pasar un DataFrame a guardar, ya que load() requiere target_col."
            )
        save_path = path if path is not None else self.save_path
        df.to_csv(save_path, index=True)

    def load_exogenous_data(
        self,
        pollutant_path: str,
        meteo_path: str,
        pollutant_name: str = "SO2",
        include_other_stations: bool = False,
        target_station: str = None,
    ) -> pd.DataFrame:
        """
        Lee los datasets de variables exógenas (meteorológicas y pollutant),
        procesa y combina en un DataFrame.
        Retorna el DataFrame procesado.

        Parameters:
        - pollutant_path: Path to the pollutant data CSV
        - meteo_path: Path to the meteorological data CSV
        - pollutant_name: Name of the pollutant (e.g., 'SO2')
        - include_other_stations: Si True, incluye datos de contaminantes de otras estaciones. Si False, solo incluye datos meteorológicos
        - target_station: Nombre de la estación objetivo para filtrar datos meteorológicos
        """
        # Leer los datasets con low_memory=False para evitar warnings de tipos mixtos
        pollutant = pd.read_csv(pollutant_path, low_memory=False)
        meteorolicas = pd.read_csv(meteo_path, low_memory=False)

        # Procesar datos meteorológicos para la estación específica
        if target_station:
            # Mapear nombres de estaciones a prefijos en los datos meteorológicos
            station_mapping = {
                "CEN-TRAF": "CEN-TRAF",
                "GIR-EPM": "V-GIR-EPM",
                "MED-FISC": "MED-FISC",
                "ITA-CJUS": "ITA-CJUS",
            }

            # Obtener el prefijo de la estación objetivo
            station_prefix = station_mapping.get(target_station, target_station)

            # Encontrar las columnas que pertenecen a la estación específica
            station_columns = [
                col
                for col in meteorolicas.columns
                if col.startswith(station_prefix) or col == "est"
            ]

            if len(station_columns) <= 1:  # Solo "est" o ninguna columna encontrada
                raise ValueError(
                    f"No se encontraron datos meteorológicos para la estación {target_station}"
                )

            # Crear DataFrame solo con datos de la estación específica
            df = meteorolicas[station_columns].copy()

            # Obtener los nombres de variables de la primera fila (excluyendo "est")
            variable_names = list(df.iloc[0][1:])

            # Crear nombres de columnas limpias
            df.columns = ["datetime"] + variable_names
            df.drop([0, 1], inplace=True)  # Eliminar filas de nombres de variables
            df.reset_index(drop=True, inplace=True)
        else:
            # Si no se especifica estación, procesar todas (comportamiento anterior)
            station_columns = [col for col in meteorolicas.columns if col != "est"]
            df = meteorolicas[["est"] + station_columns].copy()

            # Cambiar los nombres de las columnas usando la primera fila (nombres de variables)
            variable_names = list(df.iloc[0][1:])

            # Crear nombres únicos para las columnas agregando sufijos si es necesario
            unique_columns = []
            column_counts = {}

            for var_name in variable_names:
                if var_name in column_counts:
                    column_counts[var_name] += 1
                    unique_name = f"{var_name}_{column_counts[var_name]}"
                else:
                    column_counts[var_name] = 1
                    unique_name = var_name
                unique_columns.append(unique_name)

            df.columns = ["datetime"] + unique_columns
            df.drop([0, 1], inplace=True)
            df.reset_index(drop=True, inplace=True)

        # Convertir datetime y set index
        df["datetime"] = pd.to_datetime(df["datetime"])
        df.set_index("datetime", inplace=True)

        # Convertir pollutant a datetime index
        pollutant["datetime"] = pd.to_datetime(pollutant["datetime"])
        pollutant.set_index("datetime", inplace=True)

        # Alinear los índices de tiempo - usar solo el rango común
        common_start = max(df.index.min(), pollutant.index.min())
        common_end = min(df.index.max(), pollutant.index.max())

        # Filtrar ambos datasets al rango común
        df = df.loc[common_start:common_end]
        pollutant = pollutant.loc[common_start:common_end]

        # Agregar variables de pollutant según configuración
        if include_other_stations:
            # Agregar variables de pollutant para TODAS las estaciones
            for col in pollutant.columns:
                if col != "datetime":
                    df[f"Pollutant_{pollutant_name}_{col}"] = pollutant[col]
        # Si include_other_stations es False, no agregar datos de contaminantes de otras estaciones

        df = df.apply(pd.to_numeric, errors="coerce")

        # Eliminar columnas problemáticas si existen
        if "PLiquida_SSR" in df.columns:
            df.drop(columns=["PLiquida_SSR"], inplace=True)

        df.replace(0, np.nan, inplace=True)

        return df
