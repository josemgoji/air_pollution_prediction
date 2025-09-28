import os
from pathlib import Path
from src.services.data_manager import DataManager
from src.services.outlier_cleaner import DataCleaning
from src.services.imputation import ImputationService
from src.constants.parsed_fields import STAGE_DIR


class PreprocessingPipeline:
    def __init__(self):
        self.dm = DataManager()
        self.cleaner = DataCleaning(
            contamination=0.01,  # Nivel de contaminación para Isolation Forest
            random_state=42      # Semilla para reproducibilidad
        )
        self.imputer = ImputationService()

    def run(self, pollutant: str, station: str, calidad_path, pollutant_path, meteo_path):
        df = self.dm.load(
            target_col=station,
            calidad_path=calidad_path,
            pollutant_path=pollutant_path,
            meteo_path=meteo_path,
            stage_dir=STAGE_DIR,
            pollutant_name=pollutant
        )  # Cargar el DataFrame original con datos exógenos

        # Establecer datetime como índice para el procesamiento
        df.set_index('datetime', inplace=True)
        
        ## load data information#######
        print(df.columns)
        print(df.info())

        # Limpiar los datos y obtener el resultado
        result = self.cleaner.clean_data(df)

        # Acceder al DataFrame limpio
        df_clean = result.df
        
        ## clean data information#######
        print(df_clean.columns)
        print(df_clean.info())
        
        # Crear carpeta para guardar imágenes
        images_folder = Path('images') / f"{pollutant}_{station}"
        images_folder.mkdir(parents=True, exist_ok=True)

        # Graficar outliers univariables
        uni_save_path = images_folder / f"outliers_univariables_{station}_{pollutant}.png"
        result.plot_univariate_outliers(column='target', x_label="Fecha", y_label=pollutant, title=f"Outliers Univariables en {station} {pollutant}", save_path=str(uni_save_path))

        # Graficar outliers multivariables
        multi_save_path = images_folder / f"outliers_multivariables_{station}_{pollutant}.png"
        result.plot_multivariate_outliers(outlier_col="Curtosis_outlier", pollutant=pollutant, station=station, save_path=str(multi_save_path))

        #Imputar valores faltantes
        imputation_result = self.imputer.impute(df_clean)

        #Acceder al DataFrame imputado
        df_imputed = imputation_result.df

        ## imputed data information#######
        print(df_imputed.columns)
        print(df_imputed.info())

        # Graficar imputación
        imp_save_path = images_folder / f"imputation_{station}_{pollutant}.html"
        fig = self.imputer.plot_imputation(df_clean, df_imputed, pollutant=pollutant, station=station, save_path=str(imp_save_path))

        # Crear carpeta para el contaminante y estación
        folder_path = STAGE_DIR / f"{pollutant}/"
        os.makedirs(folder_path, exist_ok=True)

        # Guardar el DataFrame imputado
        self.dm.save(df_imputed, path=folder_path / f"clean_df_{station}.csv")

# Ejecutar el pipeline
