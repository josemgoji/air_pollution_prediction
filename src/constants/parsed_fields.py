from pathlib import Path

# Raíz del proyecto (asumiendo que este archivo vive en: src/constants/parsed_fields.py).
# Si tu estructura difiere, ajusta el número de "parents".
PROJECT_ROOT = Path(__file__).resolve().parents[2]

# Directorio de datos y ruta al CSV
DATA_DIR = PROJECT_ROOT / "data"
PATH: Path = DATA_DIR / "raw/Datos_SO2_2021_2024.csv"  # <-- cambia el nombre si aplica
SAVE_PATH: Path = DATA_DIR / "stage/cleaned_data.csv"  # donde guardar el CSV limpio

# Paths for exogenous data
CALIDAD_SO2_PATH: Path = DATA_DIR / "raw/Calidad_SO2_2021_2024.csv"
SO2_PATH: Path = DATA_DIR / "raw/Datos_SO2_2021_2024.csv"
METEO_PATH: Path = DATA_DIR / "raw/Datos_Meteo_2021_2024.csv"
STAGE_DIR: Path = DATA_DIR / "stage"
# Campos del dataset
TARGET: str = "calidad_CEN-TRAF"         # variable objetivo
DATE_COLUMN: str = "datetime"  # nombre de la columna de fecha/hora en el CSV

# Variables para limpieza y análisis (según test.ipynb)
SO2_COL: str = "SO2"
TAIRE_COL: str = "TAire10_SSR"
