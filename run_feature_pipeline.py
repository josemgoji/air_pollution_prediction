#!/usr/bin/env python3
"""
Script to run the feature pipeline for CEN-TRAF station using RFECV.
"""

import sys
from pathlib import Path
from src.pipelines.data_pipeline import PreprocessingPipeline
from src.constants.parsed_fields import CALIDAD_SO2_PATH, SO2_PATH, METEO_PATH, STAGE_DIR


# Add src to path
sys.path.insert(0, str(Path(__file__).parent / 'src'))

from src.pipelines.feature_pipeline import FeaturePipeline

def main():
    station = 'CEN-TRAF'
    method = 'rfecv'

    try:
        print(f"Initializing pipeline for station: {station}")
        pipeline = FeaturePipeline(station=station)

        print("Loading data...")
        df = pipeline.load_data()
        print(f"Data loaded: {df.shape}")

        print("Creating features...")
        df_feat = pipeline.create_features(df)
        print(f"Features created: {df_feat.shape}")

        print(f"Selecting features using {method}...")
        selected_cols = pipeline.select_features(df_feat, method=method)
        print(f"Selected features: {selected_cols}")

        print("Running full pipeline...")
        df_final = pipeline.run(method=method)
        print(f"Final dataframe: {df_final.shape}")

        print("Saving results...")
        pipeline.save(df_final, method=method)

        print("Pipeline completed successfully!")

    except Exception as e:
        print(f"Error: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)

if __name__ == '__main__':
    main()
    
pipeline = PreprocessingPipeline()
pipeline.run(
    pollutant="SO2",
    station="CEN-TRAF",
    calidad_path=CALIDAD_SO2_PATH,
    pollutant_path=SO2_PATH,
    meteo_path=METEO_PATH
)