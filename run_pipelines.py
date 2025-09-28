#!/usr/bin/env python3
"""
Script to run the data preprocessing pipeline or feature pipeline with configurable station and pollutant.
"""

import sys
import argparse
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent / 'src'))

from src.pipelines.data_pipeline import PreprocessingPipeline
from src.pipelines.feature_pipeline import FeaturePipeline
from src.constants.parsed_fields import CALIDAD_SO2_PATH, SO2_PATH, METEO_PATH


def main():
    parser = argparse.ArgumentParser(description="Run data or feature pipeline")
    parser.add_argument('pipeline', choices=['data', 'feature'], help='Which pipeline to run')
    parser.add_argument('--station', default='CEN-TRAF', help='Station name (default: CEN-TRAF)')
    parser.add_argument('--pollutant', default='SO2', help='Pollutant name (default: SO2)')
    parser.add_argument('--method', default='rfecv', choices=['rfecv', 'lasso'], help='Feature selection method (default: rfecv)')

    args = parser.parse_args()

    try:
        if args.pipeline == 'data':
            print(f"Running data pipeline for station: {args.station}, pollutant: {args.pollutant}")
            pipeline = PreprocessingPipeline()
            pipeline.run(
                pollutant=args.pollutant,
                station=args.station,
                calidad_path=CALIDAD_SO2_PATH,
                pollutant_path=SO2_PATH,
                meteo_path=METEO_PATH
            )
            print("Data pipeline completed successfully!")

        elif args.pipeline == 'feature':
            print(f"Running feature pipeline for station: {args.station}, pollutant: {args.pollutant}, method: {args.method}")
            stage_dir = f'data/stage/{args.pollutant}'
            pipeline = FeaturePipeline(station=args.station, stage_dir=stage_dir)
            df_final = pipeline.run(method=args.method)
            pipeline.save(df_final, method=args.method)
            print("Feature pipeline completed successfully!")

    except Exception as e:
        print(f"Error: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)


if __name__ == '__main__':
    main()