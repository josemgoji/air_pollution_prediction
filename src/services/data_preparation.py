import pandas as pd
from pathlib import Path
from typing import Tuple
from .feature_engineering import FeatureEngineeringService


class DataPreparationService:
    """
    Service for preparing selected features data: loading, splitting into train/validation/test sets.
    Test and validation sets are each 2 months long, taken from the end of the data.
    Can optionally use exogenous data for enrichment.
    """

    def __init__(self, use_exogenous: bool = True):
        """
        Initialize the DataPreparationService.

        Parameters:
        - use_exogenous: Whether to use exogenous data for enrichment
        Note: Feature engineering is ALWAYS enabled for better model performance
        """
        self.use_exogenous = use_exogenous
        self.use_feature_engineering = True  # Always enabled
        self.feature_engineering_service = FeatureEngineeringService()

    def load_and_split(
        self, selected_features_path: str, use_exogenous: bool = None
    ) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
        """
        Loads the selected features CSV and splits into train, validation, and test sets.
        - Test: last 2 months
        - Validation: previous 2 months before test
        - Train: everything before validation

        If use_exogenous is True, processes all columns in the dataset.
        If False, only processes the target column and datetime.

        Parameters:
        - selected_features_path: Path to the selected features CSV
        - use_exogenous: Whether to use exogenous data (overrides instance setting if provided)

        Returns:
        - Tuple of (train_df, val_df, test_df)
        """
        # Use parameter if provided, otherwise use instance setting
        use_exog = use_exogenous if use_exogenous is not None else self.use_exogenous

        # Load the data
        df = pd.read_csv(selected_features_path)
        df["datetime"] = pd.to_datetime(df["datetime"])
        df = df.sort_values("datetime").reset_index(drop=True)

        # If not using exogenous data, keep only datetime and target columns
        if not use_exog:
            if "target" not in df.columns:
                raise KeyError("Target column 'target' not found in the dataset")
            df = df[["datetime", "target"]].copy()

        # Determine the end date
        end_date = df["datetime"].max()

        # Test: last 2 months
        test_start = end_date - pd.DateOffset(months=2)
        test_df = df[df["datetime"] >= test_start].copy()

        # Validation: previous 2 months before test
        val_end = test_start
        val_start = val_end - pd.DateOffset(months=2)
        val_df = df[(df["datetime"] >= val_start) & (df["datetime"] < val_end)].copy()

        # Train: everything before validation
        train_df = df[df["datetime"] < val_start].copy()

        print(
            f"Train set: {len(train_df)} samples from {train_df['datetime'].min()} to {train_df['datetime'].max()}"
        )
        print(
            f"Validation set: {len(val_df)} samples from {val_df['datetime'].min()} to {val_df['datetime'].max()}"
        )
        print(
            f"Test set: {len(test_df)} samples from {test_df['datetime'].min()} to {test_df['datetime'].max()}"
        )

        if use_exog:
            print(f"Using exogenous data: {len(df.columns)} total columns")
        else:
            print("Using only target and datetime columns")

        return train_df, val_df, test_df

    def prepare_features_and_target(
        self,
        df: pd.DataFrame,
        target_col: str = "target",
        use_exogenous: bool = None,
    ) -> Tuple[pd.DataFrame, pd.Series]:
        """
        Separates features (X) and target (y) from the DataFrame.
        ALWAYS applies feature engineering for better model performance.

        If use_exogenous is True, uses all columns except target and datetime as features.
        If use_exogenous is False, creates minimal features (e.g., time-based features only).

        Parameters:
        - df: DataFrame with features and target
        - target_col: Name of the target column
        - use_exogenous: Whether to use exogenous data (overrides instance setting if provided)

        Returns:
        - Tuple of (X, y)
        """
        # Use parameter if provided, otherwise use instance setting
        use_exog = use_exogenous if use_exogenous is not None else self.use_exogenous

        if use_exog:
            # Always apply advanced feature engineering
            print("Applying feature engineering...")
            df_with_features = self.feature_engineering_service.build_features_from_df(
                df,
                time_col_name="datetime",
                target_col_name=target_col,
                stl_period=24,
            )
            # Use all columns except target and datetime as features
            X = df_with_features.drop(columns=[target_col, "datetime"])
            y = df_with_features[target_col]
        else:
            # Create minimal features (e.g., time-based features)
            X = pd.DataFrame(index=df.index)
            X["hour"] = df["datetime"].dt.hour
            X["day_of_week"] = df["datetime"].dt.dayofweek
            X["month"] = df["datetime"].dt.month
            X["day_of_year"] = df["datetime"].dt.dayofyear
            y = df[target_col]

        return X, y
