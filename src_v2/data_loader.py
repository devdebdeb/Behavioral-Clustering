# data_loader.py
import pandas as pd
import logging
import sys
from config import ClusterConfig

# Rule 11: Structured Logging
logger = logging.getLogger(__name__)

def validate_schema(df: pd.DataFrame, config: ClusterConfig) -> None:
    """
    Rule 8: Fail fast if columns are missing or types are wrong.
    """
    # Fix: Get features from the config instance method, not static class attribute
    expected_cols = config.get_all_features()
    
    missing_cols = [col for col in expected_cols if col not in df.columns]
    
    if missing_cols:
        error_msg = f"CRITICAL: Schema Violation. Missing columns: {missing_cols}"
        logger.error(error_msg)
        raise ValueError(error_msg)
    
    # Rule 8: Type Validation Contracts
    # Check that critical metrics are numeric
    numeric_checks = ["URGENCY_INDEX", "BASKET_COMPLEXITY", "SHARE_TRUST"]
    for col in numeric_checks:
        if col in df.columns and not pd.api.types.is_numeric_dtype(df[col]):
            logger.error(f"Column '{col}' must be numeric, got {df[col].dtype}")
            raise TypeError(f"Column '{col}' must be numeric.")

    logger.info("✅ Schema validation passed.")

def load_and_validate_data(config: ClusterConfig) -> pd.DataFrame:
    """
    Loads data using the path in config and runs validation.
    """
    path = config.RAW_DATA_PATH
    
    try:
        logger.info(f"Loading data from {path}...")
        
        # Rule 9: Read from Source
        if not path.exists():
            logger.critical(f"❌ File not found at {path}.")
            # Help the user debug paths
            logger.info(f"Current working directory: {sys.path[0]}")
            raise FileNotFoundError(f"File not found at {path}")

        df = pd.read_csv(path)
        
        # Validate immediately upon loading
        validate_schema(df, config)
        
        # Clean nulls for the selected features (avoid downstream sklearn errors)
        # We only drop rows that are missing values in the COLUMNS WE CARE ABOUT
        features = config.get_all_features()
        initial_count = len(df)
        df_clean = df.dropna(subset=features)
        
        if len(df_clean) < initial_count:
            logger.warning(f"⚠️ Dropped {initial_count - len(df_clean)} rows containing NaNs in feature columns.")
            
        return df_clean

    except Exception as e:
        logger.critical(f"❌ Data loading failed: {e}")
        raise e