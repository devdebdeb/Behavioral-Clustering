# features.py
import pandas as pd
import numpy as np
from sklearn.preprocessing import MinMaxScaler
from config import ClusterConfig
import logging

# Rule 11: Structured Logging
logger = logging.getLogger(__name__)

def clean_routine_score(score: float) -> float:
    """
    Handles null ROUTINE_SCORE by treating it as 'High Chaos' (0.0).
    Rule 12: Unit Testable Transformation.
    """
    if pd.isna(score):
        return 0.0
    return float(score)

def scale_features(df: pd.DataFrame, config: ClusterConfig) -> pd.DataFrame:
    """
    Applies domain cleaning and scales magnitude features to [0, 1].
    Rule 9: Immutable Data Lineage (Returns a copy).
    """
    df_scaled = df.copy()
    
    # 1. Domain Specific Cleaning
    if 'ROUTINE_SCORE' in df_scaled.columns:
        df_scaled['ROUTINE_SCORE'] = df_scaled['ROUTINE_SCORE'].apply(clean_routine_score)
        logger.info("Applied cleaning to ROUTINE_SCORE.")

    # 2. Scaling Magnitude Features
    # We use MinMaxScaler to preserve the distribution shape but fit it to 0-1
    scaler = MinMaxScaler()
    
    magnitude_cols = config.MAGNITUDE_FEATURES
    
    # Validation check before scaling
    missing = [c for c in magnitude_cols if c not in df_scaled.columns]
    if missing:
        logger.warning(f"⚠️ Columns to scale not found: {missing}")
    
    present_cols = [c for c in magnitude_cols if c in df_scaled.columns]
    
    if present_cols:
        logger.info(f"Scaling magnitude features: {present_cols}")
        df_scaled[present_cols] = scaler.fit_transform(df_scaled[present_cols])
    
    return df_scaled

# --- Rule 12: Unit Test / Smoke Test ---
if __name__ == "__main__":
    print("Running Smoke Test on Feature Engineering...")
    
    # Mock Config
    mock_config = ClusterConfig()
    mock_config.MAGNITUDE_FEATURES = ["dist_addr", "basket_comp"]
    
    # Mock Data (One feature small, one large)
    test_df = pd.DataFrame({
        "dist_addr": [0, 10, 20],      # Needs scaling
        "basket_comp": [0, 50, 100],   # Needs scaling
        "ratio_col": [0.1, 0.5, 0.9],  # Should not change
        "ROUTINE_SCORE": [0.5, np.nan, 0.8] # Needs cleaning
    })
    
    # Run Transformation
    result = scale_features(test_df, mock_config)
    
    # Assertions
    # 1. Scaling check
    assert result["dist_addr"].max() == 1.0, "Max scaling failed"
    assert result["dist_addr"].min() == 0.0, "Min scaling failed"
    
    # 2. Ratio check (immutability)
    assert result["ratio_col"].iloc[0] == 0.1, "Ratio column was incorrectly modified"
    
    # 3. Cleaning check
    assert result["ROUTINE_SCORE"].iloc[1] == 0.0, "NaN Routine Score not filled with 0.0"
    
    print("✅ Test Passed: Scaling and Cleaning logic is correct.")