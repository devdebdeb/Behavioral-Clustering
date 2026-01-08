# config.py
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import List
from dotenv import load_dotenv

load_dotenv()

@dataclass
class ClusterConfig:
    # --- Paths (Rule 9: Immutable Data Lineage) ---
    # Updated default to match the new CSV file you uploaded
    RAW_DATA_PATH: Path = Path(os.getenv("RAW_DATA_PATH", "data_v2/raw/Queries Base - Clusterização V2(2).csv"))
    PROCESSED_DATA_PATH: Path = Path(os.getenv("PROCESSED_DATA_PATH", "processed/df_scaled.csv"))
    RESULTS_PATH: Path = Path(os.getenv("RESULTS_PATH", "results/experiments.csv"))

    # --- Hyperparameters (Rule 3 & 7) ---
    RANDOM_SEED: int = int(os.getenv("RANDOM_SEED", 42))
    K_RANGE: range = range(2, 12) # Expanded range for better exploration

    # --- Feature Groups ---
    # Group 1: Features already in 0-1 range (No scaling needed)
    RATIO_FEATURES: List[str] = field(default_factory=lambda: [
        "URGENCY_INDEX", 
        "ROUTINE_SCORE", 
        "LUNCH_ORDERS_SHARE", 
        "WEEKEND_ORDERS_SHARE", 
        "PAYMENT_FRICTION", 
        "NON_FOOD_SHARE",
        "EXPLORATION_RATE", 
        "SHARE_VICE", 
        "SHARE_TRUST",       
        "SUBSIDY_DEPENDENCE" 
    ])
    
    # Group 2: Features requiring scaling (Magnitude > 1)
    MAGNITUDE_FEATURES: List[str] = field(default_factory=lambda: [
        "DISTINCT_ADDRESSES",
        "VERTICAL_DIVERSITY", 
        "BASKET_COMPLEXITY"
    ])

    def get_all_features(self) -> List[str]:
        """Returns the combined list of all features for the model."""
        return self.RATIO_FEATURES + self.MAGNITUDE_FEATURES