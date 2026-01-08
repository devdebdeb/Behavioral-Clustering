# src_v2/main.py
import logging
import sys
from config import ClusterConfig
from data_loader import load_and_validate_data
from features import scale_features
from experiments import run_kmeans_experiments
# from profiling import run_profiling  # Keep this for Phase IV

# Rule 11: Structured Logging
logging.basicConfig(
    level=logging.INFO, 
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[logging.StreamHandler(sys.stdout)]
)
logger = logging.getLogger("RFM_Guardian")

def main(smoke_test: bool = False):
    logger.info("🚀 Pipeline Initiated.")
    
    # 1. Initialize Config (The Source of Truth)
    config = ClusterConfig()
    
    # 2. Load Data (Rule 8: Fail Fast)
    logger.info("Phase I: Data Loading...")
    df_raw = load_and_validate_data(config)
    
    # Rule 10: Smoke Test Logic
    if smoke_test:
        logger.warning("⚠️ SMOKE TEST ACTIVE: Running on top 50 rows only.")
        df_raw = df_raw.head(50)
        config.K_RANGE = range(2, 4)

    # 3. Feature Engineering (Rule 12: Tested Transformations)
    # Applies PowerTransformer (Yeo-Johnson) to fix the skewness issue
    logger.info("Phase II: Scaling Features (Power Transformation)...")
    df_scaled = scale_features(df_raw, config)
    
    # 4. Experiment Orchestration (Rule 7: Deterministic Operations)
    logger.info("Phase III: Running Experiments...")
    results_df = run_kmeans_experiments(df_scaled, config)

    # 5. Immediate Feedback Table
    try:
        from tabulate import tabulate
        print("\n" + tabulate(results_df, headers="keys", tablefmt="github", floatfmt=".4f"))
    except ImportError:
        print("\n", results_df)

    # Phase IV: Profiling
    # (Commented out until we select the best K from the results above)
    # logger.info("Phase IV: Profiling Best Model...")
    # run_profiling(df_scaled, config, best_k=3)
    
    logger.info(f"✅ Pipeline Complete. Full results at: {config.RESULTS_PATH}")

if __name__ == "__main__":
    is_smoke = "--smoke" in sys.argv
    main(smoke_test=is_smoke)