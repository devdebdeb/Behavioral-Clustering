# src_v2/experiments.py (Turbo Mode)
import pandas as pd
import logging
from tqdm import tqdm
from sklearn.cluster import MiniBatchKMeans # <--- The Speedster
from sklearn.metrics import silhouette_score, davies_bouldin_score, calinski_harabasz_score
from config import ClusterConfig

logger = logging.getLogger(__name__)

def run_kmeans_experiments(df: pd.DataFrame, config: ClusterConfig) -> pd.DataFrame:
    results = []
    feature_cols = config.get_all_features()
    X = df[feature_cols].values
    
    logger.info(f"Starting experiments on {len(feature_cols)} features...")
    
    # Batch size = 4096 is a sweet spot for speed/stability on your data size
    iterator = tqdm(config.K_RANGE, desc="Running MiniBatchKMeans", unit="k")
    
    for k in iterator:
        try:
            # Rule 7: Deterministic
            model = MiniBatchKMeans(
                n_clusters=k, 
                random_state=config.RANDOM_SEED, 
                n_init=10,
                batch_size=4096 
            )
            
            labels = model.fit_predict(X)
            
            # Note: Metrics calculation is now the bottleneck, so we take a sample
            # for the Silhouette score to keep it fast (calculating sil on 280k rows is slow!)
            if len(X) > 20000:
                from sklearn.utils import resample
                X_sample, labels_sample = resample(X, labels, n_samples=20000, random_state=42)
                sil = silhouette_score(X_sample, labels_sample)
            else:
                sil = silhouette_score(X, labels)

            db = davies_bouldin_score(X, labels) # DB is fast, use full data
            ch = calinski_harabasz_score(X, labels)
            
            iterator.set_postfix({"Sil": f"{sil:.3f}"})
            
            logger.info(f"Finished K={k} | Sil: {sil:.4f} | DB: {db:.4f}")
            
            results.append({
                "k": k,
                "silhouette": sil,
                "davies_bouldin": db,
                "calinski_harabasz": ch
            })
            
        except Exception as e:
            logger.error(f"Failed run for K={k}: {e}")

    results_df = pd.DataFrame(results)
    config.RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    results_df.to_csv(config.RESULTS_PATH, index=False)
    
    return results_df