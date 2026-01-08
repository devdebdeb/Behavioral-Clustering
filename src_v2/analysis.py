import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from config import ClusterConfig
from data_loader import load_data
from features import preprocess_features
import logging
import sys

# Rule 11: Logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')
logger = logging.getLogger("RFM_Analysis")

def train_final_model(X: pd.DataFrame, k: int = 3):
    """Refits the model on the chosen K."""
    logger.info(f"Training final K-Means model with K={k}...")
    model = KMeans(n_clusters=k, random_state=ClusterConfig.RANDOM_SEED, n_init=10)
    labels = model.fit_predict(X)
    return labels

def generate_snake_plot(df: pd.DataFrame, labels: np.ndarray):
    """
    Creates a standardized snake plot to visualize cluster differences.
    Rule: Standardize data first so magnitude doesn't hide patterns.
    """
    logger.info("Generating Snake Plot...")
    
    # 1. Create a temporary dataframe with labels
    df_temp = df.copy()
    df_temp['Cluster'] = labels
    
    # 2. Standardize features for comparison (Z-Score)
    scaler = StandardScaler()
    df_scaled = pd.DataFrame(scaler.fit_transform(df), columns=df.columns)
    df_scaled['Cluster'] = labels
    
    # 3. Melt for Seaborn
    df_melt = pd.melt(
        df_scaled, 
        id_vars=['Cluster'], 
        value_vars=df.columns, 
        var_name='Feature', 
        value_name='Standardized Score'
    )
    
    # 4. Plot
    plt.figure(figsize=(12, 6))
    sns.lineplot(data=df_melt, x='Feature', y='Standardized Score', hue='Cluster', palette='viridis', marker='o')
    plt.xticks(rotation=45, ha='right')
    plt.title('Cluster Snake Plot (Standardized Behavior)')
    plt.tight_layout()
    
    # 5. Save (Rule 9: Don't just show, save artifact)
    output_path = "cluster_snake_plot.png"
    plt.savefig(output_path)
    logger.info(f"🐍 Snake Plot saved to {output_path}")

def calculate_feature_importance(X: pd.DataFrame, labels: np.ndarray):
    """
    Trains a Random Forest to predict the cluster label.
    The most important features are the ones that drive the segmentation.
    """
    logger.info("Calculating Feature Importance via Random Forest...")
    
    rf = RandomForestClassifier(n_estimators=100, random_state=ClusterConfig.RANDOM_SEED)
    rf.fit(X, labels)
    
    feature_importance = pd.DataFrame({
        'Feature': X.columns,
        'Importance': rf.feature_importances_
    }).sort_values(by='Importance', ascending=False)
    
    print("\n--- Key Drivers of Segmentation ---")
    print(feature_importance.to_markdown(index=False))
    
    feature_importance.to_csv("feature_importance.csv", index=False)
    logger.info("Feature importance saved to feature_importance.csv")

def run_analysis():
    # 1. Load & Preprocess
    df_raw = load_data(ClusterConfig.RAW_DATA_PATH)
    df_clean = preprocess_features(df_raw)
    X = df_clean[ClusterConfig.FEATURES]
    
    # 2. Train Best Model (K=5)
    labels = train_final_model(X, k=5)
    
    # 3. Generate Insights
    generate_snake_plot(X, labels)
    calculate_feature_importance(X, labels)
    
    # 4. Apply Human-Readable Labels
    persona_map = {
        0: "Ecosystem Power User",
        1: "Panic Buyer",
        2: "True Regular",
        3: "The Browser",
        4: "Foodie"
    }
    
    df_final = df_raw.copy()
    df_final['CLUSTER'] = labels
    df_final['PERSONA'] = df_final['CLUSTER'].map(persona_map)
    
    # 5. Save
    df_final.to_csv(ClusterConfig.PROCESSED_DATA_PATH, index=False)
    logger.info(f"✅ Final labeled dataset saved to {ClusterConfig.PROCESSED_DATA_PATH}")

if __name__ == "__main__":
    run_analysis()