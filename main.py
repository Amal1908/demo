import pandas as pd
import numpy as np
import os
import inspect



# Model and preprocessing
from src.model import (
    load_data,
    preprocess_data,
    perform_eda,
    feature_engineering,
    process_text_features,
    get_tfidf_feature_names,
    perform_correlation_analysis
)

# Numerical anomaly detection
from src.anomaly_detection import (
    detect_anomalies,
    get_anomaly_summary
)

# Semantic anomaly detection
from src.semantic_anomaly import (
    detect_semantic_anomalies,
    get_semantic_summary
)

# Graph analysis
from src.graph_representation import (
    create_product_graph,
    detect_graph_anomalies,
    get_graph_summary
)
print(inspect.getsource(detect_graph_anomalies))
print("Imported from:", inspect.getfile(detect_graph_anomalies))

# Self-correction
from src.self_correction import apply_self_correction

# ==========================================
# MAIN EXECUTION PIPELINE
# ==========================================

def main():

    # Step 1: Load dataset
    df = load_data()

    # Step 2: Preprocess dataset
    df = preprocess_data(df)

    # Step 3: Feature Engineering
    art_fe = feature_engineering(df)

    # Step 4: Text Feature Processing
    tfidf_matrix, vectorizer = process_text_features(art_fe)

    # Step 5: Exploratory Data Analysis
    perform_eda(art_fe)
    # Step 6: Numerical Anomaly Detection
    numerical_anomalies = detect_anomalies(art_fe)

    numerical_summary = get_anomaly_summary(numerical_anomalies)
    # Step 7: Semantic Anomaly Detection
    semantic_anomalies = detect_semantic_anomalies(art_fe)

    semantic_summary = get_semantic_summary(semantic_anomalies)
    # Step 8: Graph Analysis
    product_graph = create_product_graph(art_fe)

    graph_anomalies = detect_graph_anomalies(product_graph)
    print("Degree-1 anomalies:", sum(graph_anomalies.values()))
    print("Degree-2 normal:", len(graph_anomalies) - sum(graph_anomalies.values()))

    graph_summary = get_graph_summary(
        product_graph,
        graph_anomalies
    )
    # Step 9: Self-Correction
    corrected_data, changed_records = apply_self_correction(art_fe)
if __name__ == "__main__":
    main()   