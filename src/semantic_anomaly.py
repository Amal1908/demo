import pandas as pd
import numpy as np

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
def detect_semantic_anomalies(data):

    # Prepare product descriptions
    descriptions = data['detail_desc'].fillna('')

    # Convert text into TF-IDF vectors
    vectorizer = TfidfVectorizer(max_features=500)
    tfidf_matrix = vectorizer.fit_transform(descriptions)

    # Calculate average similarity in batches
    batch_size = 256
    average_similarity = np.zeros(tfidf_matrix.shape[0])

    for start in range(0, tfidf_matrix.shape[0], batch_size):

        end = min(start + batch_size, tfidf_matrix.shape[0])

        similarity_matrix = cosine_similarity(
            tfidf_matrix[start:end],
            tfidf_matrix
        )

        average_similarity[start:end] = similarity_matrix.mean(axis=1).ravel()

    # Identify unusual descriptions
    threshold = np.percentile(average_similarity, 5)

    data = data.copy()
    data['semantic_anomaly'] = (
        average_similarity < threshold
    ).astype(int)

    return data
def get_semantic_summary(data):

    anomaly_count = data['semantic_anomaly'].sum()
    normal_count = len(data) - anomaly_count

    print("\n--- Semantic Anomaly Summary ---")
    print("Total Records:", len(data))
    print("Normal Descriptions:", normal_count)
    print("Unusual Descriptions:", anomaly_count)

    return anomaly_count