import pandas as pd
import numpy as np

from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler
def detect_anomalies(data, contamination=0.01):

    # Select numerical features
    numerical_data = data.select_dtypes(include=np.number)

    # Handle missing values
    numerical_data = numerical_data.fillna(0)

    # Standardize numerical features
    scaler = StandardScaler()
    scaled_data = scaler.fit_transform(numerical_data)

    # Initialize Isolation Forest
    model = IsolationForest(
        contamination=contamination,
        random_state=42
    )

    # Detect anomalies
    predictions = model.fit_predict(scaled_data)

    # Store anomaly results
    data = data.copy()
    data['anomaly'] = predictions

    return data
def get_anomaly_summary(data):

    anomaly_counts = data['anomaly'].value_counts()

    total_records = len(data)
    normal_records = anomaly_counts.get(1, 0)
    anomalous_records = anomaly_counts.get(-1, 0)

    print("\n--- Anomaly Detection Summary ---")
    print("Total Records:", total_records)
    print("Normal Records:", normal_records)
    print("Anomalous Records:", anomalous_records)

    return anomaly_counts