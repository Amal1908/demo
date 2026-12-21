
# ==========================================
# AUTONOMOUS DATA QUALITY INTELLIGENCE
# ==========================================

# Data handling
import pandas as pd
import numpy as np

# Visualization
import matplotlib.pyplot as plt
import seaborn as sns

# Machine Learning
from sklearn.ensemble import IsolationForest
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.preprocessing import OrdinalEncoder, StandardScaler
from sklearn.model_selection import train_test_split

# Graph Representation
import networkx as nx

# Text processing
import re

# Load dataset
def load_data():
    df = pd.read_csv("data/articles.csv")
    return df

# ==========================================
# DATA PREPROCESSING
# ==========================================

def preprocess_data(df):

    # Create a copy to preserve original data
    processed_df = df.copy()

    # Handle missing product descriptions
    processed_df['detail_desc'] = (
        processed_df['detail_desc'].fillna(
            "No Description Available"
        )
    )

    return processed_df
# Text preprocessing function
def clean_text(text):
    text = text.lower()
    text = re.sub(r'[^a-z0-9\s]', ' ', text)
    text = re.sub(r'\s+', ' ', text).strip()
    return text
def apply_tfidf(text_data):

    vectorizer = TfidfVectorizer(max_features=500)

    tfidf_matrix = vectorizer.fit_transform(text_data)

    return tfidf_matrix, vectorizer
def process_text_features(data):

    cleaned_text = data['detail_desc'].apply(clean_text)

    tfidf_matrix, vectorizer = apply_tfidf(cleaned_text)

    return tfidf_matrix, vectorizer
def get_tfidf_feature_names(vectorizer):

    feature_names = vectorizer.get_feature_names_out()

    return feature_names

def perform_correlation_analysis(art_fe):

    # Select numerical columns
    numerical_data = art_fe.select_dtypes(include=np.number)

    # Calculate correlation
    correlation_matrix = numerical_data.corr()

    # Plot correlation heatmap
    plt.figure(figsize=(12, 8))
    sns.heatmap(correlation_matrix, cmap='coolwarm', annot=False)

    plt.title("Feature Correlation Heatmap")
    plt.tight_layout()

    # Save visualization
    plt.savefig("outputs/correlation_heatmap.png")
    plt.close()

    return correlation_matrix
# ==========================================
# FEATURE ENGINEERING
# ==========================================


def feature_engineering(df):

    # Create a copy of the cleaned dataset
    art_fe = df.copy()

        # Clean product names and descriptions
    art_fe['clean_prod_name'] = art_fe['prod_name'].apply(clean_text)
    art_fe['clean_detail_desc'] = art_fe['detail_desc'].apply(clean_text)

    # Description-based features
    art_fe['desc_word_count'] = art_fe['detail_desc'].apply(
        lambda x: len(x.split())
    )

    art_fe['desc_char_count'] = art_fe['detail_desc'].apply(len)

    # Product name-based features
    art_fe['prod_name_word_count'] = art_fe['prod_name'].apply(
        lambda x: len(x.split())
    )

    art_fe['prod_name_char_count'] = art_fe['prod_name'].apply(len)

    # Word overlap feature
    art_fe['word_overlap'] = art_fe.apply(
        lambda row: len(
            set(row['prod_name'].lower().split()) &
            set(row['detail_desc'].lower().split())
        ),
        axis=1
    )

    # Category frequency feature
    category_frequency = art_fe['product_group_name'].value_counts()

    art_fe['category_frequency'] = art_fe['product_group_name'].map(
        category_frequency
    )

    return art_fe



# ==========================================
# EXPLORATORY DATA ANALYSIS
# ==========================================

import os
import matplotlib

matplotlib.use('Agg')

import matplotlib.pyplot as plt
import seaborn as sns


def perform_eda(art_fe):

    # Create output folder
    os.makedirs('outputs', exist_ok=True)

    # 1. Product group distribution
    category_counts = art_fe['product_group_name'].value_counts()

    print("\n--- Product Group Distribution ---")
    print(category_counts)

    # 2. Top 10 product groups
    print("\n--- Top 10 Product Groups ---")
    print(category_counts.head(10))

    # 3. Missing value analysis
    print("\n--- Missing Value Analysis ---")

    missing_values = art_fe.isnull().sum()

    print(missing_values[missing_values > 0])
    print("\nTotal missing values:", missing_values.sum())

    # 4. Numerical feature statistics
    numerical_columns = [
        'desc_word_count',
        'desc_char_count',
        'prod_name_word_count',
        'prod_name_char_count',
        'word_overlap',
        'category_frequency'
    ]

    print("\n--- Numerical Feature Statistics ---")
    print(art_fe[numerical_columns].describe())

    # 5. Histogram visualizations
    for column in numerical_columns:

        plt.figure(figsize=(8, 5))

        art_fe[column].hist(bins=30)

        plt.title(f'Distribution of {column}')
        plt.xlabel(column)
        plt.ylabel('Frequency')

        plt.tight_layout()

        plt.savefig(
            f'outputs/{column}_distribution.png',
            dpi=300
        )

        plt.close()

    print("\nFeature distribution plots saved successfully!")

    # 6. Correlation analysis
    correlation_matrix = art_fe[numerical_columns].corr()

    print("\n--- Correlation Matrix ---")
    print(correlation_matrix)

    # 7. Correlation heatmap
    plt.figure(figsize=(10, 7))

    sns.heatmap(
        correlation_matrix,
        annot=True,
        cmap='coolwarm',
        fmt='.2f',
        linewidths=0.5
    )

    plt.title('Correlation Heatmap of Text Features')
    plt.tight_layout()

    plt.savefig(
        'outputs/correlation_heatmap.png',
        dpi=300,
        bbox_inches='tight'
    )

    plt.close()

    print("\nCorrelation heatmap saved successfully!")

    return category_counts

# ==========================================
# MAIN EXECUTION
# ==========================================

if __name__ == "__main__":

    # Load dataset
    df = load_data()

    # Data preprocessing
    processed_df = preprocess_data(df)

    # Feature engineering
    art_fe = feature_engineering(processed_df)

    # Text Feature Extraction using TF-IDF
    tfidf_matrix, vectorizer = process_text_features(art_fe)

    print("\nTF-IDF transformation completed!")
    print("TF-IDF Matrix Shape:", tfidf_matrix.shape)

    # Exploratory Data Analysis
    category_counts = perform_eda(art_fe)

    print("\nProject preprocessing and EDA completed successfully!")
    print("Final dataset shape:", art_fe.shape)