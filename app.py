import streamlit as st
import pandas as pd
import os
import tempfile

# ==========================================
# PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="Autonomous Data Quality Intelligence",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ==========================================
# DASHBOARD HEADER
# ==========================================

st.title("📊 Autonomous Data Quality Intelligence")

st.markdown(
    """
    ### H&M Product Dataset Analysis

    An intelligent data quality system combining:
    - Numerical Anomaly Detection
    - Semantic Anomaly Detection
    - Graph Representation Learning
    - Self-Correcting Machine Learning
    """
)

st.divider()

# ==========================================
# LOAD DATASET
# ==========================================

@st.cache_data
def load_dataset():

    import gdown

    file_id = "1WzYGiIJqgvKTF-hZfAMkKZYefd8gI9gm"

    output_path = os.path.join(
        tempfile.gettempdir(),
        "articles.csv"
    )

<<<<<<< HEAD
    gdown.download(
        id=file_id,
        output=output_path,
        quiet=False
    )
=======
    if not os.path.exists(output_path):
        gdown.download(
            id=file_id,
            output=output_path,
            quiet=False
        )
>>>>>>> 50bc9becc9154c8f88427da09bcf2c1d6bf2b43c

    return pd.read_csv(output_path)


df = load_dataset()

# ==========================================
# SIDEBAR NAVIGATION
# ==========================================

st.sidebar.title("Navigation")

page = st.sidebar.radio(
    "Go to",
    [
        "Dashboard Overview",
        "Dataset Preview",
        "Anomaly Detection",
        "Self-Correction",
        "EDA Visualizations"
    ]
)

st.sidebar.divider()
st.sidebar.caption("Autonomous Data Quality Intelligence")

# ==========================================
# DASHBOARD OVERVIEW
# ==========================================

if page == "Dashboard Overview":

    st.header("Dataset Overview")

    col1, col2, col3 = st.columns(3)

    col1.metric("Total Records", f"{df.shape[0]:,}")
    col2.metric("Total Features", df.shape[1])
    col3.metric("Missing Values", int(df.isnull().sum().sum()))

# ==========================================
# DATASET PREVIEW
# ==========================================

elif page == "Dataset Preview":

    st.header("Dataset Preview")

    st.dataframe(
        df.head(10),
        use_container_width=True
    )

# ==========================================
# ANOMALY DETECTION
# ==========================================

elif page == "Anomaly Detection":

    st.header("Anomaly Detection")

    anomaly_path = "outputs/baseline_anomalies.csv"

    if os.path.exists(anomaly_path):

        output_df = pd.read_csv(anomaly_path)

        st.subheader("Baseline Anomalies")

        st.write("Detected Anomalies:", len(output_df))

        st.dataframe(
            output_df.head(10),
            use_container_width=True
        )

        st.download_button(
            label="Download Baseline Anomalies",
            data=output_df.to_csv(index=False),
            file_name="baseline_anomalies.csv",
            mime="text/csv"
        )

    else:

        st.warning("Baseline anomalies file not found.")

# ==========================================
# SELF-CORRECTION
# ==========================================

elif page == "Self-Correction":

    st.header("Self-Correction")

    output_files = {
        "Final Corrected Data": "outputs/final_corrected_data.csv",
        "Correction Map": "outputs/correction_map.csv"
    }

    for title, path in output_files.items():

        if os.path.exists(path):

            st.subheader(title)

            output_df = pd.read_csv(path)

            st.write("Records:", len(output_df))

            st.dataframe(
                output_df.head(10),
                use_container_width=True
            )

            st.download_button(
                label=f"Download {title}",
                data=output_df.to_csv(index=False),
                file_name=os.path.basename(path),
                mime="text/csv"
            )

        else:

            st.warning(f"{title} file not found.")

# ==========================================
# EDA VISUALIZATIONS
# ==========================================

elif page == "EDA Visualizations":

    st.header("Exploratory Data Analysis")

    image_folder = "outputs"

    if os.path.exists(image_folder):

        image_files = [
            f for f in os.listdir(image_folder)
            if f.lower().endswith((".png", ".jpg", ".jpeg"))
        ]

        if image_files:

            for image_file in image_files:

                st.subheader(
                    image_file.rsplit(".", 1)[0].replace("_", " ")
                )

                st.image(
                    os.path.join(image_folder, image_file),
                    use_container_width=True
                )

        else:

            st.info("No visualization images found.")

    else:

        st.warning("Visualization folder not found.")
