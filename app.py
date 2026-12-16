import os
import json
import tempfile
from io import BytesIO

import rasterio
import streamlit as st
import tensorflow as tf
import numpy as np
import pandas as pd
import plotly.express as px

from PIL import Image
from tensorflow.keras.applications.resnet50 import preprocess_input

from batch_processing.dataset_analyzer import process_image_batch

from geospatial.analyzer import (
    analyze_geotiff,
    export_results,
    CLASS_COLORS,
    find_rgb_bands
)

from landcover.segmenter import (
    load_rgb_image,
    predict_segmentation,
    get_class_distribution
)

# ============================================================
# HELPER FUNCTIONS
# ============================================================

def _png_bytes(image):
    buffer = BytesIO()
    image.save(buffer, format="PNG")
    return buffer.getvalue()


# ============================================================
# PAGE CONFIGURATION
# ============================================================

# ============================================================
# PAGE CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="TerraVision",
    page_icon="🌍",
    layout="wide",
    initial_sidebar_state="collapsed"
)


# ============================================================
# CLASS NAMES AND COLORS
# ============================================================

class_names = [
    "AnnualCrop",
    "Forest",
    "HerbaceousVegetation",
    "Highway",
    "Industrial",
    "Pasture",
    "PermanentCrop",
    "Residential",
    "River",
    "SeaLake"
]

if isinstance(CLASS_COLORS, dict):

    CLASS_COLORS_HEX = {
        name: "#{:02x}{:02x}{:02x}".format(*CLASS_COLORS[name])
        for name in class_names
        if name in CLASS_COLORS
    }

else:

    CLASS_COLORS_HEX = {
        name: "#{:02x}{:02x}{:02x}".format(*rgb)
        for name, rgb in zip(class_names, CLASS_COLORS)
    }

@st.cache_resource
def load_unet_model():

    model_path = "models/landcover_unet.keras"

    if not os.path.exists(model_path):
        raise FileNotFoundError(
            f"U-Net model not found: {model_path}"
        )

    return tf.keras.models.load_model(
        model_path,
        compile=False
    )


try:
    unet_model = load_unet_model()
except Exception as e:
    unet_model = None
    unet_load_error = str(e)
else:
    unet_load_error = None
# ============================================================
# LOAD MODEL
# ============================================================

@st.cache_resource
def load_model():

    model_path = "models/terravision_resnet50.keras"

    if not os.path.exists(model_path):
        raise FileNotFoundError(
            f"Model file not found: {model_path}"
        )

    return tf.keras.models.load_model(model_path)


try:
    model = load_model()

except Exception as e:

    st.error(f"Unable to load TerraVision model: {e}")
    st.stop()


# ============================================================
# CUSTOM CSS
# ============================================================

st.markdown("""
<style>

.stApp {
    background:
        radial-gradient(circle at 80% 0%, #123447 0%, transparent 35%),
        linear-gradient(135deg, #061321, #0a1928, #07111d);
    color: #f1f5f9;
}

#MainMenu, footer, header {
    visibility: hidden;
}

.block-container {
    max-width: 1450px;
    padding-top: 1.5rem;
    padding-bottom: 3rem;
}

h1, h2, h3 {
    color: #f1f5f9;
}

.brand {
    font-size: 27px;
    font-weight: 800;
    color: #f8fafc;
    letter-spacing: 1px;
}

.brand span {
    color: #36d6b0;
}

.subtitle {
    color: #91a9bb;
    font-size: 13px;
    letter-spacing: 2px;
}

.hero {
    padding: 42px;
    border-radius: 20px;
    background: linear-gradient(
        110deg,
        rgba(13, 43, 62, 0.95),
        rgba(10, 76, 76, 0.65),
        rgba(8, 25, 43, 0.95)
    );
    border: 1px solid #24505b;
    margin-top: 20px;
    margin-bottom: 25px;
}

.hero-title {
    font-size: 48px;
    font-weight: 800;
    margin-bottom: 8px;
}

.hero-description {
    color: #b8cbd8;
    font-size: 17px;
}

.metric-card {
    background: #10263a;
    border: 1px solid #244257;
    border-radius: 15px;
    padding: 22px;
}

.metric-value {
    font-size: 28px;
    font-weight: 700;
    color: #36d6b0;
}

.metric-label {
    color: #a9bdcc;
    font-size: 14px;
}

.result-card {
    background: #102a3b;
    border: 1px solid #28766e;
    padding: 25px;
    border-radius: 16px;
}

.result-class {
    font-size: 30px;
    font-weight: 700;
    color: #36d6b0;
}

div.stButton > button {
    background: linear-gradient(90deg, #10a987, #087f82);
    color: white;
    border: none;
    border-radius: 10px;
    padding: 12px 25px;
    font-weight: 600;
    width: 100%;
}

div.stButton > button:hover {
    background: #0b927d;
    color: white;
    border: none;
}

.stRadio > div {
    gap: 12px;
}

.stRadio label {
    color: #c5d4df !important;
}

[data-testid="stFileUploader"] {
    background: #10263a;
    border: 1px dashed #3b7180;
    border-radius: 14px;
    padding: 15px;
}

hr {
    border-color: #234052;
}

</style>
""", unsafe_allow_html=True)


# ============================================================
# TOP NAVIGATION
# ============================================================

page_options = [
    "Overview",
    "Classify",
    "Batch Analysis",
    "Geospatial Analysis",
    "Land Cover",
    "Land Cover Segmentation",
    "Performance",
    "About"
]

if "selected_page" not in st.session_state:
    st.session_state["selected_page"] = "Overview"

col1, col2 = st.columns([1, 3])

with col1:

    st.markdown(
        '<div class="brand">TERRA<span>VISION</span></div>'
        '<div class="subtitle">SATELLITE INTELLIGENCE</div>',
        unsafe_allow_html=True
    )

with col2:

    page = st.radio(
        "Navigation",
        page_options,
        horizontal=True,
        label_visibility="collapsed",
        key="selected_page"
    )

st.divider()


# ============================================================
# OVERVIEW
# ============================================================

if page == "Overview":

    st.markdown("""
    <div class="hero">
        <div class="hero-title">
            Satellite Image Intelligence
        </div>
        <div class="hero-description">
            Discover land-cover patterns through deep learning.
            Upload an image and let TerraVision analyze it.
        </div>
    </div>
    """, unsafe_allow_html=True)

    col1, col2, col3 = st.columns(3)

    with col1:

        st.markdown("""
        <div class="metric-card">
            <div class="metric-value">27,000</div>
            <div class="metric-label">Training Dataset Images</div>
        </div>
        """, unsafe_allow_html=True)

    with col2:

        st.markdown("""
        <div class="metric-card">
            <div class="metric-value">10</div>
            <div class="metric-label">Land Cover Categories</div>
        </div>
        """, unsafe_allow_html=True)

    with col3:

        st.markdown("""
        <div class="metric-card">
            <div class="metric-value">ResNet50</div>
            <div class="metric-label">Deep Learning Architecture</div>
        </div>
        """, unsafe_allow_html=True)

    st.write("")

    st.subheader("Start Image Analysis")

    st.write(
        "Identify forests, agricultural regions, residential areas, "
        "water bodies and other land-cover categories."
    )

    if st.button("Go to Image Classification"):

        st.session_state["selected_page"] = "Classify"
        st.rerun()


# ============================================================
# IMAGE CLASSIFICATION
# ============================================================

elif page == "Classify":

    st.title("Image Classification")

    st.caption(
        "Upload a satellite image for land-cover identification."
    )

    uploaded_file = st.file_uploader(
        "Choose a satellite image",
        type=["jpg", "jpeg", "png"],
        key="single_image_upload"
    )

    if uploaded_file:

        try:

            image = Image.open(uploaded_file).convert("RGB")

            st.write("### Uploaded Image")

            st.image(
                image,
                caption="Original Satellite Image",
                use_container_width=False,
                width=650
            )

            st.caption(
                f"Original resolution: "
                f"{image.width} × {image.height} pixels"
            )

            if st.button("Analyze Image", key="analyze_single"):

                with st.spinner("Analyzing satellite image..."):

                    resized = image.resize(
                        (224, 224),
                        Image.Resampling.BILINEAR
                    )

                    image_array = np.array(
                        resized,
                        dtype=np.float32
                    )

                    image_array = np.expand_dims(
                        image_array,
                        axis=0
                    )

                    image_array = preprocess_input(image_array)

                    prediction = model.predict(
                        image_array,
                        verbose=0
                    )[0]

                    index = int(np.argmax(prediction))
                    confidence = float(prediction[index])

                st.write("")

                st.subheader("Classification Result")

                st.markdown(f"""
                <div class="result-card">
                    <div style="color:#a9bdcc;font-size:14px;">
                        PREDICTED LAND COVER
                    </div>
                    <div class="result-class">
                        {class_names[index]}
                    </div>
                    <div style="color:#d0e0e8;">
                        Confidence: {confidence * 100:.2f}%
                    </div>
                </div>
                """, unsafe_allow_html=True)

                st.write("")

                st.subheader("Class Probabilities")

                sorted_indices = np.argsort(prediction)[::-1]

                for i in sorted_indices:

                    score = float(prediction[i])

                    st.write(
                        f"**{class_names[i]}** — {score * 100:.2f}%"
                    )

                    st.progress(score)

        except Exception as e:

            st.error(f"Image classification failed: {e}")


# ============================================================
# BATCH IMAGE ANALYSIS
# ============================================================

elif page == "Batch Analysis":

    st.title("Batch Satellite Image Analysis")

    st.caption(
        "Upload an entire folder of satellite images "
        "and classify them automatically using ResNet50."
    )

    st.info(
        "Supported formats: JPG, JPEG, PNG. "
        "Each image receives an independent land-cover prediction."
    )

    uploaded_files = st.file_uploader(
        "Select a satellite image folder",
        type=["jpg", "jpeg", "png"],
        accept_multiple_files="directory",
        key="batch_folder_upload"
    )

    if uploaded_files:

        st.success(f"{len(uploaded_files)} files selected.")

        if st.button("Start Batch Analysis", key="start_batch"):

            try:

                with st.spinner(
                    "Processing satellite images in batches..."
                ):

                    predictions_df, skipped_files = process_image_batch(
                        uploaded_files,
                        model,
                        batch_size=32
                    )

                    os.makedirs("outputs", exist_ok=True)

                    if not predictions_df.empty:

                        predictions_df.to_csv(
                            "outputs/batch_predictions.csv",
                            index=False
                        )

                        distribution = (
                            predictions_df["Predicted_Class"]
                            .value_counts()
                            .rename_axis("Class")
                            .reset_index(name="Image_Count")
                        )

                        distribution.to_csv(
                            "outputs/batch_class_distribution.csv",
                            index=False
                        )

                        st.session_state["batch_predictions"] = (
                            predictions_df
                        )

                        st.session_state["batch_skipped"] = (
                            skipped_files
                        )

                    else:

                        st.session_state.pop(
                            "batch_predictions",
                            None
                        )

                        st.session_state["batch_skipped"] = (
                            skipped_files
                        )

                        st.warning(
                            "No images could be processed."
                        )

            except Exception as e:

                st.error(f"Batch processing failed: {e}")

    # ========================================================
    # DISPLAY BATCH RESULTS
    # ========================================================

    if "batch_predictions" in st.session_state:

        df = st.session_state["batch_predictions"]

        skipped = st.session_state.get(
            "batch_skipped",
            []
        )

        st.divider()

        st.subheader("Batch Analysis Results")

        total = len(df)

        average_confidence = (
            df["Confidence"].mean() * 100
            if total > 0 else 0
        )

        high_confidence = (
            df["Confidence"] >= 0.80
        ).sum()

        col1, col2, col3, col4 = st.columns(4)

        col1.metric(
            "Images Classified",
            total
        )

        col2.metric(
            "Average Confidence",
            f"{average_confidence:.2f}%"
        )

        col3.metric(
            "High Confidence Predictions",
            int(high_confidence)
        )

        col4.metric(
            "Skipped Images",
            len(skipped)
        )

        # ----------------------------------------------------
        # LAND-COVER DISTRIBUTION
        # ----------------------------------------------------

        st.divider()

        st.subheader("Land-Cover Distribution")

        distribution = (
            df["Predicted_Class"]
            .value_counts()
            .rename_axis("Class")
            .reset_index(name="Image_Count")
        )

        col1, col2 = st.columns(2)

        with col1:

            fig = px.bar(
                distribution.sort_values(
                    "Image_Count",
                    ascending=True
                ),
                x="Image_Count",
                y="Class",
                orientation="h",
                title="Images by Predicted Class",
                color="Class",
                color_discrete_map=CLASS_COLORS_HEX
            )

            fig.update_layout(
                template="plotly_dark",
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)",
                height=450,
                showlegend=False,
                xaxis_title="Number of Images",
                yaxis_title=""
            )

            st.plotly_chart(
                fig,
                use_container_width=True
            )

        with col2:

            fig = px.pie(
                distribution,
                names="Class",
                values="Image_Count",
                title="Class Composition",
                hole=0.45,
                color="Class",
                color_discrete_map=CLASS_COLORS_HEX
            )

            fig.update_traces(
                textposition="inside",
                textinfo="percent+label"
            )

            fig.update_layout(
                template="plotly_dark",
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)",
                height=450
            )

            st.plotly_chart(
                fig,
                use_container_width=True
            )

        # ----------------------------------------------------
        # INDIVIDUAL IMAGE PREDICTIONS
        # ----------------------------------------------------

        st.divider()

        st.subheader("Individual Image Predictions")

        display_df = df.copy()

        for column in [
            "Confidence",
            "Top_2_Confidence",
            "Top_3_Confidence"
        ]:

            if column in display_df.columns:

                display_df[column] = (
                    display_df[column] * 100
                ).round(2)

        st.dataframe(
            display_df,
            use_container_width=True,
            hide_index=True
        )

        # ----------------------------------------------------
        # DOWNLOAD REPORTS
        # ----------------------------------------------------

        st.divider()

        st.subheader("Download Batch Reports")

        col1, col2 = st.columns(2)

        with col1:

            st.download_button(
                "Download Complete Prediction Report",
                data=df.to_csv(index=False).encode("utf-8"),
                file_name="terravision_batch_predictions.csv",
                mime="text/csv"
            )

        with col2:

            st.download_button(
                "Download Class Distribution",
                data=distribution.to_csv(index=False).encode("utf-8"),
                file_name="terravision_class_distribution.csv",
                mime="text/csv"
            )

        # ----------------------------------------------------
        # SKIPPED FILES
        # ----------------------------------------------------

        if skipped:

            with st.expander("View Skipped Files"):

                st.dataframe(
                    pd.DataFrame(skipped),
                    use_container_width=True,
                    hide_index=True
                )

        st.caption(
            "Predictions are image-level classifications. "
            "Confidence represents the model's output probability, "
            "not independently verified classification accuracy."
        )


# ============================================================
# GEOSPATIAL ANALYSIS
# ============================================================

elif page == "Geospatial Analysis":

    st.title("Geospatial Analysis")

    st.caption(
        "Analyze satellite GeoTIFF imagery and estimate "
        "land-cover distribution across the study area."
    )

    st.info(
        "Upload a GeoTIFF (.tif or .tiff). "
        "TerraVision classifies the image using 64 × 64 pixel patches."
    )

    uploaded_tif = st.file_uploader(
        "Upload satellite GeoTIFF",
        type=["tif", "tiff"],
        key="geospatial_upload"
    )

    if uploaded_tif:

        st.success(f"Uploaded: {uploaded_tif.name}")

        if st.button(
            "Run Geospatial Analysis",
            key="run_geo"
        ):

            temp_path = None

            try:

                with st.spinner(
                    "Processing satellite imagery and generating predictions..."
                ):

                    # Save uploaded GeoTIFF temporarily

                    with tempfile.NamedTemporaryFile(
                        delete=False,
                        suffix=".tif"
                    ) as temp_file:

                        temp_file.write(
                            uploaded_tif.getvalue()
                        )

                        temp_path = temp_file.name

                    # ------------------------------------------------
                    # ORIGINAL RGB PREVIEW
                    # ------------------------------------------------

                    with rasterio.open(temp_path) as src:

                        rgb_bands = find_rgb_bands(src)

                        rgb = src.read(
                            rgb_bands,
                            masked=True
                        ).astype(np.float32)

                        rgb_array = rgb.filled(np.nan)

                        valid_mask = (
                            ~np.ma.getmaskarray(rgb).any(axis=0)
                            & np.isfinite(rgb_array).all(axis=0)
                        )

                        preview = np.zeros(
                            (src.height, src.width, 3),
                            dtype=np.uint8
                        )

                        for channel in range(3):

                            values = rgb_array[channel][valid_mask]

                            if values.size > 0:

                                low, high = np.percentile(
                                    values,
                                    [2, 98]
                                )

                                if high > low:

                                    scaled = (
                                        (rgb_array[channel] - low)
                                        / (high - low)
                                    ) * 255

                                    preview[:, :, channel] = np.clip(
                                        np.nan_to_num(scaled),
                                        0,
                                        255
                                    ).astype(np.uint8)

                    st.session_state["geo_original_image"] = preview

                    # ------------------------------------------------
                    # CLASSIFICATION
                    # ------------------------------------------------

                    (
                        class_map,
                        confidence_map,
                        area_summary,
                        metadata,
                        profile
                    ) = analyze_geotiff(
                        temp_path,
                        model
                    )

                    # ------------------------------------------------
                    # EXPORT RESULTS
                    # ------------------------------------------------

                    os.makedirs("outputs", exist_ok=True)

                    output_files = export_results(
                        class_map,
                        confidence_map,
                        area_summary,
                        metadata,
                        profile,
                        output_dir="outputs"
                    )

                    st.session_state["geo_results"] = {
                        "area_summary": area_summary,
                        "metadata": metadata,
                        "output_files": output_files,
                        "source_name": uploaded_tif.name
                    }

                st.success("Geospatial analysis completed!")

            except Exception as e:

                st.error(f"Analysis failed: {str(e)}")

            finally:

                if temp_path and os.path.exists(temp_path):
                    os.remove(temp_path)

    # ========================================================
    # DISPLAY GEOSPATIAL RESULTS
    # ========================================================

    if "geo_results" in st.session_state:

        results = st.session_state["geo_results"]

        metadata = results["metadata"]
        area_summary = results["area_summary"]
        output_files = results["output_files"]

        st.divider()

        st.subheader("Analysis Overview")

        col1, col2, col3, col4 = st.columns(4)

        col1.metric(
            "Total Area",
            f"{sum(x['Area_km2'] for x in area_summary):.2f} km²"
        )

        col2.metric(
            "Patches Analysed",
            metadata["patch_count"]
        )

        col3.metric(
            "Mean Confidence",
            f"{metadata['mean_confidence'] * 100:.2f}%"
        )

        col4.metric(
            "Low Confidence",
            f"{metadata['low_confidence_percentage']:.2f}%"
        )

        st.caption(
            f"Source: {results['source_name']} | "
            f"Dimensions: {metadata['width']} × {metadata['height']} | "
            f"CRS: {metadata['crs']}"
        )

        # ----------------------------------------------------
        # ORIGINAL IMAGE AND CLASSIFICATION MAP
        # ----------------------------------------------------

        st.divider()

        st.subheader("Land-Cover Classification Map")

        col1, col2 = st.columns(2)

        with col1:

            st.markdown("**Original Uploaded Image**")

            if "geo_original_image" in st.session_state:

                st.image(
                    st.session_state["geo_original_image"],
                    caption="Original Satellite Image",
                    use_container_width=True
                )

        with col2:

            st.markdown("**TerraVision Classification**")

            st.image(
                output_files["landcover_map"],
                caption="Predicted Land-Cover Map",
                use_container_width=True
            )

        st.caption(
            "Each 64 × 64 patch receives one predicted land-cover "
            "class. This is patch-based classification, not "
            "pixel-level semantic segmentation."
        )

        # ----------------------------------------------------
        # AREA ANALYTICS
        # ----------------------------------------------------

        st.divider()

        st.subheader("Land-Cover Area Analytics")

        df = pd.DataFrame(area_summary)

        df["Class"] = pd.Categorical(
            df["Class"],
            categories=class_names,
            ordered=True
        )

        df = df.sort_values("Class").copy()

        percentage_total = df["Percentage"].sum()

        st.caption(
            f"Class distribution accounts for "
            f"{percentage_total:.2f}% of valid pixels."
        )

        annual_crop = df.loc[
            df["Class"] == "AnnualCrop",
            "Percentage"
        ]

        if not annual_crop.empty:

            st.metric(
                "AnnualCrop — Yellow on Map",
                f"{annual_crop.iloc[0]:.2f}%"
            )

        col1, col2 = st.columns(2)

        with col1:

            fig = px.bar(
                df.sort_values(
                    "Area_km2",
                    ascending=True
                ),
                x="Area_km2",
                y="Class",
                orientation="h",
                title="Area by Land-Cover Class",
                color="Class",
                color_discrete_map=CLASS_COLORS_HEX,
                category_orders={"Class": class_names}
            )

            fig.update_layout(
                template="plotly_dark",
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)",
                height=450,
                showlegend=False,
                xaxis_title="Area (km²)",
                yaxis_title=""
            )

            st.plotly_chart(
                fig,
                use_container_width=True
            )

        with col2:

            fig = px.pie(
                df,
                names="Class",
                values="Area_km2",
                title="Land-Cover Composition",
                hole=0.48,
                color="Class",
                color_discrete_map=CLASS_COLORS_HEX,
                category_orders={"Class": class_names}
            )

            fig.update_traces(
                textposition="inside",
                textinfo="percent+label"
            )

            fig.update_layout(
                template="plotly_dark",
                paper_bgcolor="rgba(0,0,0,0)",
                height=450
            )

            st.plotly_chart(
                fig,
                use_container_width=True
            )

        st.dataframe(
            df.style.format({
                "Area_ha": "{:.2f}",
                "Area_km2": "{:.4f}",
                "Percentage": "{:.2f}%"
            }),
            use_container_width=True,
            hide_index=True
        )

        # ----------------------------------------------------
        # PREDICTION RELIABILITY
        # ----------------------------------------------------

        st.divider()

        st.subheader("Prediction Reliability")

        col1, col2 = st.columns(2)

        with col1:

            st.markdown("**Model Confidence Map**")

            st.image(
                output_files["confidence_map"],
                use_container_width=True
            )

            st.caption(
                "Brighter regions indicate higher model confidence."
            )

        with col2:

            st.markdown("**Low-Confidence Regions**")

            st.image(
                output_files["low_confidence_map"],
                use_container_width=True
            )

            st.caption(
                "Red regions indicate predictions below 60% confidence."
            )

        st.warning(
            "Confidence measures the model's certainty, not verified "
            "classification accuracy. Validate predictions before "
            "using area estimates as authoritative measurements."
        )

        # ----------------------------------------------------
        # DOWNLOAD RESULTS
        # ----------------------------------------------------

        st.divider()

        st.subheader("Download Analysis Results")

        download_items = [
            ("Classification GeoTIFF", "geotiff"),
            ("Land-Cover Map", "landcover_map"),
            ("Confidence Map", "confidence_map"),
            ("Low-Confidence Map", "low_confidence_map"),
            ("Area Summary CSV", "area_summary"),
            ("Patch Predictions CSV", "patch_predictions")
        ]

        cols = st.columns(3)

        for i, (label, key) in enumerate(download_items):

            file_path = output_files[key]

            if os.path.exists(file_path):

                with open(file_path, "rb") as file:
                    file_bytes = file.read()

                with cols[i % 3]:

                    st.download_button(
                        label=f"Download {label}",
                        data=file_bytes,
                        file_name=os.path.basename(file_path),
                        mime=(
                            "image/png" if file_path.endswith(".png")
                            else "text/csv" if file_path.endswith(".csv")
                            else "image/tiff"
                        ),
                        key=f"download_{key}"
                    )


# ============================================================
# LAND COVER SEGMENTATION — U-NET
# ============================================================

elif page == "Land Cover Segmentation":

    st.title("Pixel-Level Land Cover Segmentation")
    if unet_model is None:
        st.error(f"U-Net model could not load: {unet_load_error}")
        st.stop()

    st.caption(
        "Identify buildings, woodland, water and roads "
        "using the trained U-Net segmentation model."
    )

    st.info(
        "Upload an RGB satellite image. U-Net predicts a "
        "land-cover class for each pixel."
    )

    uploaded_file = st.file_uploader(
        "Upload Satellite Image",
        type=["tif", "tiff", "png", "jpg", "jpeg"],
        key="unet_upload"
    )

    if uploaded_file:

        try:
            original_image = load_rgb_image(uploaded_file)

            st.subheader("Uploaded Satellite Image")

            st.image(
                original_image,
                caption="Original RGB Image",
                use_container_width=True
            )

            st.caption(
                f"Image resolution: "
                f"{original_image.shape[1]} × "
                f"{original_image.shape[0]} pixels"
            )

            if st.button(
                "Run Land Cover Segmentation",
                key="run_unet"
            ):

                with st.spinner(
                    "U-Net is analysing satellite imagery..."
                ):

                    mask, colour_map, confidence = (
                        predict_segmentation(
                            original_image,
                            unet_model
                        )
                    )

                    distribution = get_class_distribution(mask)

                    st.session_state["unet_results"] = {
                        "mask": mask,
                        "colour_map": colour_map,
                        "distribution": distribution,
                        "source": uploaded_file.name,
                        "original_image": original_image
                    }

                st.success(
                    "Land-cover segmentation completed!"
                )

        except Exception as e:
            st.error(f"Segmentation failed: {e}")

    # --------------------------------------------------------
    # DISPLAY RESULTS
    # --------------------------------------------------------

    if "unet_results" in st.session_state:

        results = st.session_state["unet_results"]

        mask = results["mask"]
        colour_map = results["colour_map"]
        distribution = results["distribution"]

        st.divider()

        st.subheader("Segmentation Results")

        col1, col2 = st.columns(2)

        with col1:
            st.markdown("**Original Satellite Image**")

            st.image(
                results["original_image"],
                caption="Original Satellite Image",
                use_container_width=True
            )
        with col2:
            st.markdown("**U-Net Predicted Segmentation**")

            st.image(
                colour_map,
                use_container_width=True
            )

        st.divider()

        st.subheader("Land Cover Legend")

        legend_cols = st.columns(5)

        class_colors = {
            "Background": "#232323",
            "Building": "#dc3232",
            "Woodland": "#228b22",
            "Water": "#1e90ff",
            "Road": "#ffc800"
        }

        for col, (name, color) in zip(
            legend_cols,
            class_colors.items()
        ):

            with col:
                st.markdown(
                    f"""
                    <div style="
                        background:{color};
                        padding:12px 5px;
                        border-radius:8px;
                        text-align:center;
                        color:white;
                        font-weight:bold;">
                        {name}
                    </div>
                    """,
                    unsafe_allow_html=True
                )

        st.divider()

        st.subheader("Pixel Distribution")

        df = pd.DataFrame(distribution)

        col1, col2 = st.columns(2)

        with col1:
            st.dataframe(
                df,
                use_container_width=True,
                hide_index=True
            )

        with col2:
            fig = px.pie(
                df,
                names="Class",
                values="Pixels",
                title="Predicted Land-Cover Composition",
                hole=0.45
            )

            fig.update_layout(
                template="plotly_dark",
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)"
            )

            st.plotly_chart(
                fig,
                use_container_width=True
            )

        st.divider()

        st.subheader("Download Segmentation")

        mask_image = Image.fromarray(mask)

        colour_image = Image.fromarray(colour_map)

        col1, col2 = st.columns(2)

        with col1:
            st.download_button(
                "Download Segmentation Mask",
                data=_png_bytes(mask_image),
                file_name="terravision_segmentation_mask.png",
                mime="image/png"
            )

        with col2:
            st.download_button(
                "Download Colour Segmentation",
                data=_png_bytes(colour_image),
                file_name="terravision_landcover_map.png",
                mime="image/png"
            )
# ============================================================
# LAND COVER CATEGORIES
# ============================================================

elif page == "Land Cover":

    st.title("Land Cover Categories")

    st.caption(
        "The ten categories recognized by TerraVision."
    )

    descriptions = {

        "AnnualCrop":
            "Agricultural areas with seasonal crops.",

        "Forest":
            "Regions covered with trees.",

        "HerbaceousVegetation":
            "Grasslands and low vegetation.",

        "Highway":
            "Roads and transportation networks.",

        "Industrial":
            "Factories and industrial regions.",

        "Pasture":
            "Grasslands used for grazing.",

        "PermanentCrop":
            "Agricultural areas with long-term crops.",

        "Residential":
            "Housing and settlement areas.",

        "River":
            "Natural flowing water bodies.",

        "SeaLake":
            "Seas and lakes."
    }

    for i in range(0, len(class_names), 2):

        col1, col2 = st.columns(2)

        for col, name in zip(
            [col1, col2],
            class_names[i:i + 2]
        ):

            with col:

                st.markdown(f"""
                <div class="metric-card">
                    <div class="metric-value"
                         style="font-size:21px;">
                        {name}
                    </div>
                    <div class="metric-label">
                        {descriptions[name]}
                    </div>
                </div>
                """, unsafe_allow_html=True)

                st.write("")


# ============================================================
# MODEL PERFORMANCE
# ============================================================

elif page == "Performance":

    st.title("Model Performance")

    st.caption(
        "Evaluation of TerraVision ResNet50 on the original "
        "2,700-image EuroSAT test dataset."
    )

    results_dir = "evaluation/results"

    metrics_path = os.path.join(
        results_dir,
        "metrics.json"
    )

    report_path = os.path.join(
        results_dir,
        "classification_report.csv"
    )

    matrix_path = os.path.join(
        results_dir,
        "confusion_matrix.png"
    )

    predictions_path = os.path.join(
        results_dir,
        "evaluation_results.csv"
    )

    required_files = [
        metrics_path,
        report_path,
        matrix_path,
        predictions_path
    ]

    if not all(os.path.exists(f) for f in required_files):

        st.warning(
            "Evaluation files are missing. "
            "Run evaluation/evaluate_model.py first."
        )

    else:

        # ----------------------------------------------------
        # LOAD EVALUATION RESULTS
        # ----------------------------------------------------

        with open(metrics_path, "r") as file:
            metrics = json.load(file)

        report_df = pd.read_csv(
            report_path,
            index_col=0
        )

        predictions_df = pd.read_csv(
            predictions_path
        )

        # ----------------------------------------------------
        # MAIN METRICS
        # ----------------------------------------------------

        st.subheader("Overall Test Performance")

        col1, col2, col3, col4 = st.columns(4)

        col1.metric(
            "Test Accuracy",
            f"{metrics['accuracy'] * 100:.2f}%"
        )

        col2.metric(
            "Macro Precision",
            f"{metrics['macro_precision'] * 100:.2f}%"
        )

        col3.metric(
            "Macro Recall",
            f"{metrics['macro_recall'] * 100:.2f}%"
        )

        col4.metric(
            "Macro F1-Score",
            f"{metrics['macro_f1_score'] * 100:.2f}%"
        )

        st.caption(
            f"Test dataset: {metrics['test_images']:,} images | "
            "10 land-cover classes | ResNet50"
        )

        st.divider()

        # ----------------------------------------------------
        # CLASS-WISE PERFORMANCE
        # ----------------------------------------------------

        st.subheader("Class-wise Performance")

        available_classes = [
            name for name in class_names
            if name in report_df.index
        ]

        per_class = (
            report_df.loc[available_classes]
            .reset_index()
            .rename(columns={"index": "Class"})
        )

        fig = px.bar(
            per_class,
            x="Class",
            y=["precision", "recall", "f1-score"],
            barmode="group",
            title="Precision, Recall and F1-Score by Class",
            labels={
                "value": "Score",
                "variable": "Metric"
            },
            color_discrete_sequence=[
                "#36d6b0",
                "#38a6c8",
                "#8b9cf5"
            ]
        )

        fig.update_layout(
            template="plotly_dark",
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            yaxis_range=[0, 1.05],
            xaxis_tickangle=-35
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )

        display_report = per_class.copy()

        for column in [
            "precision",
            "recall",
            "f1-score"
        ]:

            display_report[column] = (
                display_report[column] * 100
            ).round(2)

        st.dataframe(
            display_report,
            use_container_width=True,
            hide_index=True
        )

        st.divider()

        # ----------------------------------------------------
        # CONFUSION MATRIX
        # ----------------------------------------------------

        st.subheader("Confusion Matrix")

        st.image(
            matrix_path,
            caption="Actual Classes vs Predicted Classes",
            use_container_width=True
        )

        st.caption(
            "Diagonal cells represent correct predictions. "
            "Off-diagonal cells represent misclassifications."
        )

        st.divider()

        # ----------------------------------------------------
        # PREDICTION ANALYSIS
        # ----------------------------------------------------

        st.subheader("Prediction Analysis")

        correct = int(
            predictions_df["Correct"].sum()
        )

        incorrect = len(predictions_df) - correct

        col1, col2 = st.columns(2)

        col1.metric(
            "Correct Predictions",
            correct
        )

        col2.metric(
            "Incorrect Predictions",
            incorrect
        )

        error_df = predictions_df[
            predictions_df["Correct"] == False
        ]

        with st.expander("View misclassified images"):

            st.write(
                f"Total misclassified images: {len(error_df)}"
            )

            st.dataframe(
                error_df,
                use_container_width=True,
                hide_index=True
            )

        st.divider()

        # ----------------------------------------------------
        # DOWNLOAD REPORTS
        # ----------------------------------------------------

        st.subheader("Download Evaluation Reports")

        with open(report_path, "rb") as file:
            report_bytes = file.read()

        with open(predictions_path, "rb") as file:
            prediction_bytes = file.read()

        col1, col2 = st.columns(2)

        with col1:

            st.download_button(
                "Download Classification Report",
                data=report_bytes,
                file_name="terravision_classification_report.csv",
                mime="text/csv"
            )

        with col2:

            st.download_button(
                "Download Test Predictions",
                data=prediction_bytes,
                file_name="terravision_test_predictions.csv",
                mime="text/csv"
            )

        st.success(
            "Evaluation results loaded successfully."
        )

        st.caption(
            "Results are calculated from the held-out EuroSAT "
            "test set. They are not training accuracy."
        )


# ============================================================
# ABOUT
# ============================================================

elif page == "About":

    st.title("About TerraVision")

    st.write("""
    TerraVision is a satellite image classification application
    powered by deep learning.

    It uses transfer learning with a pretrained ResNet50 model
    to identify ten different land-cover categories.

    **Dataset:** EuroSAT RGB

    **Architecture:** ResNet50

    **Framework:** TensorFlow and Keras

    **Capabilities:**

    - Single satellite image classification
    - Batch image classification
    - GeoTIFF patch-based land-cover analysis
    - Land-cover area estimation
    - Prediction confidence visualization
    """)

    st.caption(
        "TerraVision | Satellite Image Intelligence"
    )
