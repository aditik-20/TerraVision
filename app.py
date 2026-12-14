
import streamlit as st
import tensorflow as tf
import numpy as np
from PIL import Image
from tensorflow.keras.applications.resnet50 import preprocess_input

# PAGE CONFIGURATION
st.set_page_config(
    page_title="TerraVision",
    page_icon="🌍",
    layout="wide",
    initial_sidebar_state="collapsed"
)

# LOAD MODEL
@st.cache_resource
def load_model():
    return tf.keras.models.load_model(
        "models/terravision_resnet50.keras"
    )

model = load_model()

# CLASS NAMES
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

# CUSTOM CSS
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


# TOP NAVIGATION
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
        [
            "Overview",
            "Classify",
            "Land Cover",
            "Performance",
            "About"
        ],
        horizontal=True,
        label_visibility="collapsed"
    )

st.divider()


# OVERVIEW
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


# IMAGE CLASSIFICATION
elif page == "Classify":

    st.title("Image Classification")
    st.caption("Upload a satellite image for land-cover identification.")

    uploaded_file = st.file_uploader(
        "Choose a satellite image",
        type=["jpg", "jpeg", "png"]
    )

    if uploaded_file:

        image = Image.open(uploaded_file).convert("RGB")

        st.write("### Uploaded Image")

        # Display original image without resizing
        st.image(
            image,
            caption="Original Satellite Image",
            use_container_width=False,
            width=650
        )

        st.caption(
            f"Original resolution: {image.width} × {image.height} pixels"
        )

        if st.button("Analyze Image"):

            with st.spinner("Analyzing satellite image..."):

                # Resize only for model input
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

                index = np.argmax(prediction)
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

            # Display highest probabilities first
            sorted_indices = np.argsort(prediction)[::-1]

            for i in sorted_indices:
                score = float(prediction[i])

                st.write(
                    f"**{class_names[i]}** — {score * 100:.2f}%"
                )

                st.progress(score)


# LAND COVER CLASSES
elif page == "Land Cover":

    st.title("Land Cover Categories")
    st.caption("The ten categories recognized by TerraVision.")

    descriptions = {
        "AnnualCrop": "Agricultural areas with seasonal crops.",
        "Forest": "Regions covered with trees.",
        "HerbaceousVegetation": "Grasslands and low vegetation.",
        "Highway": "Roads and transportation networks.",
        "Industrial": "Factories and industrial regions.",
        "Pasture": "Grasslands used for grazing.",
        "PermanentCrop": "Agricultural areas with long-term crops.",
        "Residential": "Housing and settlement areas.",
        "River": "Natural flowing water bodies.",
        "SeaLake": "Seas and lakes."
    }

    for i in range(0, len(class_names), 2):

        col1, col2 = st.columns(2)

        for col, name in zip(
            [col1, col2],
            class_names[i:i+2]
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


# MODEL PERFORMANCE
elif page == "Performance":

    st.title("Model Performance")

    st.write(
        "Evaluation results from the held-out test dataset."
    )

    st.info(
        "Actual test accuracy, loss graphs, confusion matrix "
        "and classification report will be displayed here "
        "after connecting the saved evaluation results."
    )


# ABOUT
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
    """)

    st.caption("TerraVision | Satellite Image Intelligence")
