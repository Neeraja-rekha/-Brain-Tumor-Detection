
import streamlit as st
import numpy as np
import tensorflow as tf
import textwrap

from PIL import Image

# ---------------- PAGE CONFIG ----------------

st.set_page_config(
    page_title="NeuroScan AI",
    page_icon="🧠",
    layout="wide"
)

# ---------------- DARK THEME ----------------

st.markdown("""
<style>

.stApp {
    background: linear-gradient(135deg, #080d1b, #10172b);
    color: white;
}

.block-container {
    max-width: 1200px;
    padding-top: 2rem;
}

header {
    background: transparent !important;
}

.title {
    text-align: center;
    font-size: 42px;
    font-weight: 800;
    color: #ffffff;
}

.subtitle {
    text-align: center;
    color: #94a3b8;
    font-size: 17px;
    margin-bottom: 30px;
}

.badge {
    text-align: center;
    color: #a78bfa;
    letter-spacing: 3px;
    font-size: 13px;
    font-weight: bold;
}

.section {
    color: #c4b5fd;
    font-size: 21px;
    font-weight: bold;
    margin-bottom: 15px;
}

div[data-testid="stFileUploader"] {
    background: #151e35;
    border: 1px dashed #7056d8;
    border-radius: 15px;
    padding: 15px;
}

div[data-testid="stFileUploader"] label,
div[data-testid="stFileUploader"] span {
    color: #e2e8f0 !important;
}

div.stButton > button {
    width: 100%;
    height: 52px;
    border-radius: 12px;
    border: none;
    background: linear-gradient(90deg, #7047eb, #9b5de5);
    color: white;
    font-size: 17px;
    font-weight: bold;
}

div[data-testid="stMetric"] {
    background: #151e35;
    border: 1px solid #283653;
    padding: 20px;
    border-radius: 14px;
}

div[data-testid="stMetricLabel"] {
    color: #a5b4fc;
}

div[data-testid="stMetricValue"] {
    color: white;
}

.result-card {
    background: linear-gradient(135deg, #201a43, #182b48);
    border: 1px solid #7056d8;
    border-radius: 18px;
    padding: 30px;
    text-align: center;
}

.result-name {
    color: #c4b5fd;
    font-size: 32px;
    font-weight: bold;
    text-transform: capitalize;
}

.footer {
    text-align: center;
    color: #64748b;
    font-size: 13px;
    margin-top: 40px;
}

</style>
""", unsafe_allow_html=True)


# ---------------- MODEL ----------------

@st.cache_resource
def load_model():
    return tf.keras.models.load_model(
        "brain_tumor_model.keras"
    )


model = load_model()


# ---------------- CLASS NAMES ----------------

class_names = [
    'glioma',
    'meningioma',
    'notumor',
    'pituitary'
]


display_names = {
    'glioma': 'Glioma',
    'meningioma': 'Meningioma',
    'notumor': 'No Tumor',
    'pituitary': 'Pituitary'
}


# ---------------- PREPROCESSING ----------------

def preprocess_image(image):

    img = image.convert("L")

    img = img.resize(
        (150, 150),
        Image.Resampling.LANCZOS
    )

    img_array = np.array(img).astype("float32")

    img_array = img_array / 255.0

    img_array = img_array.reshape(
        1, 150, 150, 1
    )

    return img_array


# ---------------- HEADER ----------------

st.markdown(
    '<div class="badge">ARTIFICIAL INTELLIGENCE • DEEP LEARNING</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="title">🧠 NeuroScan AI</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="subtitle">Brain MRI Image Classification System</div>',
    unsafe_allow_html=True
)

st.divider()


# ---------------- MAIN SECTION ----------------

left, right = st.columns(
    [1, 1],
    gap="large"
)


with left:

    st.markdown(
        '<div class="section">📤 Upload MRI Image</div>',
        unsafe_allow_html=True
    )

    st.write(
        "Upload a brain MRI image for AI-based classification."
    )

    uploaded_file = st.file_uploader(
        "Choose MRI Image",
        type=["jpg", "jpeg", "png"]
    )

    if uploaded_file:

        image = Image.open(
            uploaded_file
        ).convert("RGB")

        st.image(
            image,
            caption="Uploaded MRI Scan",
            width="stretch"
        )

    else:
    
        st.html("""
        <div style="background:#151e35; border:1px solid #283653;
        border-radius:15px; padding:65px 20px; text-align:center;">

        <div style="font-size:55px;">🧠</div>
        <h3 style="color:#c4b5fd;">No MRI Uploaded</h3>
        <p style="color:#94a3b8;">Upload an MRI image to begin classification.</p>

        </div>
        """)


with right:
    
    st.markdown(
        '<div class="section">🔬 Classification</div>',
        unsafe_allow_html=True
    )

    if uploaded_file:

        st.html("""
        <div style="
            background:#151e35;
            border:1px solid #283653;
            border-radius:15px;
            padding:25px;
            text-align:center;">

            <div style="font-size:40px;">✨</div>

            <h3 style="color:#c4b5fd;">
                MRI Ready for Analysis
            </h3>

            <p style="color:#94a3b8;">
                Your image is ready for classification.
            </p>

        </div>
        """)

        st.write("")

        if st.button("🚀 Analyze MRI"):

            with st.spinner("Analyzing MRI image..."):

                processed_image = preprocess_image(image)

                prediction = model.predict(
                    processed_image,
                    verbose=0
                )

                predicted_index = int(
                    np.argmax(prediction)
                )

                predicted_class = class_names[
                    predicted_index
                ]

                confidence = float(
                    np.max(prediction) * 100
                )

                probabilities = prediction[0] * 100

                st.session_state["result"] = {
                    "class": predicted_class,
                    "confidence": confidence,
                    "probabilities": probabilities
                }

    else:
        
        st.html("""
        <div style="
            background:#151e35;
            border:1px solid #283653;
            border-radius:15px;
            padding:65px 20px;
            text-align:center;">

            <div style="font-size:55px;">🔍</div>

            <h3 style="color:#c4b5fd;">
                Awaiting MRI
            </h3>

            <p style="color:#94a3b8;">
                Classification results will appear here.
            </p>

        </div>
        """)

# ---------------- RESULTS ----------------

if uploaded_file and "result" in st.session_state:

    result = st.session_state["result"]

    st.divider()

    st.markdown(
        '<div class="section">📊 Classification Results</div>',
        unsafe_allow_html=True
    )

    col1, col2, col3 = st.columns(3)

    with col1:

        st.metric(
            "Predicted Class",
            display_names[result["class"]]
        )

    with col2:

        st.metric(
            "Confidence Score",
            f'{result["confidence"]:.2f}%'
        )

    with col3:

        st.metric(
            "Classes Analyzed",
            "4"
        )

    st.write("")

    result_col, chart_col = st.columns(2)

    with result_col:

        st.html(textwrap.dedent(f"""
            <div class="result-card">

                <div style="color:#a5b4fc;">
                    PREDICTED CATEGORY
                </div>

                <div class="result-name">
                    {display_names[result["class"]]}
                </div>

                <div style="color:#94a3b8;">
                    Classification completed
                </div>

            </div>
        """))

    with chart_col:

        st.markdown(
            '<div class="section">📈 Class Probabilities</div>',
            unsafe_allow_html=True
        )

        chart_data = {
            "Class": [
                display_names[name]
                for name in class_names
            ],
            "Probability (%)": result["probabilities"]
        }

        st.bar_chart(
            chart_data,
            x="Class",
            y="Probability (%)"
        )

    st.write("")

    st.markdown(
        '<div class="section">🏆 Classification Breakdown</div>',
        unsafe_allow_html=True
    )

    for name, probability in zip(
        class_names,
        result["probabilities"]
    ):

        st.write(
            f"**{display_names[name]}** — {probability:.2f}%"
        )

        st.progress(
            float(probability / 100)
        )


# ---------------- DISCLAIMER ----------------

st.divider()

st.warning(
    "Medical Disclaimer: This application is an educational "
    "AI image-classification project. Its predictions are not "
    "medical diagnoses and must not be used for clinical decisions."
)


# ---------------- FOOTER ----------------

st.markdown(
    textwrap.dedent("""
    <div class="footer">
        NeuroScan AI | Brain MRI Classification
        <br><br>
        Powered by TensorFlow • CNN • Streamlit
    </div>
    """),
    unsafe_allow_html=True
)