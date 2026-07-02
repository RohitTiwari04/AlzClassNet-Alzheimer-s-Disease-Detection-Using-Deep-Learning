import streamlit as st

# --------------------------------------------------
# PAGE CONFIG
# --------------------------------------------------

st.set_page_config(
    page_title="AlzClassNet",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded"
)

# --------------------------------------------------
# CUSTOM CSS
# --------------------------------------------------

st.markdown("""
<style>

/* Main background */
.stApp {
    background-color: #0f172a;
}

/* Main container */
.main .block-container {
    max-width: 1400px;
    padding-top: 1rem;
}

/* Dashboard cards */
.metric-card {
    background: #1e293b;
    padding: 20px;
    border-radius: 15px;
    border: 1px solid #334155;
}

/* Hero card */
.hero {
    background: linear-gradient(135deg,#2563eb,#7c3aed);
    padding: 25px;
    border-radius: 20px;
    color: white;
}

/* Sidebar */
section[data-testid="stSidebar"] {
    background-color: #020617;
}

</style>
""", unsafe_allow_html=True)

# --------------------------------------------------
# HERO SECTION
# --------------------------------------------------

st.markdown("""
<div class="hero">
    <h1>🧠 AlzClassNet</h1>
    <h4>Explainable CNN–ViT Fusion Framework for Alzheimer's Disease Detection</h4>
</div>
""", unsafe_allow_html=True)

st.write("")

# --------------------------------------------------
# DASHBOARD CARDS
# --------------------------------------------------

col1, col2, col3, col4 = st.columns(4)

with col1:
    st.metric("Model", "CNN–ViT")

with col2:
    st.metric("Classes", "4")

with col3:
    st.metric("Explainability", "Grad-CAM")

with col4:
    st.metric("Status", "Ready")

st.divider()

# --------------------------------------------------
# MAIN LAYOUT
# --------------------------------------------------

left, right = st.columns([1.2, 1])

with left:

    st.subheader("📤 MRI Upload")

    uploaded_file = st.file_uploader(
        "Upload MRI Image",
        type=["jpg", "jpeg", "png"]
    )

    if uploaded_file:
        st.image(uploaded_file)

with right:

    st.subheader("👤 Patient Information")

    patient_id = st.text_input("Patient ID")

    age = st.number_input(
        "Age",
        min_value=1,
        max_value=120,
        value=60
    )

    gender = st.selectbox(
        "Gender",
        ["Male", "Female", "Other"]
    )

    notes = st.text_area(
        "Clinical Notes"
    )

st.divider()

st.info(
    "Dashboard skeleton completed successfully. "
    "Next step: connect model prediction pipeline."
)