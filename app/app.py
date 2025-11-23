import streamlit as st
import base64
from pathlib import Path
import streamlit.components.v1 as components

st.set_page_config(
    page_title="LMS Trajectory Analysis",
    page_icon="📘",
    layout="wide",
)

# Load SVG graphic
ASSETS = Path(__file__).parent / "assets"
svg_file = ASSETS / "hero-graphic.svg"

if svg_file.exists():
    svg_text = svg_file.read_text()
else:
    svg_text = "<svg></svg>"

# Hero Section
st.markdown("""
<style>
.main {
    background-color: #f4f8ff;
}
.hero {
    padding: 60px 40px;
    border-radius: 25px;
    background: linear-gradient(135deg, #ffffff 0%, #e8f2ff 100%);
    box-shadow: 0px 4px 30px rgba(0,0,0,0.07);
    margin-bottom: 0px;
}
.hero-title {
    font-size: 55px;
    font-weight: 900;
    color: #0d1d3c;
}
.hero-sub {
    font-size: 20px;
    margin-top: 10px;
    color: #42546e;
    max-width: 600px;
}
</style>
""",
unsafe_allow_html=True)

st.markdown('<div class="hero">', unsafe_allow_html=True)

col1, col2 = st.columns([1.2, 1])

with col1:
    st.markdown('<h1 class="hero-title">📘 LMS Student Trajectory Clustering</h1>', unsafe_allow_html=True)
    st.markdown("""
    <p class="hero-sub">
        Identify student behavior patterns using temporal clustering.  
        This platform helps instructors spot learning trends, understand engagement  
        levels, and detect at-risk students early with clean visual analytics.
    </p>
    """, unsafe_allow_html=True)

with col2:
    components.html(svg_text, height=300)

st.markdown('</div>', unsafe_allow_html=True)

st.markdown("---")
st.subheader("📊 Navigation")
st.write("Use the menu on the left to explore trajectory patterns, individual insights, and at-risk dashboards.")