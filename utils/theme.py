import streamlit as st


def apply_theme():
    css = """
    <style>
    :root {
        --bg: #f5f9ff;
        --card: #ffffff;
        --primary: #1f77b4;
        --secondary: #0f4c81;
        --accent: #1e3a8a;
        --text: #0f172a;
        --muted: #64748b;
    }
    .stApp {
        background: linear-gradient(135deg, #f8fbff 0%, #f1f6ff 100%);
        color: var(--text);
    }
    .block-container {
        padding-top: 1.5rem;
        padding-bottom: 2rem;
    }
    .stMetric {
        background: var(--card);
        border: 1px solid #dbeafe;
        border-radius: 12px;
        padding: 0.75rem;
        box-shadow: 0 2px 8px rgba(15, 76, 129, 0.08);
    }
    .stButton > button {
        background: linear-gradient(90deg, var(--primary), var(--accent));
        color: white;
        border: none;
        border-radius: 8px;
        padding: 0.45rem 1rem;
    }
    .stDownloadButton > button {
        background: linear-gradient(90deg, var(--secondary), var(--accent));
        color: white;
        border: none;
        border-radius: 8px;
        padding: 0.45rem 1rem;
    }
    </style>
    """
    st.markdown(css, unsafe_allow_html=True)
