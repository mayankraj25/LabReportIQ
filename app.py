import streamlit as st
from main import process_report

st.set_page_config(page_title="LabReportIQ (Ollama Edition)", layout="wide")
st.title("🧪 LabReportIQ — Medical Report Auditor")

uploaded_file = st.file_uploader("Upload scanned report image (JPG/PNG)", type=["jpg", "jpeg", "png"])
process = st.button("Analyze")

if uploaded_file and process:
    with st.spinner("Analyzing..."):
        text, analysis = process_report(uploaded_file)

    st.subheader("📄 Extracted Text")
    st.text_area("Report Text", text, height=300)

    st.subheader("🧠 AI-Powered Audit")
    st.markdown(analysis)
else:
    st.info("Upload a lab report to begin.")