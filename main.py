import tempfile
from utils.trocr_ocr import extract_text_tesseract
from utils.llm_analysis import analyze_lab_report

def process_report(file):
    suffix=file.type.split("/")[-1]
    with tempfile.NamedTemporaryFile(suffix=f".{suffix}", delete=False) as tmp:
        tmp.write(file.read())
        file_path=tmp.name
    text=extract_text_tesseract(file_path)
    analysis = analyze_lab_report(text)
    return text, analysis

