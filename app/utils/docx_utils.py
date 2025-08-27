# app/utils/docx_utils.py
import docx

def extract_text_from_docx(docx_bytes: bytes) -> str:
    doc = docx.Document(docx_bytes)
    text = ""
    for para in doc.paragraphs:
        text += para.text + '\n'
    return text