# app/routers/file.py
from fastapi import APIRouter, UploadFile, File, HTTPException
from app.utils.pdf_utils import extract_text_from_pdf
from app.utils.docx_utils import extract_text_from_docx
from app.services.llm_client import extract_paragraphs_from_llm, llm_classify_paragaphs, final_evaluation
from app.services.classifier import classify_paragraphs 
from app.utils.data_store import save_classified_paragraphs

router = APIRouter()

@router.post("/process-file")
async def process_file(file: UploadFile = File(...)):
    try:
        if not (file.filename.endswith(".pdf") or file.filename.endswith(".docx")):
            return {"error": "الملف يجب أن يكون PDF أو DOCX."}
        contents = await file.read()
        ext = file.filename.split('.')[-1].lower()
        if ext == "pdf":
            raw_text = extract_text_from_pdf(contents)
        elif ext == "docx":
            raw_text = extract_text_from_docx(contents)
        paragraphs = extract_paragraphs_from_llm(raw_text)
        classified = classify_paragraphs(paragraphs)
        true_classified = llm_classify_paragaphs(classified)
        save_classified_paragraphs(true_classified)
        result = final_evaluation(true_classified)
        return result
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
