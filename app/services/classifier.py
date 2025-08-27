# app/services/classifier.py
from typing import List, Dict
import numpy as np
from transformers import AutoTokenizer, AutoModelForSequenceClassification
import torch
from sklearn.preprocessing import LabelEncoder

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# تحميل النموذج والمدخلات
model_path = "C:\\Users\\admin\\Desktop\\thesis-api\\app\\models\\saved_model_camelbert"
tokenizer = AutoTokenizer.from_pretrained(model_path)
model = AutoModelForSequenceClassification.from_pretrained(model_path).to(device)
model.eval()

# الفئات المدربة
labels = ['أهداف البحث', 'الإطار النظري', 'الخاتمة', 'الدراسات السابقة', 'المراجع',
          'المناقشة', 'المنهجية', 'النتائج', 'مشكلة البحث', 'مقدمة']
label_encoder = LabelEncoder()
label_encoder.fit(labels)

def classify_paragraphs(paragraphs: List[str]) -> List[Dict]:

    classified = {label: [] for label in labels}
    for paragraph in paragraphs:
        section, score = classify_paragraph(paragraph)
        classified[section].append({"text": paragraph, "confidence": score})
    return classified



def classify_paragraph(paragraph):
    inputs = tokenizer(paragraph, return_tensors="pt", truncation=True, padding=True, max_length=512).to(device)
    with torch.no_grad():
        outputs = model(**inputs)
        probs = torch.softmax(outputs.logits, dim=1)
        pred_id = torch.argmax(probs, dim=1).item()
        confidence = probs[0][pred_id].item()
    label = label_encoder.inverse_transform([pred_id])[0]
    return label, round(confidence, 2)

