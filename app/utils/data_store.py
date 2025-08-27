# app/utils/data_store.py
import json
import os

def save_classified_paragraphs(paragraphs, path="data/classified_paragraphs.jsonl"):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "a", encoding="utf-8") as f:
        for item in paragraphs:
            json.dump(item, f, ensure_ascii=False)
            f.write("\n")
