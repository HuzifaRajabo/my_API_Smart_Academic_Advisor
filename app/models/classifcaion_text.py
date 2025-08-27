import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader
from transformers import AutoTokenizer, AutoModelForSequenceClassification, Trainer, TrainingArguments
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import classification_report, accuracy_score
from sklearn.model_selection import train_test_split
from tqdm import tqdm
import json
import sys
import re

# دعم الترميز العربي
sys.stdout.reconfigure(encoding="utf-8")

# إعداد الجهاز (GPU أو CPU)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"النموذج سيتم تدريبه على: {device}\n")

# تحميل البيانات
print("1. تحميل البيانات...")
try:
    with open("academic_paragraphs_fixed.json", "r", encoding="utf-8") as file:
        data = json.load(file)
    df = pd.DataFrame(data)
    print(f"  - عدد العينات الإجمالي: {len(df)}")
except FileNotFoundError:
    print("  - خطأ: ملف البيانات 'academic_paragraphs_fixed.json' غير موجود. يرجى التأكد من مساره.")
    sys.exit()

# ترميز الفئات
print("2. ترميز الفئات النصية...")
label_encoder = LabelEncoder()
df['label_encoded'] = label_encoder.fit_transform(df['label'])
print(f"  - عدد الفئات: {len(label_encoder.classes_)}: {list(label_encoder.classes_)}\n")

# تقسيم البيانات
print("3. تقسيم البيانات (90% تدريب / 10% تقييم)...")
train_texts, val_texts, train_labels, val_labels = train_test_split(
    df['text'].tolist(), df['label_encoded'].tolist(), test_size=0.1, random_state=42)
print(f"  - عدد عينات التدريب: {len(train_texts)}")
print(f"  - عدد عينات التقييم: {len(val_texts)}\n")

# تحميل نموذج CAMeL الأقوى
model_name = "CAMeL-Lab/bert-base-arabic-camelbert-mix"
print(f"4. تحميل النموذج والـ Tokenizer: {model_name}")
tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModelForSequenceClassification.from_pretrained(model_name, num_labels=len(label_encoder.classes_)).to(device)
print(f"  - النموذج جاهز.\n")

# إعداد البيانات
class ParagraphDataset(torch.utils.data.Dataset):
    def _init_(self, texts, labels, tokenizer, max_len=512):
        self.texts = texts
        self.labels = labels
        self.tokenizer = tokenizer
        self.max_len = max_len

    def _getitem_(self, idx):
        item = self.tokenizer(self.texts[idx], truncation=True, padding='max_length', max_length=self.max_len)
        item['labels'] = torch.tensor(self.labels[idx])
        return item

    def _len_(self):
        return len(self.labels)

print("5. تجهيز مجموعات البيانات...")
train_dataset = ParagraphDataset(train_texts, train_labels, tokenizer)
val_dataset = ParagraphDataset(val_texts, val_labels, tokenizer)
print("  - البيانات جاهزة للتدريب.\n")

# إعداد المدرب (Trainer API)
print("6. إعداد المدرب (Hugging Face Trainer)...")
training_args = TrainingArguments(
    output_dir='./results',
    num_train_epochs=4,
    per_device_train_batch_size=16,
    per_device_eval_batch_size=16,
    warmup_steps=500,
    weight_decay=0.01,
    logging_dir='./logs',
    logging_steps=100,
    eval_steps=500,
    evaluation_strategy="steps",
    load_best_model_at_end=True,
    save_strategy="steps",
    save_total_limit=2,
    learning_rate=5e-5,
)

def compute_metrics(eval_pred):
    logits, labels = eval_pred
    predictions = torch.argmax(torch.tensor(logits), dim=1)
    acc = accuracy_score(labels, predictions)
    return {"accuracy": acc}

trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=train_dataset,
    eval_dataset=val_dataset,
    tokenizer=tokenizer,
    compute_metrics=compute_metrics,
)

# بدء التدريب
print("7. بدء التدريب...\n")
trainer.train()

# التقييم النهائي
print("\n8. التقييم النهائي على مجموعة التقييم...")
results = trainer.evaluate()
print(results)

# حفظ النموذج المدرب
print("\n9. حفظ النموذج في 'saved_model_camelbert'...")
trainer.save_model("saved_model_camelbert")
print("  - النموذج محفوظ بنجاح!")