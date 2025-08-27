# 📚 Thesis API

مشروع يعتمد على **FastAPI** لاستخراج النصوص من ملفات PDF / DOCX،  
ثم يقوم بتقطيعها إلى فقرات، وتصنيفها، وإجراء تقييم نهائي باستخدام  
نماذج BERT المدربة + Gemini LLM.

---

## 🚀 المميزات
- رفع ملفات PDF أو DOCX ومعالجتها.
- استخراج النصوص ومعالجة مشاكل التقطيع.
- تصنيف الفقرات باستخدام **CAMeL-BERT**.
- إعادة التصنيف والتحسين باستخدام **Gemini 2.5 Pro**.
- حفظ النتائج في قاعدة بيانات أو ملفات JSON.
- تقييم شامل للأطروحة.

---

## 📦 المتطلبات

- Python 3.9 أو أحدث
- إنشاء بيئة عمل افتراضية:
  ```bash
  python -m venv venv
  source venv/bin/activate   # Linux / Mac
  venv\Scripts\activate      # Windows
  ```
- تثبيت المتطلبات:
  ```bash
  pip install -r requirements.txt
  ```

---

## ⚙️ طريقة التشغيل

1. تشغيل الخادم:
   ```bash
   uvicorn app.main:app --reload
   ```

2. الدخول إلى واجهة التوثيق التفاعلية:
   ```
   http://localhost:8000/docs
   ```

---

## 🗂 هيكلية المشروع

```
app/
  routers/
  services/
  models/
  schemas/
  utils/
data/
requirements.txt
README.md
```

---

## 📝 طريقة الاستخدام

- أرسل ملف PDF أو DOCX عبر نقطة النهاية `/api/process-file`.
- ستستقبل النتيجة على شكل JSON يحتوي الفقرات المصنفة والتقييم النهائي.

---

## 👨‍💻 فريق العمل

- اسمك أو أسماء المشاركين
