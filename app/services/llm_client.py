import os
import sys
import json
import re
from dotenv import load_dotenv
from typing import List, Dict
from google.genai import Client

sys.stdout.reconfigure(encoding="utf-8")

# تحميل متغيرات البيئة من ملف .env
load_dotenv()

# الحصول على المفتاح
API_KEY = os.getenv("GEMINI_API_KEY")
if not API_KEY:
    raise ValueError("❌ لم يتم العثور على GEMINI_API_KEY في ملف .env")

# إنشاء العميل
client = Client(api_key=API_KEY)


def extract_paragraphs_from_llm(text: str) -> List[str]:
    """
    يرسل النص الخام إلى Gemini لتنظيفه وتقسيمه إلى فقرات منطقية،
    ويعيد النتيجة كقائمة JSON.
    """
    prompt = f"""
    المهمة:
    - استلم النص التالي كما هو من ملف PDF (قد يحتوي على مشاكل في التنسيق).
    - قم بتنظيفه من الرموز غير الضرورية أو التقطيع الخاطئ.
    - صحح الأخطاء الناتجة عن استخراج النص.
    - أعد النص على شكل فقرات مكتملة المعنى.
    - أسماء المراجع وروابطها أرجعها كفقرات منفصلة.
    - الجداول إن استطعت قراءتها قم بتلخيصها.
    - حافظ على الفقرات الأساسية كما هي.
    - أرجع النتيجة في JSON يحوي قائمة "paragraphs".

    النص:
    {text}
    """

    response = client.models.generate_content(
        model="gemini-2.5-pro",
        contents=prompt
    )

    raw_output = response.text.strip()

    # 🔎 يدعم {} أو []
    json_match = re.search(r"(\{.*\}|\[.*\])", raw_output, re.DOTALL)
    if not json_match:
        raise ValueError("❌ لم يتم العثور على JSON صالح في استجابة Gemini")

    json_text = json_match.group(0)

    try:
        result = json.loads(json_text)
        if isinstance(result, dict) and "paragraphs" in result:
            return result["paragraphs"]
        elif isinstance(result, list):  # fallback لو رجع مباشرة قائمة
            return result
        else:
            raise ValueError("❌ تنسيق JSON غير متوقع من Gemini")
    except json.JSONDecodeError as e:
        raise ValueError(f"❌ خطأ في تحويل استجابة Gemini إلى JSON: {e}")


def llm_classify_paragaphs(paragraphs: List[Dict]) -> List[Dict]:
    """
    يعيد تصنيف الفقرات باستخدام Gemini.
    """
    prompt = f"""
    ستستلم فقرات مصنفة من قبل نموذج أولي.
    المهمة:
    - قم بإعادة تصنيف هذه الفقرات بشكل صحيح.
    - استخدم التصنيفات التالية فقط:
      ['أهداف البحث', 'الإطار النظري', 'الخاتمة', 'الدراسات السابقة', 'المراجع',
       'المناقشة', 'المنهجية', 'النتائج', 'مشكلة البحث', 'مقدمة']
    - أرجع النتيجة في JSON على شكل قائمة، حيث كل عنصر:
        {{"text": "نص الفقرة", "label": "التصنيف"}}

    الفقرات:
    {json.dumps(paragraphs, ensure_ascii=False, indent=2)}
    """

    response = client.models.generate_content(
        model="gemini-2.5-pro",
        contents=prompt
    )

    raw_output = response.text.strip()

    # 🔎 يدعم {} أو []
    json_match = re.search(r"(\{.*\}|\[.*\])", raw_output, re.DOTALL)
    if not json_match:
        raise ValueError("❌ لم يتم العثور على JSON صالح في استجابة Gemini")

    json_text = json_match.group(0)

    try:
        result = json.loads(json_text)
        if isinstance(result, list):
            return result
        elif isinstance(result, dict) and "paragraphs" in result:
            return result["paragraphs"]
        else:
            raise ValueError("❌ تنسيق JSON غير متوقع من Gemini")
    except json.JSONDecodeError as e:
        raise ValueError(f"❌ خطأ في تحويل استجابة Gemini إلى JSON: {e}")


def final_evaluation(paragraphs: List[Dict]) -> Dict:
    """
    تقييم نهائي للفقرات المصنفة بدقة أكبر:
    - إحصائيات توزيع ونسب.
    - تقييم جودة كل قسم.
    - ملاحظات وتوصيات من Gemini.
    """
    import json
    from collections import Counter

    # 1️⃣ إحصائيات أولية
    total_paragraphs = len(paragraphs)
    labels = [p["label"] for p in paragraphs if "label" in p]
    distribution = Counter(labels)

    # حساب النسب المئوية
    percentages = {label: round((count / total_paragraphs) * 100, 2)
                   for label, count in distribution.items()}

    # 2️⃣ تجهيز نص منظم لإرساله إلى LLM
    grouped = {}
    for p in paragraphs:
        label = p["label"]
        grouped.setdefault(label, []).append(p["text"])

    structured_text = ""
    for label, paras in grouped.items():
        structured_text += f"\n### {label} ({len(paras)} فقرات):\n"
        structured_text += "\n".join(paras[:3])  # أخذ عينات فقط

    # 3️⃣ الطلب من Gemini تقييم نوعي
    prompt = f"""
    المهمة:
    لديك أطروحة أكاديمية مقسمة إلى أقسام (مقدمة، منهجية، نتائج، مناقشة، خاتمة...).
    المطلوب:
    1- قيّم جودة كل قسم بشكل منفصل (هل هو كافٍ، ضعيف، أو مفقود).
    2- علّق على التوازن بين الأقسام (هل المقدمة طويلة جدًا؟ هل المناقشة ضعيفة؟).
    3- قدّم ملاحظات لغوية عامة (الوضوح، الأسلوب).
    4- اكتب 3-5 توصيات عملية لتحسين الأطروحة.

    النصوص (عينات مختصرة من كل قسم):
    {structured_text}
    """

    try:
        response = client.models.generate_content(
            model="gemini-2.5-pro",
            contents=prompt
        )
        qualitative_feedback = response.text.strip()
    except Exception as e:
        qualitative_feedback = f"❌ تعذّر الحصول على تقييم نوعي من LLM: {e}"

    # 4️⃣ التقرير النهائي
    report = {
        "total_paragraphs": total_paragraphs,
        "distribution": dict(distribution),
        "percentages": percentages,
        "qualitative_feedback": qualitative_feedback
    }

    return report
