# DocuSense — Integrated RAG Demo

واجهة Streamlit لتشغيل مكونات الفريق كما تم تسليمها، مع الحفاظ على ملفات ونتائج كل Member. تم وضع طبقة الربط والإصلاحات الإضافية في ملفات Member 6 فقط. أكواد Member 2 وMember 3 وMember 4 وملفات تقييم Member 5 الأصلية محفوظة؛ تم فقط إصلاح تنسيق JSONL المعطوب في ملفات البيانات دون تغيير محتوى السجلات أو ترتيبها.

## GitHub والـ Demo

تمت إضافة دليل عملي منفصل لرفع المشروع على GitHub وتشغيل العرض المحلي:

`GITHUB_AND_DEMO_GUIDE.md`

يوضح الدليل إنشاء repository، وأوامر Git، وإعداد `.env`، وتشغيل `run_demo.bat`،
وسيناريو عرض مقترح أمام الدكتور.

## التشغيل السريع — Windows

1. ثبّت Python 3.11 أو 3.12.
2. افتح مجلد المشروع.
3. شغّل `run_demo.bat`.
4. عند أول تشغيل، سيُنشأ ملف `.env` من `.env.example` ويتوقف السكريبت لتضيف بيانات مزود الـ LLM.
5. افتح `.env` وأضف API key حقيقي واسم الموديل الصحيح لمزودك.
6. شغّل `run_demo.bat` مرة أخرى. سيفتح Streamlit رابط التطبيق المحلي في المتصفح.

بديل Linux/macOS: `./run_demo.sh`.

## إعداد مزود LLM

في `.env` اختر إعدادًا واحدًا فقط. مثال OpenAI-compatible:

```env
LLM_PROVIDER=openai
LLM_MODEL=your-model-name
LLM_BASE_URL=https://api.openai.com/v1
LLM_API_KEY=your-real-api-key
RAG_TOP_K=3
RAG_MIN_TOP_SCORE=0.673
LLM_MAX_OUTPUT_TOKENS=1500
```

أو Anthropic:

```env
LLM_PROVIDER=anthropic
LLM_MODEL=your-supported-model
ANTHROPIC_API_KEY=your-real-api-key
```

لا تضع مفاتيح حقيقية في `.env.example` ولا تشارك ملف `.env`. النسخة المسلّمة لا تحتوي على ملف `.env` أو مفاتيح API.

## مسار البيانات المتكامل

1. **Member 1:** `member1_processing.py` يستخدم PyMuPDF ويخرج نفس حقول الصفحة الأساسية: `document_id`, `document_name`, `page_number`, `text`, `char_count`, `extraction_status`, `quality_status`، مع حقول تدقيق إضافية. يتم رصد تكرار أسطر الهوامش كمرشحات دون حذفها تلقائيًا.
2. **Member 2:** `team_components/member2/chunking_module.py` الأصلي يعالج الصفحات باستخدام `prepare_pages`, `build_chunks`, `add_flags` وبالإعدادات الأصلية (300 tokens / overlap 30). تم إصلاح JSONL الخاص بالـ chunks ليصبح سجلًا صالحًا لكل سطر، مع الحفاظ على 3,495 سجلًا وترتيبها.
3. **Member 3:** `team_components/member3/retrieval.py` و`faiss.index` الأصليان محفوظان دون تعديل. تم إصلاح تنسيق `metadata.jsonl` فقط، مع الحفاظ على 3,495 سجلًا وترتيب `chunk_id` المطابق لبيانات Member 2. فهرس FAISS الأساسي لا يُكتب أو يُعدّل.
4. **Uploads:** Embeddings الملفات المرفوعة تُنشأ باستخدام نفس نموذج BGE-small ونفس query prefix الخاصين بـ Member 3، وتُدمج نتائجها مع FAISS أثناء الجلسة.
5. **Member 4:** `AnswerGenerator` الأصلي مسؤول عن prompt والتحقق من citations وabstention.
6. **Member 5:** Dataset ونتائج وتجارب Member 5 الأصلية محفوظة دون تعديل. يوجد مشغّل تقييم إضافي يختبر نفس Dataset على مسار الدمج الذي يستخدمه الموقع.

## استخدام الموقع

1. ارفع PDF أو أكثر من الشريط الجانبي.
2. اضغط **Process documents**.
3. تظهر تحذيرات الصفحات ذات النص القليل أو الصفحات المصورة التي لم يمكن استخراج نص منها.
4. اسأل سؤالًا في مربع المحادثة.
5. تظهر الإجابة أو رسالة abstention، ومعها المصادر وأرقام الصفحات عند وجود إجابة مدعومة.

الملفات المرفوعة محفوظة في Streamlit session state فقط؛ تُمسح عند انتهاء الجلسة أو إعادة تشغيل التطبيق. زر **Clear uploaded documents** يمسح ملفات الجلسة دون المساس بفهرس الفريق الأساسي.

## OCR (اختياري)

Member 1 الأصلي وثّق أن OCR لم يكن منفذًا في مجموعة البيانات المسلّمة. أضفت دعمًا اختياريًا لا يغيّر السلوك الافتراضي:

- ثبّت Tesseract OCR على الجهاز وأضف مساره إلى PATH.
- في `.env` اضبط `OCR_ENABLED=true` و`OCR_LANGUAGE=eng` (أو لغة مثبتة في Tesseract).
- عند وجود صفحة مصورة بلا نص، سيحاول PyMuPDF تشغيل OCR. إذا لم يكن Tesseract متاحًا، ستُعلّم الصفحة كغير قابلة للاستخراج بدل إيقاف التطبيق.

## تقييم Member 5 على التطبيق المتكامل

بعد إعداد `.env` وتثبيت المتطلبات، شغّل من مجلد المشروع:

```bash
python run_integrated_member5_eval.py
```

ولإضافة PDF بنفس مسار Upload الخاص بالموقع أثناء التقييم:

```bash
python run_integrated_member5_eval.py --pdf "path/to/document.pdf"
```

يمكن تمرير أكثر من `--pdf`. النتائج تكتب إلى `team_components/member5/integrated_generation_eval.csv`، ويُعاد استخدام `eval_dataset.jsonl` الأصلي دون تعديله. مقاييس retrieval وcitation تُحسب آليًا. عمودا `manual_answer_correctness` و`manual_faithfulness` يتركان فارغين عمدًا حتى يراجعهما الفريق بشريًا؛ لا يتم اختلاق نتيجة لهما.

## الاختبارات

```bash
python -m unittest discover -s tests -v
PYTHONPATH=team_components/member4 pytest -q team_components/member4/tests/test_generation.py
```

اختبارات Member 6 تشمل استخراج Member 1 وحفظ metadata، سلامة Dataset الخاص بـ Member 5، سلامة جميع ملفات JSONL، تطابق ترتيب Member 2/3، واختبارات CombinedRetriever. اختبارات Member 4 الأصلية: 29 passed و1 skipped في بيئة المراجعة. تحميل FAISS والنموذج الفعلي وتشغيل Streamlit يحتاج تثبيت المتطلبات الكاملة.

## محتويات المشروع

- `app.py`, `integration.py`, `member1_processing.py`: تطبيق Member 6 وطبقة الربط.
- `team_components/member1/`: ملفات PDF ونتائج الاستخراج والتوثيق الأصلية. تم إصلاح JSONL للاستخراج ليصبح صالحًا (1,548 صفحة).
- `team_components/member2/`: كود chunking وتجارب وembeddings الأصلية؛ JSONL مُصلح (3,495 chunk).
- `team_components/member3/`: FAISS وChromaDB ونتائج الاختبار الأصلية؛ JSONL metadata مُصلح (3,495 سجلًا).
- `team_components/member4/`: حزمة LLM والـ prompts والـ validation والـ abstention والوثائق.
- `team_components/member5/`: Dataset ونتائج وتقرير الأخطاء وسكريبتات التقييم الأصلية.

## حدود معروفة

- OCR اختياري ويحتاج تثبيت Tesseract على الجهاز؛ لا يمكن ضمان قراءة كل الصفحات المصورة أو الجداول والرسومات.
- الملفات المرفوعة مؤقتة داخل الجلسة ولا تُخزّن دائمًا.
- تشغيل الإجابات الحقيقية يحتاج API key صالحًا واتصالًا بمزود LLM، أو endpoint محلي يعمل.
- تقييم correctness وfaithfulness النهائي يحتاج مراجعة بشرية بجانب المقاييس الآلية.
