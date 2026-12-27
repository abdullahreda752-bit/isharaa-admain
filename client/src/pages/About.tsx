import { ArrowRight, BookOpen, CircleAlert, ExternalLink, ShieldCheck, Sparkles } from "lucide-react";

export default function About() {
  return <div className="about-page" dir="rtl">
    <header className="site-header">
      <div className="header-inner">
        <a className="brand" href="/" aria-label="إشارة — الرئيسية">
          <span className="brand-mark"><img src="/ishara-mark.svg" alt="" /></span>
          <span className="brand-copy"><strong>إشارة</strong><small>تقنية تساعد على التواصل</small></span>
        </a>
        <div className="header-actions"><a className="button button-quiet" href="/"><ArrowRight size={16} />العودة للرئيسية</a></div>
      </div>
    </header>

    <main className="about-page-main">
      <span className="section-kicker">التوثيق والشفافية</span>
      <h1>مساران منفصلان، ولكل نموذج حدوده.</h1>
      <p className="about-lead">«الحروف» يتعرّف على وضعيات ثابتة من الأبجدية العربية لتهجئة كلمة. «ترجمة الكلام» تجربة كاميرا مغلقة على ١٢ عبارة من مجموعة فيديو، وليست مترجمًا عامًا للمحادثات أو بديلًا عن مترجم لغة إشارة.</p>

      <section className="about-evidence-grid">
        <article><span>٣١</span><h2>فئة إشارية</h2><p>٢٨ حرفًا أساسيًا وثلاث فئات إضافية: «ة» و«لا» و«ال».</p></article>
        <article><span>٩٨٫١٣٪</span><h2>دقة اختبار داخلي مجمّع</h2><p>١٬٨٨٩ نتيجة صحيحة من ١٬٩٢٥ صورة فريدة. بلغت النتيجة ٩٩٫٦٥٪ على ArASL و٩٦٫٩٣٪ على RGB AASL؛ وهذه ليست نتائج اختبار مستقل عن الموقّعين أو قياسًا لأداء كاميرا حية.</p></article>
        <article><span>محلي</span><h2>معالجة الكاميرا</h2><p>يستخرج المتصفح معالم اليد ويشغّل المصنف على الجهاز بعد إذنك بتشغيل الكاميرا.</p></article>
      </section>

      <section className="about-detail">
        <span className="about-detail-icon"><BookOpen size={21} /></span>
        <div>
          <h2>مصادر البيانات والإسناد</h2>
          <p>دُرّب النموذج من مجموعتين لصور الأبجدية الثابتة: <em>Arabic Sign Language Alphabet (ArSL)</em> المنشورة باسم BIRAFANE Imane، ومجموعة <em>RGB Arabic Alphabets Sign Language Dataset</em> عبر مرآة NOUR CHOCHARAH على Kaggle، والمرتبطة ببيانات المؤلفين Muhammad Al-Barham وزملائه وورقتهم المنشورة على arXiv.</p>
          <p>تُذكر بيانات ArSL مع ملف ترخيص داخل الأرشيف يورد <strong>CC BY 4.0</strong>، ويُستخدم ملف <code>class_mapping.csv</code> للتوسيم؛ جدول الفئات في README يتعارض مع ذلك الملف، لذا لم ندّعِ تحققًا لغويًا مستقلًا. أما مصدر RGB، فالورقة تذكر <strong>CC BY-NC-SA 4.0</strong>، بينما قد تعرض صفحة Kaggle الأصلية <strong>CC BY-SA 4.0</strong>، والمرآة تسجل الترخيص «Unknown». أكد صاحب المشروع امتلاكه إذنًا واضحًا لتدريب ونشر نموذج مشتق. نحتفظ بالإسناد ولا نوزع الصور الخام ضمن الموقع أو المستودع.</p>
          <div className="about-source-links">
            <a href="https://www.kaggle.com/datasets/birafaneimane/arabic-sign-language-alphabet-arsl-dataset" target="_blank" rel="noreferrer">مجموعة ArSL على Kaggle <ExternalLink size={14} /></a>
            <a href="https://creativecommons.org/licenses/by/4.0/" target="_blank" rel="noreferrer">نص CC BY 4.0 <ExternalLink size={14} /></a>
            <a href="https://www.kaggle.com/datasets/nourchocharah/rgb-arabic-alphabets-sign-language-dataset-jpg" target="_blank" rel="noreferrer">مرآة RGB AASL على Kaggle <ExternalLink size={14} /></a>
            <a href="https://www.kaggle.com/datasets/muhammadalbrham/rgb-arabic-alphabets-sign-language-dataset" target="_blank" rel="noreferrer">مجموعة المؤلفين الأصلية <ExternalLink size={14} /></a>
            <a href="https://arxiv.org/abs/2301.11932" target="_blank" rel="noreferrer">ورقة RGB AASL <ExternalLink size={14} /></a>
            <a href="https://creativecommons.org/licenses/by-nc-sa/4.0/" target="_blank" rel="noreferrer">نص CC BY-NC-SA 4.0 <ExternalLink size={14} /></a>
            <a href="https://creativecommons.org/licenses/by-sa/4.0/" target="_blank" rel="noreferrer">نص CC BY-SA 4.0 <ExternalLink size={14} /></a>
          </div>
        </div>
      </section>

      <section className="about-detail">
        <span className="about-detail-icon"><Sparkles size={21} /></span>
        <div>
          <h2>خريطة الفئات والتدريب</h2>
          <p>تتبع فئات ArSL ملف <code>class_mapping.csv</code> المرفق، مع توثيق تعارضه مع جدول README. وربطنا أسماء RGB بحسب جدول الورقة الأصلية: <code>AL → لا</code> و<code>LAA → ال</code> و<code>ALEF → أ</code>؛ وجرى توحيد كتابة الفئة الأخيرة إلى «ا» لتوافق النموذج السابق. اندمجت «لا» مع فئتها الموجودة وأضيفت «ال»، فأصبح العدد النهائي ٣١ فئة.</p>
          <p>الأرشيف المدقق لمصدر RGB احتوى ٧٬٨٥٧ صورة. احتفظ التدريب بـ١٩٨ نسخة متطابقة داخل فئات RGB وبـ٢١٨ نسخة داخل ArASL كصفوف تدريب إضافية؛ هذه النسخ لا تضيف تنوعًا بصريًا جديدًا. استُبعدت ٣ مجموعات تضم ٨ ملفات متطابقة ذات وسوم متعارضة. استخرج MediaPipe معالم يد صالحة من ١٣٬٣٣٥ عينة من المصدرين معًا: ٥٬٨٨٤ من ArASL و٧٬٤٥١ من RGB AASL. خُصصت ٩٬٤٩٩ عينة للتدريب و١٬٩١١ للتحقق و١٬٩٢٥ للاختبار؛ كل مجموعة نسخ مطابقة وُضعت في التدريب فقط، والاختبار يتضمن صورًا فريدة لا نسخًا مطابقة لبيانات التدريب. أفضل دقة تحقق ٩٧٫٩٦٪.</p>
        </div>
      </section>

      <section className="about-detail" id="phrase-data">
        <span className="about-detail-icon"><CircleAlert size={21} /></span>
        <div>
          <h2>تجربة كاميرا للعبارات الـ١٢</h2>
          <p>مجموعة الفيديو لا تحتوي ١٠٠ كلمة ولا ترجمة مفتوحة للجمل؛ هي ١٢ عبارة فقط. من أصل ٥٥١ ملفًا، اكتشفنا ١٠٧ بصمات فيديو فريدة، مع فيديو مطابق واحد في فئتين مختلفتين، واستُبعد التعارض من التدريب. ملفات التحقق الأصلية تتداخل مع التدريب، لذلك أُعيد تقسيم الفيديوهات الفريدة حسب بصمة المحتوى قبل التدريب. لا تتضمن البيانات هوية الموقّع، لذا لا يمكن اعتبار أي اختبار منها اختبارًا على مؤدين جدد.</p>
          <p>في اختبار محجوب على مستوى الفيديو، أصاب النموذج ١٣ من ١٧ فيديو (٧٦٫٤٧٪)؛ وكانت دقة النوافذ الزمنية ٦٧٫٤٦٪. الاختبار صغير جدًا، وفي كل فئة فيديو أو اثنان فقط، ولا توجد معرّفات للموقّعين؛ لذلك لا يقيس الأداء على أشخاص جدد ولا يثبت دقة الكاميرا الواقعية. المسار الجديد منفصل عن القاموس وعن نموذج الأبجدية: يلتقط معالم اليد ويصنّف نافذة قصيرة ضمن الفئات الاثنتي عشرة فقط. إنه نموذج أولي مغلق الفئات؛ قد يعطي تسمية خاطئة لأي إشارة خارج نطاقه، ودرجة النموذج ليست احتمالًا موثوقًا. لا نعرضه كمترجم عام أو ترجمة محادثة، ويحتاج تطويره إلى تسجيلات إضافية من مؤدين جدد ومراجعة بشرية.</p>
          <div className="about-source-links"><a href="https://www.kaggle.com/datasets/mohamedsaeed823/arslvideodataset" target="_blank" rel="noreferrer">صفحة مجموعة الفيديو المرسلة <ExternalLink size={14} /></a><a href="https://creativecommons.org/publicdomain/zero/1.0/" target="_blank" rel="noreferrer">نص ترخيص CC0 <ExternalLink size={14} /></a></div>
        </div>
      </section>

      <section className="about-detail">
        <span className="about-detail-icon"><ShieldCheck size={21} /></span>
        <div>
          <h2>كيف نقرأ نتيجة الاختبار؟</h2>
          <p>بلغت دقة الاختبار المحجوب ٩٨٫١٣٪ على ١٬٩٢٥ عينة فريدة: ٨٥١ من ArASL و١٬٠٧٤ من RGB AASL. قُسمت الملفات بحسب ترتيبها، لا بحسب هوية الموقّع؛ والمجموعتان لا توفران معرّفات موثوقة للموقّعين. لذلك لا تثبت النتيجة التعميم على أشخاص جدد أو كاميرات وظروف مختلفة ولا تمثل قياس أداء حيًّا. قد تختلف النتيجة الواقعية عن الاختبار الداخلي. لا تُقارن هذه النتيجة مباشرة بالرقم السابق لأن مجموعات العينات وطريقة توزيع التكرارات تغيّرت.</p>
          <p>يختار المصنف فئة واحدة من فئاته حتى لو كانت الإشارة خارج نطاقه، ودرجات softmax غير معايرة ولا تمثل احتمال ثقة موثوقًا. لا تستخدم الأداة في الطوارئ أو لاتخاذ قرارات مهمة.</p>
        </div>
      </section>

      <aside className="about-warning"><CircleAlert size={19} /><p>«الحروف» أداة لتهجئة الأبجدية العربية الثابتة، و«ترجمة الكلام» نموذج تجريبي محدود بـ١٢ عبارة فقط. لا يوصف أي منهما بأنه مترجم شامل أو نموذج موثوق للغة الإشارة المصرية. مجموعة الفيديو لا تكفي وحدها لبناء مترجم عبارات موثوق، وبيانات صور الأبجدية لا تُستخدم في تدريب مسار الكلام.</p></aside>
    </main>

    <footer className="site-footer">
      <a className="footer-brand" href="/"><span className="brand-mark small"><img src="/ishara-mark.svg" alt="" /></span><strong>إشارة</strong></a>
      <span>مصادر النموذج وحدوده موضّحان للمستخدم.</span>
      <span className="footer-credit">تطوير عبدالله رضا عبدالله</span>
    </footer>
  </div>;
}
