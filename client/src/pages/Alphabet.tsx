import { ArrowRight, CircleAlert, Home, ShieldCheck } from "lucide-react";
import AlphabetRecognizer from "@/components/AlphabetRecognizer";

export default function Alphabet() {
  return <div className="about-page" dir="rtl">
    <header className="site-header">
      <div className="header-inner">
        <a className="brand" href="/" aria-label="إشارة — الرئيسية"><span className="brand-mark"><img src="/ishara-mark.svg" alt="" /></span><span className="brand-copy"><strong>إشارة</strong><small>تقنية تساعد على التواصل</small></span></a>
        <nav className="main-nav" aria-label="التنقل الرئيسي"><a href="/">الرئيسية</a><a href="/about">عن النماذج</a></nav>
        <div className="header-actions"><a className="button button-quiet" href="/"><ArrowRight size={16} />العودة للرئيسية</a></div>
      </div>
    </header>
    <main className="about-page-main alphabet-page-main">
      <span className="section-kicker">مصنف تجريبي مستقل للأبجدية العربية</span>
      <h1>كوّن الكلمة بإشارات الحروف.</h1>
      <p className="about-lead">يستخدم هذا المسار مصنفًا مدرّبًا على صوري الأبجدية الثابتة من ArASL وRGB AASL، ويغطي ٣١ فئة: ٢٨ حرفًا أساسيًا و«ة» و«لا» و«ال». يُسجَّل كل حرف مستقر مرة واحدة، وتُعتمد الكلمة عند إنزال اليد لثانية ونصف، أو بعد ٣ ثوانٍ من دون حرف جديد.</p>
      <aside className="alphabet-origin-note"><CircleAlert size={19} /><p><strong>توضيح مهم:</strong> هذه أبجدية عربية عامة وليست بيانات مفردات أو جمل من لغة الإشارة المصرية؛ لذلك يعرض النموذج حروفًا ولا يترجم الكلمات المصرية. استُخدمت خريطة <code>class_mapping.csv</code> لمصدر ArASL مع توثيق تعارضها مع جدول README، وربط RGB AASL وفق جدول الورقة الأصلية حيث <code>AL</code> تعني «لا» و<code>LAA</code> تعني «ال». لم تخضع هذه الروابط لمراجعة لغوية مستقلة؛ راجع مصادر البيانات والقيود.</p></aside>
      <AlphabetRecognizer />
      <section className="alphabet-process-note">
        <article><span><ShieldCheck size={17} /></span><div><strong>خصوصية محلية</strong><p>تُعالج معاينة اليد داخل المتصفح فقط، ولا تُرفع صور أو فيديو.</p></div></article>
        <article><span><Home size={17} /></span><div><strong>حدود النموذج</strong><p>يعالج الكاميرا محليًا ويجمع الحروف لتهجئة كلمة؛ لا ينتج ترجمة لمحادثة أو مفردة إشارية مصرية.</p></div></article>
      </section>
    </main>
    <footer className="site-footer"><a className="footer-brand" href="/"><span className="brand-mark small"><img src="/ishara-mark.svg" alt="" /></span><strong>إشارة</strong></a><span>مصنف أبجدية تجريبي لا يترجم مفردات مصرية أو محادثات متصلة.</span><span className="footer-credit">تطوير عبدالله رضا عبدالله</span><a className="back-top" href="/about">المصدر والقيود</a></footer>
  </div>;
}
