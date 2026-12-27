import { useEffect, useState } from "react";
import { ArrowLeft, BadgeCheck, Camera, Hand, Info, Languages, ShieldCheck, Sparkles, Video, Volume2 } from "lucide-react";
import AlphabetRecognizer from "@/components/AlphabetRecognizer";

export default function Home() {
  const [installPrompt, setInstallPrompt] = useState<BeforeInstallPromptEvent | null>(null);
  useEffect(() => {
    const onBeforeInstall = (event: Event) => {
      event.preventDefault();
      setInstallPrompt(event as BeforeInstallPromptEvent);
    };
    window.addEventListener("beforeinstallprompt", onBeforeInstall);
    return () => window.removeEventListener("beforeinstallprompt", onBeforeInstall);
  }, []);

  async function installApp() {
    if (!installPrompt) return;
    await installPrompt.prompt();
    setInstallPrompt(null);
  }

  return <div className="site-shell" dir="rtl">
    <header className="site-header">
      <div className="header-inner">
        <a className="brand" href="/" aria-label="إشارة — الرئيسية"><span className="brand-mark"><img src="/ishara-mark.svg" alt="" /></span><span className="brand-copy"><strong>إشارة</strong><small>تقنية تساعد على التواصل</small></span></a>
        <nav className="main-nav" aria-label="التنقل الرئيسي"><a href="/speech">ترجمة الكلام</a><a href="/alphabet">الحروف</a><a href="/dictionary">القاموس</a><a href="/donate">اتبرع بإشارة</a></nav>
        <div className="header-actions">
          {installPrompt && <button className="language-button install-button" type="button" onClick={() => void installApp()}>ثبّت التطبيق</button>}
        </div>
      </div>
    </header>

    <main id="top">
      <section className="hero-section">
        <div className="hero-inner">
          <div className="hero-copy">
            <div className="eyebrow"><span className="eyebrow-dot" />تهجئة الأبجدية العربية</div>
            <h1>حوّل إشارة اليد<br />إلى حرف عربي.</h1>
            <p className="hero-description">اختر مسارك: «ترجمة الكلام» تجربة كاميرا محدودة على ١٢ عبارة مسجلة، و«الحروف» للتعرّف على أبجدية عربية ثابتة وتهجئة الكلمات حرفًا حرفًا. كل مسار له نموذج منفصل وحدوده.</p>
            <div className="hero-buttons"><a className="button button-primary" href="/speech"><Camera size={17} />ترجمة الكلام<ArrowLeft size={16} /></a><a className="button button-secondary" href="/alphabet"><Hand size={17} />الحروف</a><a className="button button-quiet" href="/dictionary"><Languages size={16} />القاموس</a></div>
            <div className="hero-proof"><ShieldCheck size={17} /><span>الكاميرا لا تعمل إلا باختيارك. تُعالج الصورة على جهازك، ولا تُرسل إلى خادم.</span></div>
          </div>
          <div className="hero-visual" aria-label="من الكاميرا إلى النص العربي">
            <div className="visual-orbit orbit-one" /><div className="visual-orbit orbit-two" />
            <div className="visual-card-top"><span className="visual-card-label"><Sparkles size={15} />تعرّف تجريبي على الحروف</span><span className="status-pill"><span />تشغيل محلي</span></div>
            <div className="direction-flow">
              <div className="flow-node"><span className="flow-icon"><Hand size={27} /></span><strong>وضعية حرف</strong><small>علامة يد ثابتة</small></div><span className="flow-connector"><ArrowLeft size={20} /></span>
              <div className="flow-node"><span className="flow-icon text-icon"><span className="hero-arabic">ع</span></span><strong>حرف عربي</strong><small>نطق تلقائي</small></div>
            </div>
            <div className="visual-note"><Info size={14} /><span>تصنيف حروف تجريبي، وليس ترجمة للمفردات</span></div>
          </div>
        </div>
      </section>

      <section id="workspace" className="workspace-section section-anchor"><AlphabetRecognizer /></section>

      <section id="about" className="about-section section-anchor">
        <div className="about-copy"><span className="section-kicker">02 / ما نقدّمه</span><h2>أداة بداية، لا وعدٌ بالكمال.</h2><p>الإصدار الحالي يصنّف إشارات حروف ثابتة ويجمعها لتهجئة كلمة؛ لا يترجم كلمات أو جملًا إشارية. نتيجة الاختبار مرتبطة ببيانات المصدر ولا تثبت الأداء على أشخاص أو كاميرات جديدة.</p><a className="about-link" href="/about">كيف دُرّب النموذج؟ وما حدوده؟<ArrowLeft size={16} /></a></div>
        <div className="about-principles">
          <article className="principle-card"><span className="principle-icon"><Camera size={19} /></span><div><h3>الكاميرا بإذنك</h3><p>لا يبدأ البث إلا عندما تضغط على التشغيل. يمكنك إيقافه في أي وقت.</p></div></article>
          <article className="principle-card"><span className="principle-icon"><ShieldCheck size={19} /></span><div><h3>خصوصية على جهازك</h3><p>لا نرفع الفيديو ولا نخزن اللقطات. ميزة النطق تستخدم صوت المتصفح.</p></div></article>
          <article className="principle-card"><span className="principle-icon"><Languages size={19} /></span><div><h3>اللغة المدعومة</h3><p>أبجدية إشارية عربية عامة؛ لا تُمثّل مفردات لغة الإشارة المصرية أو محادثاتها.</p></div></article>
          <article className="principle-card"><span className="principle-icon"><Volume2 size={19} /></span><div><h3>نطق تلقائي</h3><p>ينطق الاقتراح الجديد تلقائيًا، ويمكنك كتم الصوت وسيُحفظ اختيارك.</p></div></article>
        </div>
      </section>

      <section className="home-donate" aria-labelledby="home-donate-title">
        <div className="home-donate-copy">
          <span className="section-kicker">مساهمة المجتمع</span>
          <h2 id="home-donate-title">عندك إشارة تعرفها؟ اتبرع بيها.</h2>
          <p>اكتب الكلمة، وسجّل إشارتها من كاميرتك في ٥ ثواني، وابعتها لعبدالله على واتساب. بعد المراجعة تنضم لفهرس الموقع.</p>
        </div>
        <a className="button button-primary" href="/donate"><Video size={17} />اتبرع بإشارة<ArrowLeft size={16} /></a>
      </section>
    </main>

    <footer className="site-footer"><a className="footer-brand" href="/"><span className="brand-mark small"><img src="/ishara-mark.svg" alt="" /></span><strong>إشارة</strong></a><span>مصنف أبجدية تجريبي؛ لا يترجم مفردات مصرية أو محادثات متصلة.</span><span className="footer-credit">تطوير عبدالله رضا عبدالله</span><a className="back-top" href="/about">المصدر والقيود</a></footer>
  </div>;
}
