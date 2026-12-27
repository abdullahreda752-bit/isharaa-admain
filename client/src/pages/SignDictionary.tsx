import { useEffect, useMemo, useState } from "react";
import { AlertCircle, ArrowLeft, BookOpen, LoaderCircle, Play, Search, ShieldCheck, Video } from "lucide-react";
import { searchSignEntries, type SignEntry } from "@/lib/signDictionary";

type Catalog = { count: number; sourcePageCount: number; directVideoCount: number; pagesWithoutDirectVideo: number; sourceName: string; sourceAbout: string; items: SignEntry[] };

export default function SignDictionary() {
  const [catalog, setCatalog] = useState<Catalog | null>(null);
  const [query, setQuery] = useState("");
  const [selected, setSelected] = useState<SignEntry | null>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState(false);
  const [videoError, setVideoError] = useState(false);
  const [videoAttempt, setVideoAttempt] = useState(0);

  useEffect(() => {
    setVideoError(false);
    setVideoAttempt(0);
  }, [selected?.id]);

  useEffect(() => {
    let active = true;
    fetch("/data/menasy-signs.json")
      .then((response) => {
        if (!response.ok) throw new Error("catalog unavailable");
        return response.json() as Promise<Catalog>;
      })
      .then((data) => {
        if (!active) return;
        setCatalog(data);
        setLoading(false);
      })
      .catch(() => {
        if (!active) return;
        setError(true);
        setLoading(false);
      });
    return () => { active = false; };
  }, []);

  const results = useMemo(() => catalog ? searchSignEntries(catalog.items, query) : [], [catalog, query]);

  return <div className="site-shell" dir="rtl">
    <header className="site-header">
      <div className="header-inner">
        <a className="brand" href="/" aria-label="إشارة — الرئيسية"><span className="brand-mark"><img src="/ishara-mark.svg" alt="" /></span><span className="brand-copy"><strong>إشارة</strong><small>تقنية تساعد على التواصل</small></span></a>
        <nav className="main-nav" aria-label="التنقل الرئيسي"><a href="/">الرئيسية</a><a href="/about">عن النماذج</a></nav>
        <a className="header-cta" href="/"><ArrowLeft size={16} />العودة للرئيسية</a>
      </div>
    </header>

    <main className="dictionary-page">
      <div className="dictionary-intro">
        <span className="section-kicker">قاموس مرئي — بحث من كلمة إلى إشارة</span>
        <h1>اكتب الكلمة، وشاهد الإشارة.</h1>
        <p>ابحث في فهرس الإشارات العربية، وشاهد الفيديو داخل الصفحة عندما يكون متوفرًا.</p>
      </div>

      <section className="dictionary-card" aria-label="البحث عن إشارة">
        <label className="dictionary-search" htmlFor="sign-query"><Search size={20} aria-hidden="true" />
          <input id="sign-query" type="search" value={query} onChange={(event) => { setQuery(event.target.value); setSelected(null); }} placeholder="مثال: ماء، أهلاً وسهلاً، شكراً…" autoComplete="off" />
          {query && <button className="dictionary-clear" type="button" onClick={() => { setQuery(""); setSelected(null); }}>مسح</button>}
        </label>
        <div className="dictionary-status" aria-live="polite">
          {loading && <><LoaderCircle className="spinner" size={15} /> جارٍ تحميل فهرس الكلمات…</>}
          {!loading && !error && !query.trim() && <><BookOpen size={15} /> الفهرس يضم {catalog?.count.toLocaleString("ar-EG")} مدخلًا من {catalog?.sourcePageCount.toLocaleString("ar-EG")} صفحة، منها {catalog?.directVideoCount.toLocaleString("ar-EG")} برابط فيديو مباشر.</>}
          {!loading && !error && query.trim() && <><Search size={15} /> {results.length ? `نتائج البحث عن «${query}» — ${results.length} نتيجة ظاهرة` : `لا توجد نتيجة مطابقة لـ«${query}». جرّب كلمة أبسط أو مرادفها.`}</>}
          {error && <><AlertCircle size={15} /> تعذّر تحميل فهرس البحث. تحقّق من الاتصال ثم أعد تحميل الصفحة.</>}
        </div>

        <div className="dictionary-layout">
          <div className="dictionary-results" aria-label="نتائج البحث">
            {results.map((entry) => <button className={`dictionary-result${selected?.id === entry.id ? " selected" : ""}`} key={entry.id} type="button" onClick={() => setSelected(entry)} aria-pressed={selected?.id === entry.id}>
              <span className="dictionary-thumb dictionary-thumb-empty"><Video size={18} /></span>
              <span className="dictionary-result-copy"><strong>{entry.title}</strong><small>{entry.english || entry.category || "إشارة من القاموس"}</small></span>
              <Play className="dictionary-play-icon" size={16} />
            </button>)}
            {!loading && !error && query.trim() && results.length === 0 && <div className="dictionary-empty"><Search size={21} /><span>جرّب حذف كلمة زائدة، أو ابحث بالإنجليزية إن كنت تعرف المرادف.</span></div>}
          </div>

          <div className="dictionary-player" aria-live="polite">
            {selected ? <>
              <div className="dictionary-selected-title"><div><span className="section-kicker">الإشارة المختارة</span><h2>{selected.title}</h2>{selected.english && <span className="dictionary-english" dir="ltr">{selected.english}</span>}</div></div>
              <div className="dictionary-video-gate">{selected.videoUrl ? videoError ? <div className="dictionary-video-error" role="alert"><span className="dictionary-player-icon"><AlertCircle size={25} /></span><strong>تعذّر تشغيل هذا المقطع</strong><p>تحقّق من الاتصال، ثم حاول تشغيله مرة أخرى أو اختر مقطعًا آخر.</p><button className="button button-secondary" type="button" onClick={() => { setVideoError(false); setVideoAttempt((attempt) => attempt + 1); }}><Play size={16} />حاول مرة أخرى</button></div> : <video key={`${selected.id}-${videoAttempt}`} className="dictionary-video" src={selected.videoUrl} controls playsInline preload="metadata" onError={() => setVideoError(true)} aria-label={`فيديو إشارة ${selected.title}`} /> : <><span className="dictionary-player-icon"><Video size={25} /></span><strong>الفيديو غير متوفر لهذا المدخل</strong><p>يمكنك اختيار إشارة أخرى لها مقطع مرئي.</p></>}</div>
              {selected.description && <p className="dictionary-description">{selected.description}</p>}
              <div className="dictionary-credit"><ShieldCheck size={15} /><span>يُعرض المقطع داخل الصفحة؛ لا تُرفع إشاراتك أو بحثك.</span></div>
            </> : <div className="dictionary-player-empty"><span className="dictionary-player-icon"><Video size={25} /></span><strong>اختر إشارة لمشاهدة الفيديو</strong><p>اكتب كلمة أولاً، ثم اضغط على إحدى النتائج.</p></div>}
          </div>
        </div>
      </section>

      <aside className="dictionary-caveat"><AlertCircle size={18} /><p><strong>تنبيه عن اللغة:</strong> هذا فهرس إشارات عربية؛ لا نفترض أن كل إشارة فيه مطابقة للهجة المصرية أو لكل سياق. تعرض الميزة كلمة مفردة وفيديو مرجعيًا، ولا تحوّل جملة كاملة إلى تسلسل إشاري. يتضمن الفهرس {catalog?.sourcePageCount.toLocaleString("ar-EG")} مدخلًا، ولا يتوفر مقطع مباشر لبعضها.</p></aside>
    </main>

    <footer className="site-footer"><a className="footer-brand" href="/"><span className="brand-mark small"><img src="/ishara-mark.svg" alt="" /></span><strong>إشارة</strong></a><span>مرجع فيديو للمفردات؛ لا يُعدّ ترجمة محادثة متصلة.</span><a className="back-top" href="/about">المصدر والقيود</a></footer>
  </div>;
}
