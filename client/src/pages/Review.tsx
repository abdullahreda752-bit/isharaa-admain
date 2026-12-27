import { useEffect, useMemo, useState } from "react";
import {
  AlertCircle,
  ArrowLeft,
  CheckCircle2,
  Download,
  FileJson,
  Link2,
  LoaderCircle,
  Lock,
  LogOut,
  ScanText,
  ShieldAlert,
  Trash2,
  X,
} from "lucide-react";
import { DIALECT_LABELS } from "@/lib/dialect";
import {
  decodeSubmissionCode,
  isAcceptableVideoUrl,
  mergeApprovedIntoCatalog,
  type CatalogLike,
  type DonationDraft,
} from "@/lib/donation";
import {
  addToQueue,
  approvedEntries,
  draftFromItem,
  isReviewUnlocked,
  loadQueue,
  lockReview,
  removeRejected,
  saveQueue,
  setItemStatus,
  unlockReview,
  type ReviewItem,
  type ReviewStatus,
} from "@/lib/review";
import { donatedEntryId } from "@/lib/donation";

const STATUS_LABELS: Record<ReviewStatus, string> = {
  pending: "قيد المراجعة",
  approved: "موافق عليها",
  rejected: "مرفوضة",
};

export default function Review() {
  const [unlocked, setUnlocked] = useState(false);
  const [passphrase, setPassphrase] = useState("");
  const [gateError, setGateError] = useState("");

  const [queue, setQueue] = useState<ReviewItem[]>([]);
  const [codeInput, setCodeInput] = useState("");
  const [draft, setDraft] = useState<DonationDraft | null>(null);
  const [videoUrl, setVideoUrl] = useState("");
  const [formError, setFormError] = useState("");
  const [notice, setNotice] = useState("");
  const [exporting, setExporting] = useState(false);
  const [exportError, setExportError] = useState("");

  useEffect(() => {
    document.title = "إشارة | مراجعة التبرعات";
    const meta = document.createElement("meta");
    meta.name = "robots";
    meta.content = "noindex, nofollow";
    document.head.appendChild(meta);

    const params = new URLSearchParams(window.location.search);
    const key = params.get("k");
    if (key) {
      if (unlockReview(key)) setUnlocked(true);
      params.delete("k");
      const query = params.toString();
      window.history.replaceState({}, "", `${window.location.pathname}${query ? `?${query}` : ""}`);
    } else if (isReviewUnlocked()) {
      setUnlocked(true);
    }
    setQueue(loadQueue());
    return () => meta.remove();
  }, []);

  const approved = useMemo(() => queue.filter((item) => item.status === "approved"), [queue]);
  const pending = useMemo(() => queue.filter((item) => item.status === "pending"), [queue]);
  const approvedWithoutLink = approved.filter((item) => !isAcceptableVideoUrl(item.videoUrl)).length;

  function persist(items: ReviewItem[]) {
    setQueue(items);
    saveQueue(items);
  }

  function handleUnlock(event: React.FormEvent) {
    event.preventDefault();
    if (unlockReview(passphrase)) {
      setUnlocked(true);
      setGateError("");
      setPassphrase("");
      return;
    }
    setGateError("كلمة السر غلط.");
  }

  function handleLock() {
    lockReview();
    setUnlocked(false);
    setDraft(null);
    setCodeInput("");
  }

  function readCode() {
    setFormError("");
    setNotice("");
    const parsed = decodeSubmissionCode(codeInput);
    if (!parsed) {
      setDraft(null);
      setFormError("مقدرتش أقرا الكود. الصق الكود كامل، أو الرسالة كلها من واتساب، أو جرّب تنسخه تاني.");
      return;
    }
    setDraft(parsed);
    setVideoUrl("");
  }

  function addToQueueFromDraft() {
    if (!draft) return;
    setFormError("");
    if (!isAcceptableVideoUrl(videoUrl)) {
      setFormError("لازم لينك فيديو يبدأ بـ https:// — مثل لينك Google Drive أو أي لينك مباشر.");
      return;
    }
    const id = donatedEntryId(draft);
    const item: ReviewItem = {
      id,
      word: draft.word,
      dialect: draft.dialect,
      description: draft.description,
      donor: draft.donor,
      fileName: draft.fileName,
      videoUrl: videoUrl.trim(),
      code: codeInput.trim(),
      status: "pending",
      addedAt: new Date().toISOString(),
    };
    persist(addToQueue(queue, item));
    setDraft(null);
    setCodeInput("");
    setVideoUrl("");
    setNotice("اتضاف الطلب في القائمة، وحالته «قيد المراجعة» لحد ما توافق عليه.");
  }

  function decide(id: string, status: ReviewStatus) {
    persist(setItemStatus(queue, id, status));
    setNotice(status === "approved" ? "اتوافق على الإشارة. نزّل الداتا عشان ترفعها." : status === "rejected" ? "اترفضت الإشارة." : "رجعت لقيد المراجعة.");
  }

  async function downloadCatalog() {
    setExportError("");
    setNotice("");
    if (!approved.length) {
      setExportError("مفيش تبرعات موافق عليها. وافق على تبرع الأول.");
      return;
    }
    setExporting(true);
    try {
      const response = await fetch("/data/menasy-signs.json", { cache: "no-store" });
      if (!response.ok) throw new Error(`catalog ${response.status}`);
      const catalog = (await response.json()) as CatalogLike;
      const merged = mergeApprovedIntoCatalog(catalog, approvedEntries(queue));
      const blob = new Blob([JSON.stringify(merged)], { type: "application/json" });
      const url = URL.createObjectURL(blob);
      const link = document.createElement("a");
      link.href = url;
      link.download = "menasy-signs.json";
      document.body.appendChild(link);
      link.click();
      link.remove();
      window.setTimeout(() => URL.revokeObjectURL(url), 4000);
      setNotice(`الداتا نزلت وفيها ${merged.items.length} مدخل. ارفعها مكان data/menasy-signs.json في الموقع.`);
    } catch {
      setExportError("تعذّر تجهيز الداتا. اتأكد إن الصفحة مفتوحة من الموقع نفسه وإن الإنترنت شغال، وجرّب تاني.");
    } finally {
      setExporting(false);
    }
  }

  const header = <header className="site-header">
    <div className="header-inner">
      <a className="brand" href="/" aria-label="إشارة — الرئيسية"><span className="brand-mark"><img src="/ishara-mark.svg" alt="" /></span><span className="brand-copy"><strong>إشارة</strong><small>تقنية تساعد على التواصل</small></span></a>
      <nav className="main-nav" aria-label="التنقل الرئيسي"><a href="/">الرئيسية</a><a href="/dictionary">القاموس</a><a href="/donate">اتبرع بإشارة</a></nav>
      {unlocked ? <button className="button button-quiet" type="button" onClick={handleLock}><LogOut size={15} />اقفل الصفحة</button> : <a className="header-cta" href="/"><ArrowLeft size={16} />الرئيسية</a>}
    </div>
  </header>;

  const footer = <footer className="site-footer"><a className="footer-brand" href="/"><span className="brand-mark small"><img src="/ishara-mark.svg" alt="" /></span><strong>إشارة</strong></a><span>صفحة إدارة محلية؛ البيانات محفوظة في المتصفح ده بس.</span><span className="footer-credit">تطوير عبدالله رضا عبدالله</span></footer>;

  if (!unlocked) {
    return <div className="site-shell" dir="rtl">
      {header}
      <main className="subpage-main">
        <div className="subpage-intro">
          <span className="section-kicker">إدارة</span>
          <h1>مراجعة التبرعات</h1>
          <p>دي صفحة إدارة مش متاحة للزوار. الفيديوهات بتيجي على واتساب، والصفحة دي بتجمع الطلبات اللي توافق عليها في ملف الداتا.</p>
        </div>
        <section className="subpage-card review-gate">
          <span className="portal-icon"><Lock size={20} /></span>
          <h2>اكتب كلمة السر</h2>
          <p>كلمة السر بتحمي الصفحة من الزوار العابرين. الحماية الحقيقية بتحتاج سيرفر.</p>
          <form onSubmit={handleUnlock} className="claim-form">
            <label className="form-field" htmlFor="review-pass">كلمة السر
              <input id="review-pass" type="password" value={passphrase} onChange={(event) => setPassphrase(event.target.value)} autoComplete="current-password" />
            </label>
            <button className="button button-primary" type="submit"><Lock size={15} />افتح الصفحة</button>
          </form>
          {gateError && <div className="form-alert" role="alert"><AlertCircle size={15} /><span>{gateError}</span></div>}
        </section>
      </main>
      {footer}
    </div>;
  }

  return <div className="site-shell" dir="rtl">
    {header}

    <main className="subpage-main">
      <div className="subpage-intro">
        <span className="section-kicker">إدارة</span>
        <h1>مراجعة التبرعات</h1>
        <p>دي صفحة إدارة مش متاحة للزوار: الصق كود الإرسال اللي وصلك على واتساب مع الفيديو، حط لينك الفيديو بعد ما ترفعه، وبعد الموافقة نزّل ملف الداتا المحدّث.</p>
      </div>

      <section className="subpage-card contribution-form" aria-label="إضافة تبرع للمراجعة">
        <div className="form-section-heading">
          <span className="form-step">١</span>
          <div><h2>الصق كود الإرسال</h2><p>الكود بيوصل في آخر رسالة واتساب من المتبرع.</p></div>
        </div>
        <label className="form-field form-field-wide" htmlFor="review-code">كود الإرسال أو الرسالة كاملة
          <textarea id="review-code" value={codeInput} onChange={(event) => setCodeInput(event.target.value)} placeholder="الصق هنا…" />
        </label>
        <div className="capture-button-row review-code-actions">
          <button className="button button-secondary" type="button" onClick={readCode}><ScanText size={15} />اقرا الكود</button>
        </div>

        {draft && <div className="review-parsed">
          <div className="review-parsed-grid">
            <div><span>الكلمة</span><strong>{draft.word}</strong></div>
            <div><span>اللهجة</span><strong>{DIALECT_LABELS[draft.dialect].ar}</strong></div>
            <div><span>اسم الملف</span><strong dir="auto">{draft.fileName}</strong></div>
            <div><span>المتبرع</span><strong>{draft.donor || "بدون اسم"}</strong></div>
          </div>
          {draft.description && <p className="contributor-note">{draft.description}</p>}
          <label className="form-field form-field-wide" htmlFor="review-video">لينك الفيديو بعد ما ترفعه
            <input id="review-video" value={videoUrl} onChange={(event) => setVideoUrl(event.target.value)} placeholder="https://drive.google.com/file/d/… أو أي لينك مباشر" dir="ltr" inputMode="url" />
          </label>
          <div className="capture-button-row">
            <button className="button button-primary" type="button" onClick={addToQueueFromDraft}><CheckCircle2 size={15} />ضيفه للقائمة</button>
            <button className="button button-quiet" type="button" onClick={() => { setDraft(null); setVideoUrl(""); setFormError(""); }}><X size={15} />إلغاء</button>
          </div>
        </div>}

        {formError && <div className="form-alert" role="alert"><AlertCircle size={15} /><span>{formError}</span></div>}
        {notice && <div className="success-inline" role="status"><CheckCircle2 size={15} /><span>{notice}</span></div>}
      </section>

      <section className="review-workspace" aria-label="قائمة الطلبات">
        <div className="review-workspace-heading">
          <div>
            <span className="section-kicker">القائمة</span>
            <h2>{queue.length} طلب · {pending.length} قيد المراجعة · {approved.length} موافق عليها</h2>
          </div>
          <button className="button button-secondary" type="button" onClick={() => void downloadCatalog()} disabled={exporting || !approved.length}>
            {exporting ? <><LoaderCircle className="spinner" size={15} />بيتجهّز…</> : <><FileJson size={15} />نزّل الداتا المحدّثة</>}
          </button>
        </div>

        <div className="privacy-callout reviewer-privacy">
          <ShieldAlert size={17} />
          <div>
            <strong>قبل الرفع</strong>
            <p>الملف اللي بينزل اسمه menasy-signs.json وفيه نفس شكل الداتا القديمة. ارفعه مكان data/menasy-signs.json في الموقع، والقاموس هيقرا التبرعات الجديدة زي أي إشارة تانية.</p>
            {approvedWithoutLink > 0 && <p>تنبيه: {approvedWithoutLink} تبرع موافق عليه من غير لينك فيديو سليم، ومش هيتضاف للداتا.</p>}
          </div>
        </div>

        {exportError && <div className="form-alert" role="alert"><AlertCircle size={15} /><span>{exportError}</span></div>}

        {queue.length === 0
          ? <div className="subpage-card empty-review"><ScanText size={20} /><p>مفيش طلبات لسه. أول ما تلصق كود إرسال وتضيف لينك الفيديو، هيظهر هنا.</p></div>
          : <div className="review-list">
              {queue.map((item) => <article className="subpage-card review-item" key={item.id}>
                <div className="review-item-top">
                  <div>
                    <span className={`pending-badge${item.status === "approved" ? " approved-badge" : ""}${item.status === "rejected" ? " rejected-badge" : ""}`}>
                      <span />{STATUS_LABELS[item.status]}
                    </span>
                    <h3>{item.word}<span>{DIALECT_LABELS[item.dialect].ar}</span></h3>
                  </div>
                  <span className="category-chip" dir="auto">{item.fileName}</span>
                </div>
                <div className="review-meta">
                  <span>المتبرع: {item.donor || "بدون اسم"}</span>
                  <span>أضيف: {new Date(item.addedAt).toLocaleString("ar-EG")}</span>
                </div>
                {item.description && <p className="contributor-note">{item.description}</p>}
                <div className="review-video-actions">
                  <a className="button button-secondary" href={item.videoUrl} target="_blank" rel="noreferrer"><Link2 size={15} />افتح الفيديو</a>
                  {item.status !== "approved" && <button className="button button-primary" type="button" onClick={() => decide(item.id, "approved")}><CheckCircle2 size={15} />وافق</button>}
                  {item.status !== "rejected" && <button className="button button-danger" type="button" onClick={() => decide(item.id, "rejected")}><X size={15} />ارفض</button>}
                  {item.status !== "pending" && <button className="button button-quiet" type="button" onClick={() => decide(item.id, "pending")}><LoaderCircle size={15} />رجّعه للمراجعة</button>}
                </div>
              </article>)}
            </div>}
        {queue.some((item) => item.status === "rejected") && <button className="button button-quiet" type="button" onClick={() => persist(removeRejected(queue))}><Trash2 size={15} />امسح المرفوضة</button>}
      </section>

      <p className="donate-admin-link">الفيديوهات بتيجي على واتساب، والقائمة محفوظة في المتصفح ده بس. مسح بيانات المتصفح بيمسح القائمة.</p>
    </main>

    {footer}
  </div>;
}

export function reviewDraftOf(item: ReviewItem): DonationDraft {
  return draftFromItem(item);
}
