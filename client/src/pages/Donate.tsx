import { useEffect, useMemo, useRef, useState } from "react";
import {
  AlertCircle,
  ArrowLeft,
  Camera,
  CameraOff,
  CheckCircle2,
  ClipboardCopy,
  Download,
  LoaderCircle,
  MessageCircle,
  RotateCcw,
  Share2,
  ShieldCheck,
  Square,
  Video,
} from "lucide-react";
import { DIALECT_LABELS, type Dialect } from "@/lib/dialect";
import {
  buildDonationMessage,
  buildWhatsAppUrl,
  encodeSubmissionCode,
  fileExtensionForMime,
  pickRecorderMimeType,
  sanitizeFileName,
  COUNTDOWN_SECONDS,
  MAX_RECORDING_MS,
} from "@/lib/donation";

type CameraStatus = "idle" | "starting" | "live" | "error";
type Phase = "idle" | "countdown" | "recording" | "recorded";

function cameraErrorMessage(error: unknown): string {
  const name = error instanceof DOMException ? error.name : "";
  switch (name) {
    case "NotAllowedError":
    case "SecurityError":
      return "المتصفح رفض الوصول للكاميرا. اضغط على أيقونة القفل جنب عنوان الصفحة، اسمح بالكاميرا، وبعدها جرّب تاني.";
    case "NotFoundError":
    case "OverconstrainedError":
      return "مفيش كاميرا متاحة على الجهاز ده. جرّب من تليفون، أو من كمبيوتر فيه كاميرا.";
    case "NotReadableError":
      return "الكاميرا مشغولة بتطبيق تاني. اقفل التطبيقات اللي بتستخدم الكاميرا وجرّب تاني.";
    default:
      return "تعذّر تشغيل الكاميرا. جرّب تحديث الصفحة، أو افتحها من متصفح تاني.";
  }
}

function formatSeconds(value: number): string {
  return (value / 1000).toFixed(1);
}

export default function Donate() {
  const [word, setWord] = useState("");
  const [dialect, setDialect] = useState<Dialect>("egyptian");
  const [description, setDescription] = useState("");
  const [donor, setDonor] = useState("");

  const [cameraStatus, setCameraStatus] = useState<CameraStatus>("idle");
  const [cameraError, setCameraError] = useState("");
  const [phase, setPhase] = useState<Phase>("idle");
  const [countdown, setCountdown] = useState(COUNTDOWN_SECONDS);
  const [elapsed, setElapsed] = useState(0);
  const [recordedUrl, setRecordedUrl] = useState("");
  const [recordedSize, setRecordedSize] = useState(0);
  const [formError, setFormError] = useState("");
  const [notice, setNotice] = useState("");
  const [code, setCode] = useState("");
  const [canShareFiles, setCanShareFiles] = useState(false);

  const liveRef = useRef<HTMLVideoElement | null>(null);
  const streamRef = useRef<MediaStream | null>(null);
  const recorderRef = useRef<MediaRecorder | null>(null);
  const chunksRef = useRef<Blob[]>([]);
  const blobRef = useRef<Blob | null>(null);
  const startedAtRef = useRef(0);

  useEffect(() => {
    document.title = "إشارة | اتبرع بإشارة";
  }, []);

  useEffect(() => {
    setCanShareFiles(typeof navigator !== "undefined" && typeof navigator.canShare === "function");
  }, []);

  const extension = useMemo(() => fileExtensionForMime(blobRef.current?.type ?? "video/webm"), [recordedUrl]);
  const fileName = useMemo(() => sanitizeFileName(word, extension), [word, extension]);

  function stopStream() {
    streamRef.current?.getTracks().forEach((track) => track.stop());
    streamRef.current = null;
    if (liveRef.current) liveRef.current.srcObject = null;
  }

  useEffect(() => () => {
    stopStream();
    if (recordedUrl) URL.revokeObjectURL(recordedUrl);
  }, [recordedUrl]);

  async function startCamera() {
    setCameraError("");
    setFormError("");
    if (typeof window !== "undefined" && !window.isSecureContext) {
      setCameraStatus("error");
      setCameraError("الكاميرا مش هتشتغل من ملف مفتوح على الجهاز. افتح الموقع من لينك https أو من localhost.");
      return;
    }
    if (!navigator.mediaDevices?.getUserMedia) {
      setCameraStatus("error");
      setCameraError("المتصفح ده مش بيدعم الكاميرا. جرّب Chrome أو Safari أو Firefox بآخر إصدار.");
      return;
    }
    if (typeof MediaRecorder === "undefined") {
      setCameraStatus("error");
      setCameraError("المتصفح ده مش بيدعم تسجيل الفيديو. جرّب Chrome أو Safari بآخر إصدار.");
      return;
    }
    setCameraStatus("starting");
    try {
      const stream = await navigator.mediaDevices.getUserMedia({
        video: { facingMode: "user", width: { ideal: 1280 }, height: { ideal: 720 } },
        audio: false,
      });
      streamRef.current = stream;
      setCameraStatus("live");
      setPhase("idle");
      if (liveRef.current) {
        liveRef.current.srcObject = stream;
        await liveRef.current.play().catch(() => undefined);
      }
    } catch (error) {
      setCameraStatus("error");
      setCameraError(cameraErrorMessage(error));
    }
  }

  function stopCamera() {
    stopStream();
    setCameraStatus("idle");
    setPhase("idle");
  }

  function startCountdown() {
    if (!streamRef.current) {
      setCameraError("شغّل الكاميرا الأول.");
      return;
    }
    setFormError("");
    setNotice("");
    setCountdown(COUNTDOWN_SECONDS);
    setPhase("countdown");
  }

  useEffect(() => {
    if (phase !== "countdown") return undefined;
    if (countdown <= 0) {
      beginRecording();
      return undefined;
    }
    const timer = window.setTimeout(() => setCountdown((value) => value - 1), 1000);
    return () => window.clearTimeout(timer);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [phase, countdown]);

  useEffect(() => {
    if (phase !== "recording") return undefined;
    const timer = window.setInterval(() => {
      const value = performance.now() - startedAtRef.current;
      setElapsed(Math.min(value, MAX_RECORDING_MS));
      if (value >= MAX_RECORDING_MS) stopRecording();
    }, 100);
    return () => window.clearInterval(timer);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [phase]);

  function beginRecording() {
    const stream = streamRef.current;
    if (!stream) {
      setPhase("idle");
      setCameraError("الكاميرا اتقفلت. شغّلها تاني.");
      return;
    }
    const supported = pickRecorderMimeType((type) => {
      try {
        return MediaRecorder.isTypeSupported(type);
      } catch {
        return false;
      }
    });
    let recorder: MediaRecorder;
    try {
      recorder = supported ? new MediaRecorder(stream, { mimeType: supported }) : new MediaRecorder(stream);
    } catch {
      setPhase("idle");
      setCameraError("تعذّر بدء التسجيل على المتصفح ده. جرّب متصفح تاني.");
      return;
    }
    chunksRef.current = [];
    recorder.ondataavailable = (event) => {
      if (event.data.size > 0) chunksRef.current.push(event.data);
    };
    recorder.onstop = () => {
      const type = recorder.mimeType || supported || "video/webm";
      const blob = new Blob(chunksRef.current, { type });
      chunksRef.current = [];
      if (!blob.size) {
        setPhase("idle");
        setCameraError("التسجيل طلع فاضي. جرّب تاني.");
        return;
      }
      if (recordedUrl) URL.revokeObjectURL(recordedUrl);
      blobRef.current = blob;
      setRecordedSize(blob.size);
      setRecordedUrl(URL.createObjectURL(blob));
      setPhase("recorded");
      setElapsed(0);
      stopStream();
      setCameraStatus("idle");
      setNotice("تم التسجيل. راجع الفيديو، ولو محتاج تعيده اضغط «إعادة تصوير».");
    };
    recorderRef.current = recorder;
    recorder.start();
    startedAtRef.current = performance.now();
    setElapsed(0);
    setNotice("");
    setPhase("recording");
  }

  function stopRecording() {
    const recorder = recorderRef.current;
    if (recorder && recorder.state !== "inactive") recorder.stop();
  }

  function resetRecording() {
    if (recordedUrl) URL.revokeObjectURL(recordedUrl);
    setRecordedUrl("");
    setRecordedSize(0);
    blobRef.current = null;
    setPhase("idle");
    setElapsed(0);
    setCode("");
    setNotice("");
    setFormError("");
    void startCamera();
  }

  function draftForSend() {
    return { word, dialect, description, donor, fileName };
  }

  async function copyText(value: string): Promise<boolean> {
    try {
      await navigator.clipboard.writeText(value);
      return true;
    } catch {
      return false;
    }
  }

  async function sendToAbdullah() {
    setFormError("");
    setNotice("");
    if (!word.trim()) {
      setFormError("اكتب الكلمة أو العبارة الأول، عشان الإشارة تتحفظ باسمها.");
      return;
    }
    if (!recordedUrl || !blobRef.current) {
      setFormError("سجّل الإشارة الأول، وبعدها ابعت.");
      return;
    }
    const draft = draftForSend();
    const submissionCode = encodeSubmissionCode(draft);
    setCode(submissionCode);
    const message = buildDonationMessage(draft, submissionCode);
    const copied = await copyText(submissionCode);
    setNotice(
      copied
        ? "فتحنا واتساب برسالة فيها الكلمة والكود. الكود اتنسخ كمان، والفيديو نزّله وابعته في نفس المحادثة."
        : "فتحنا واتساب برسالة فيها الكلمة والكود. انسخ الكود من تحت وابعته مع الفيديو.",
    );
    window.open(buildWhatsAppUrl(message), "_blank", "noopener,noreferrer");
  }

  function downloadRecording() {
    if (!recordedUrl) return;
    const link = document.createElement("a");
    link.href = recordedUrl;
    link.download = fileName;
    document.body.appendChild(link);
    link.click();
    link.remove();
    setNotice(`الفيديو نزل باسم «${fileName}» — ابعته في محادثة عبدالله على واتساب.`);
  }

  async function shareRecording() {
    const blob = blobRef.current;
    if (!blob) return;
    const file = new File([blob], fileName, { type: blob.type || "video/webm" });
    const draft = draftForSend();
    const submissionCode = encodeSubmissionCode(draft);
    const message = buildDonationMessage(draft, submissionCode);
    try {
      if (typeof navigator.canShare === "function" && navigator.canShare({ files: [file] })) {
        await navigator.share({ files: [file], title: "تبرع بإشارة", text: message });
        setNotice("الفيديو اتبعت من نافذة المشاركة. اختار واتساب وبعت المحادثة لعبدالله.");
        return;
      }
    } catch (error) {
      if (error instanceof DOMException && error.name === "AbortError") return;
    }
    setFormError("المشاركة المباشرة مش متاحة على المتصفح ده. نزّل الفيديو وابعته بنفسك.");
  }

  async function copyCode() {
    if (!code) {
      setFormError("اكتب الكلمة وسجّل الإشارة، وبعدها اضغط «ابعتها لعبدالله» عشان يتولّد الكود.");
      return;
    }
    const copied = await copyText(code);
    setNotice(copied ? "الكود اتنسخ." : "النسخ مش متاح على المتصفح ده — انسخ الكود من الصندوق تحت.");
  }

  const progress = Math.min(100, (elapsed / MAX_RECORDING_MS) * 100);
  const recording = phase === "recording";
  const busy = phase === "countdown" || recording;

  return <div className="site-shell" dir="rtl">
    <header className="site-header">
      <div className="header-inner">
        <a className="brand" href="/" aria-label="إشارة — الرئيسية"><span className="brand-mark"><img src="/ishara-mark.svg" alt="" /></span><span className="brand-copy"><strong>إشارة</strong><small>تقنية تساعد على التواصل</small></span></a>
        <nav className="main-nav" aria-label="التنقل الرئيسي"><a href="/">الرئيسية</a><a href="/speech">ترجمة الكلام</a><a href="/alphabet">الحروف</a><a href="/dictionary">القاموس</a></nav>
        <a className="header-cta" href="/dictionary"><ArrowLeft size={16} />القاموس</a>
      </div>
    </header>

    <main className="subpage-main">
      <div className="subpage-intro">
        <span className="section-kicker">مساهمة المجتمع</span>
        <h1>اتبرع بإشارة</h1>
        <p>عندك إشارة تعرفها ومش موجودة في الفهرس؟ اكتب الكلمة، سجّل إشارتها من كاميرتك في ٥ ثواني، وابعتها لعبدالله على واتساب. هو يراجعها، وبعد موافقته تنضم لفهرس الموقع.</p>
      </div>

      <section className="subpage-card contribution-form" aria-label="استمارة التبرع بإشارة">
        <div className="form-section-heading">
          <span className="form-step">١</span>
          <div><h2>بيانات الإشارة</h2><p>الكلمة واللهجة اللي الإشارة بتتستخدم فيها.</p></div>
        </div>

        <div className="contribution-fields">
          <label className="form-field form-field-wide" htmlFor="donate-word">الكلمة أو العبارة
            <input id="donate-word" value={word} onChange={(event) => { setWord(event.target.value); setCode(""); }} placeholder="مثال: ماء زمزم" autoComplete="off" maxLength={60} />
          </label>
          <label className="form-field" htmlFor="donate-dialect">اللهجة
            <select id="donate-dialect" value={dialect} onChange={(event) => { setDialect(event.target.value as Dialect); setCode(""); }}>
              {(Object.keys(DIALECT_LABELS) as Dialect[]).map((key) => <option key={key} value={key}>{DIALECT_LABELS[key].ar}</option>)}
            </select>
          </label>
          <label className="form-field" htmlFor="donate-donor">اسم المتبرع (اختياري)
            <input id="donate-donor" value={donor} onChange={(event) => { setDonor(event.target.value); setCode(""); }} placeholder="اسمك زي ما تحب يظهر" autoComplete="name" maxLength={60} />
          </label>
          <label className="form-field form-field-wide" htmlFor="donate-description">وصف الإشارة (اختياري)
            <textarea id="donate-description" value={description} onChange={(event) => { setDescription(event.target.value); setCode(""); }} placeholder="لو تحب توضّح حركة اليد أو معنى الإشارة" maxLength={300} />
          </label>
        </div>

        <div className="form-section-heading recording-heading">
          <span className="form-step">٢</span>
          <div><h2>سجّل الإشارة</h2><p>٣ ثواني استعداد، وبعدها تسجيل لحد ٥ ثواني. فيديو بس من غير صوت.</p></div>
        </div>

        <div className="capture-layout">
          <div className={`capture-frame${recording ? " is-recording" : ""}`}>
            {recordedUrl
              ? <video className="capture-video" src={recordedUrl} controls playsInline preload="metadata" aria-label="الفيديو المسجّل" />
              : cameraStatus === "live" || cameraStatus === "starting"
                ? <video ref={liveRef} className="capture-video capture-live" autoPlay muted playsInline aria-label="معاينة الكاميرا" />
                : <div className="capture-placeholder">
                    <span><Video size={26} /></span>
                    <strong>الكاميرا متوقفة</strong>
                    <small>اضغط «شغّل الكاميرا» واسمح بالوصول لما المتصفح يسأل. التسجيل بيحصل على جهازك.</small>
                  </div>}
            {cameraStatus === "live" && phase === "idle" && !recordedUrl && <span className="capture-ready"><CheckCircle2 size={13} />الكاميرا شغالة</span>}
            {phase === "countdown" && <div className="capture-countdown" aria-live="assertive">{countdown > 0 ? countdown : "سجّل"}</div>}
            {recording && <div className="capture-timer"><span />{formatSeconds(elapsed)} / ٥ ث</div>}
          </div>

          <div className="capture-controls">
            <div className="capture-privacy"><ShieldCheck size={16} /><span>الفيديو مش بيتخزن على الموقع ولا بيترفع لأي سيرفر. بيفضل على جهازك لحد ما تبعته بنفسك على واتساب.</span></div>

            <div className="capture-button-row">
              {cameraStatus !== "live" && !recordedUrl && <button className="button button-primary" type="button" onClick={() => void startCamera()} disabled={cameraStatus === "starting"}>
                {cameraStatus === "starting" ? <><LoaderCircle className="spinner" size={16} />بنفتح الكاميرا…</> : <><Camera size={16} />شغّل الكاميرا</>}
              </button>}
              {cameraStatus === "live" && !recordedUrl && phase === "idle" && <button className="button button-primary" type="button" onClick={startCountdown}><Video size={16} />سجّل الإشارة</button>}
              {phase === "countdown" && <button className="button button-primary" type="button" disabled><LoaderCircle className="spinner" size={16} />استعد… {countdown > 0 ? countdown : 1}</button>}
              {recording && <button className="button button-danger" type="button" onClick={stopRecording}><Square size={15} />أوقف التسجيل</button>}
              {recordedUrl && <button className="button button-secondary" type="button" onClick={resetRecording}><RotateCcw size={15} />إعادة تصوير</button>}
              {cameraStatus === "live" && <button className="button button-quiet" type="button" onClick={stopCamera} disabled={busy}><CameraOff size={15} />إيقاف الكاميرا</button>}
            </div>

            {(recording || phase === "countdown") && <div className={`record-progress${elapsed > MAX_RECORDING_MS * 0.8 ? " is-danger" : ""}`} role="progressbar" aria-valuemin={0} aria-valuemax={5} aria-valuenow={Number(formatSeconds(elapsed))}>
              <span style={{ width: `${recording ? progress : 100}%` }} />
            </div>}
            {recordedSize > 0 && <span className="file-size-note">حجم الفيديو: {(recordedSize / 1024 / 1024).toFixed(2)} ميجا · اسم الملف: {fileName}</span>}
          </div>
        </div>

        {cameraError && <div className="form-alert" role="alert"><AlertCircle size={15} /><span>{cameraError}</span></div>}

        <div className="form-section-heading recording-heading">
          <span className="form-step">٣</span>
          <div><h2>ابعتها لعبدالله</h2><p>واتساب هيتفتح برسالة فيها الكلمة واللهجة والكود. الفيديو ابعته في نفس المحادثة.</p></div>
        </div>

        <div className="donate-send">
          <div className="donate-actions">
            <button className="button button-primary" type="button" onClick={() => void sendToAbdullah()} disabled={!recordedUrl || busy}><MessageCircle size={16} />ابعتها لعبدالله</button>
            <button className="button button-secondary" type="button" onClick={downloadRecording} disabled={!recordedUrl || busy}><Download size={16} />نزّل الفيديو</button>
            {canShareFiles && <button className="button button-secondary" type="button" onClick={() => void shareRecording()} disabled={!recordedUrl || busy}><Share2 size={16} />شارك الفيديو</button>}
            <button className="button button-quiet" type="button" onClick={() => void copyCode()}><ClipboardCopy size={15} />انسخ كود الإرسال</button>
          </div>

          {code && <div className="donate-code" aria-live="polite"><span className="section-kicker">كود الإرسال</span><code>{code}</code></div>}
          {notice && <div className="success-inline" role="status"><CheckCircle2 size={15} /><span>{notice}</span></div>}
          {formError && <div className="form-alert" role="alert"><AlertCircle size={15} /><span>{formError}</span></div>}

          <div className="privacy-callout">
            <ShieldCheck size={17} />
            <div>
              <strong>قبل ما تبعت</strong>
              <p>الفيديو مش بيتخزن على الموقع، وبيتبعت لعبدالله على واتساب عشان يراجعه. الإشارة مش بتظهر في الفهرس غير بعد موافقته. بإرسالك بتوافق إن الإشارة تتنشر في الموقع بعد المراجعة.</p>
            </div>
          </div>
        </div>
      </section>

      <p className="donate-admin-link">عندك كود إرسال وعايز تراجعه؟ صفحة <a href="/review">مراجعة التبرعات</a> للإدارة فقط.</p>
    </main>

    <footer className="site-footer"><a className="footer-brand" href="/"><span className="brand-mark small"><img src="/ishara-mark.svg" alt="" /></span><strong>إشارة</strong></a><span>تبرعات الإشارات بتراجع قبل النشر.</span><span className="footer-credit">تطوير عبدالله رضا عبدالله</span></footer>
  </div>;
}
