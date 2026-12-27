import { useCallback, useEffect, useRef, useState } from "react";
import { DrawingUtils, FilesetResolver, HandLandmarker, type NormalizedLandmark } from "@mediapipe/tasks-vision";
import * as tf from "@tensorflow/tfjs";
import { AlertCircle, Camera, CheckCircle2, CircleStop, LoaderCircle, ShieldCheck, Volume2, VolumeX } from "lucide-react";
import labelsJson from "@/data/ishara-arabic31.json";
import {
  acceptStableLetter,
  commitIdleWord,
  commitWord,
  createAlphabetComposerState,
  deleteLastLetter,
  HAND_ABSENCE_RESET_MS,
  markHandAbsent,
  markHandPresent,
  observeStableLetter,
  releasePendingLetter,
  WORD_IDLE_COMMIT_MS,
  type AlphabetComposerState,
} from "@/lib/alphabetComposer";
import { ANALYSIS_MIN_INTERVAL_MS, analysisIntervalMs, CAPTURE_STEPS, nextCaptureStep } from "@/lib/cameraLoad";
import {
  DEFAULT_STABILITY_CONFIG,
  evaluateStability,
  HandSmoother,
  handSpan,
  normalizeHand,
  orderLabelsByClasses,
  pushPrediction,
  readTopScores,
  stabilityConfigFor,
  type AlphabetLabel,
  type FramePrediction,
  type StabilitySnapshot,
} from "@/lib/signModel";

type Runtime = { model: tf.LayersModel; detector: HandLandmarker; labels: AlphabetLabel[] };

/**
 * Rolling cost of one letter analysis, readable from the console as `window.isharaPerf`.
 * `delegate` shows whether the landmarker fell back to CPU, which is the usual cause of
 * a page that feels slow on a phone.
 */
const perfStats = { page: "letters", analyses: 0, lastMs: 0, avgMs: 0, delegate: "", backend: "", captureStep: 0 };
type PerfWindow = { isharaPerf?: typeof perfStats; isharaPerfLetters?: typeof perfStats };
// The page-scoped key is set at import time; the shared `isharaPerf` key is claimed on mount
// (see the effect below) because the word page imports its own counter and would overwrite this one.
if (typeof window !== "undefined") (window as unknown as PerfWindow).isharaPerfLetters = perfStats;
/** Letter names for the UI. The order that matters comes from the model's classes.json. */
const labels = labelsJson as AlphabetLabel[];
const MODEL_PATH = "/models/ishara-arabic31/model.json";
const CLASSES_PATH = "/models/ishara-arabic31/classes.json";
const VISION_WASM = "/mediapipe/wasm";
const AUTO_SPEAK_KEY = "ishara:auto-speak";
/**
 * Landmark + classifier cadence. The camera runs faster than the analysis, and the
 * analysis never exceeds ~14 fps (`ANALYSIS_MIN_INTERVAL_MS`); a slow frame pushes
 * the next one further out instead of queueing work.
 */
const PROCESS_INTERVAL_MS = ANALYSIS_MIN_INTERVAL_MS;
/** Frames between two capture-resolution decisions. */
const CAPTURE_SAMPLE_FRAMES = 40;
/** Stop after this many detector/classifier failures in a row instead of retrying forever. */
const MAX_CONSECUTIVE_FAILURES = 8;
/** A hand smaller than this (normalized frame units) has landmarks too coarse to classify. */
const MIN_HAND_SPAN = 0.14;
const STABILITY = DEFAULT_STABILITY_CONFIG;

const ARABIC_DIGITS = ["٠", "١", "٢", "٣", "٤", "٥", "٦", "٧", "٨", "٩"];

function arabicNumber(value: number): string {
  return String(Math.round(value)).replace(/\d/g, (digit) => ARABIC_DIGITS[Number(digit)] ?? digit);
}

/**
 * The class order the exported model actually emits. Read from the artifact
 * itself so the label table can never drift from the weights.
 */
async function fetchModelClasses(): Promise<string[]> {
  const response = await fetch(CLASSES_PATH, { cache: "no-cache" });
  if (!response.ok) throw new Error(`classes.json responded ${response.status}`);
  const payload: unknown = await response.json();
  if (!Array.isArray(payload) || payload.length === 0 || payload.some((item) => typeof item !== "string")) {
    throw new Error("classes.json is not a list of labels");
  }
  return payload as string[];
}

function readAutoSpeakPreference(): boolean {
  try {
    return localStorage.getItem(AUTO_SPEAK_KEY) !== "false";
  } catch {
    return true;
  }
}

function readableCameraError(error: unknown): string {
  const name = error instanceof DOMException ? error.name : "";
  if (name === "NotAllowedError" || name === "SecurityError") return "لم يُسمح بالوصول إلى الكاميرا. فعّل الإذن من إعدادات المتصفح.";
  if (name === "NotFoundError" || name === "DevicesNotFoundError") return "لم نعثر على كاميرا في هذا الجهاز.";
  if (name === "NotReadableError" || name === "TrackStartError") return "الكاميرا مشغولة أو تعذّر تشغيلها.";
  if (!window.isSecureContext || !navigator.mediaDevices?.getUserMedia) return "يلزم متصفح حديث واتصال آمن لاستخدام الكاميرا.";
  return "تعذّر تحميل نموذج الأبجدية أو تشغيل الكاميرا. تحقّق من الاتصال ثم حاول مرة أخرى.";
}

function describeSnapshot(snapshot: StabilitySnapshot, label: AlphabetLabel | null): string {
  switch (snapshot.status) {
    case "collecting":
      return "جارٍ قراءة اليد… اجعل كفّك كاملة داخل الإطار.";
    case "low-confidence":
      return "الإشارة غير واضحة أو غير مدعومة، فلن يُسجَّل حرف بثقة منخفضة. عدّل الوضعية أو الإضاءة.";
    case "unstable":
      return "الإشارة تتغيّر… ثبّت وضعية واحدة للحرف.";
    case "holding":
      return label
        ? `ثبّت «${label.name}»… ${arabicNumber(snapshot.progress * 100)}٪`
        : "ثبّت الحرف لحظة…";
    case "stable":
      return label ? `أُضيف حرف «${label.ar}».` : "ثبّت الحرف لحظة…";
    default:
      return "جارٍ قراءة اليد…";
  }
}

export default function AlphabetRecognizer() {
  const videoRef = useRef<HTMLVideoElement>(null);
  const overlayRef = useRef<HTMLCanvasElement>(null);
  const streamRef = useRef<MediaStream | null>(null);
  const runtimeRef = useRef<Runtime | null>(null);
  const runtimePromiseRef = useRef<Promise<Runtime> | null>(null);
  const drawingUtilsRef = useRef<DrawingUtils | null>(null);
  const detectFrameRef = useRef<() => void>(() => {});
  const animationRef = useRef<number>(0);
  const handDetectedRef = useRef(false);
  const lastVideoTimeRef = useRef(-1);
  const lastProcessAtRef = useRef(0);
  const frameCostRef = useRef(0);
  const failureCountRef = useRef(0);
  const inFlightRef = useRef(false);
  const candidateIdRef = useRef<string | null>(null);
  const holdProgressRef = useRef(0);
  const captureStepRef = useRef(0);
  const captureCostRef = useRef(0);
  const captureSamplesRef = useRef(0);
  const startRequestRef = useRef(0);
  const framesRef = useRef<FramePrediction[]>([]);
  const smootherRef = useRef<HandSmoother>(new HandSmoother());
  const composerRef = useRef<AlphabetComposerState>(createAlphabetComposerState());
  const statusRef = useRef("سيُحمّل النموذج عند تشغيل الكاميرا.");
  const mountedRef = useRef(false);
  const autoSpeakRef = useRef(true);
  const [composer, setComposer] = useState<AlphabetComposerState>(createAlphabetComposerState);
  const [cameraOn, setCameraOn] = useState(false);
  const [starting, setStarting] = useState(false);
  const [handDetected, setHandDetected] = useState(false);
  const [latestLetter, setLatestLetter] = useState<AlphabetLabel | null>(null);
  const [candidateId, setCandidateId] = useState<string | null>(null);
  const [holdProgress, setHoldProgress] = useState(0);
  const [status, setStatus] = useState("سيُحمّل النموذج عند تشغيل الكاميرا.");
  const [error, setError] = useState("");
  const [modelReady, setModelReady] = useState(false);
  const [speaking, setSpeaking] = useState(false);
  const [autoSpeak, setAutoSpeak] = useState(readAutoSpeakPreference);
  const [idleProgress, setIdleProgress] = useState(0);
  const [classLabels, setClassLabels] = useState<AlphabetLabel[]>(labels);

  const publishStatus = useCallback((text: string) => {
    if (statusRef.current === text) return;
    statusRef.current = text;
    setStatus(text);
  }, []);

  useEffect(() => {
    autoSpeakRef.current = autoSpeak;
    try {
      localStorage.setItem(AUTO_SPEAK_KEY, String(autoSpeak));
    } catch {
      // Keep the in-memory preference if browser storage is unavailable.
    }
  }, [autoSpeak]);

  useEffect(() => {
    const perfWindow = window as unknown as PerfWindow;
    perfWindow.isharaPerf = perfStats;
    return () => {
      if (perfWindow.isharaPerf === perfStats) delete perfWindow.isharaPerf;
    };
  }, []);

  const speakText = useCallback((text: string) => {
    if (!text || !("speechSynthesis" in window)) return;
    window.speechSynthesis.cancel();
    const utterance = new SpeechSynthesisUtterance(text);
    utterance.lang = "ar-EG";
    utterance.rate = 0.92;
    utterance.onstart = () => setSpeaking(true);
    utterance.onend = () => setSpeaking(false);
    utterance.onerror = () => setSpeaking(false);
    window.speechSynthesis.speak(utterance);
  }, []);

  const ensureRuntime = useCallback(() => {
    if (!runtimePromiseRef.current) {
      runtimePromiseRef.current = (async () => {
        await tf.ready();
        const [vision, model, classNames] = await Promise.all([
          FilesetResolver.forVisionTasks(VISION_WASM),
          tf.loadLayersModel(MODEL_PATH),
          fetchModelClasses(),
        ]);
        const orderedLabels = orderLabelsByClasses(classNames, labels);
        if (!orderedLabels) {
          model.dispose();
          throw new Error("classes.json does not match the alphabet labels");
        }
        // Compile the graph once, before the camera starts, so the first analysed frame
        // does not carry shader compilation and weight upload.
        const warmInput = tf.zeros([1, 63]);
        const warmOutput = model.predict(warmInput) as tf.Tensor;
        await warmOutput.data();
        tf.dispose([warmInput, warmOutput]);
        perfStats.backend = tf.getBackend();
        const createDetector = (delegate: "GPU" | "CPU") => HandLandmarker.createFromOptions(vision, {
          baseOptions: { modelAssetPath: "/models/hand_landmarker.task", delegate },
          runningMode: "VIDEO",
          numHands: 1,
          minHandDetectionConfidence: 0.45,
          minHandPresenceConfidence: 0.45,
          minTrackingConfidence: 0.5,
        });
        try {
          const detector = await createDetector("GPU");
          perfStats.delegate = "GPU";
          return { model, detector, labels: orderedLabels };
        } catch (gpuError) {
          try {
            const detector = await createDetector("CPU");
            perfStats.delegate = "CPU";
            return { model, detector, labels: orderedLabels };
          } catch (cpuError) {
            model.dispose();
            throw cpuError ?? gpuError;
          }
        }
      })().then((runtime) => {
        runtimeRef.current = runtime;
        setClassLabels(runtime.labels);
        setModelReady(true);
        return runtime;
      }).catch((cause: unknown) => {
        runtimePromiseRef.current = null;
        throw cause;
      });
    }
    return runtimePromiseRef.current;
  }, []);

  const publishComposer = useCallback((next: AlphabetComposerState) => {
    composerRef.current = next;
    setComposer(next);
  }, []);

  /** Only touch React state when the value really changed; the loop runs many times a second. */
  const publishCandidate = useCallback((next: string | null) => {
    if (candidateIdRef.current === next) return;
    candidateIdRef.current = next;
    setCandidateId(next);
  }, []);

  const publishHold = useCallback((next: number) => {
    const quantized = Math.round(next * 10) / 10;
    if (holdProgressRef.current === quantized) return;
    holdProgressRef.current = quantized;
    setHoldProgress(quantized);
  }, []);

  /**
   * Step the capture resolution down when analysis keeps missing the frame budget.
   * `applyConstraints` renegotiates the live track, so the preview never restarts.
   */
  const adaptCaptureResolution = useCallback((costMs: number) => {
    captureCostRef.current += costMs;
    captureSamplesRef.current += 1;
    if (captureSamplesRef.current < CAPTURE_SAMPLE_FRAMES) return;
    const average = captureCostRef.current / captureSamplesRef.current;
    captureCostRef.current = 0;
    captureSamplesRef.current = 0;
    const next = nextCaptureStep(captureStepRef.current, average);
    if (next === captureStepRef.current) return;
    captureStepRef.current = next;
    const step = CAPTURE_STEPS[next];
    const track = streamRef.current?.getVideoTracks()[0];
    if (!step || !track) return;
    void track.applyConstraints({ width: { ideal: step.width }, height: { ideal: step.height } }).catch(() => undefined);
  }, []);

  useEffect(() => {
    if (!composer.currentWord || composer.lastAcceptedAt === null) {
      setIdleProgress(0);
      return;
    }
    const scheduledAt = composer.lastAcceptedAt;
    const updateProgress = () => {
      const elapsed = performance.now() - scheduledAt;
      setIdleProgress(Math.max(0, Math.min(1, elapsed / WORD_IDLE_COMMIT_MS)));
    };
    updateProgress();
    const progressInterval = window.setInterval(updateProgress, 120);
    const commitTimer = window.setTimeout(() => {
      const current = composerRef.current;
      const committed = commitIdleWord(current, performance.now());
      if (committed === current) return;
      publishComposer(committed);
      setIdleProgress(0);
      const word = committed.words.at(-1) ?? "";
      publishStatus(`اكتملت الكلمة: ${word}`);
      if (autoSpeakRef.current) speakText(word);
    }, Math.max(0, WORD_IDLE_COMMIT_MS - (performance.now() - scheduledAt)));
    return () => {
      window.clearInterval(progressInterval);
      window.clearTimeout(commitTimer);
    };
  }, [composer.currentWord, composer.lastAcceptedAt, publishComposer, publishStatus, speakText]);

  const setHandState = useCallback((detected: boolean) => {
    if (handDetectedRef.current === detected) return;
    handDetectedRef.current = detected;
    setHandDetected(detected);
  }, []);

  const drawOverlay = useCallback((video: HTMLVideoElement, hand: NormalizedLandmark[] | null) => {
    const overlay = overlayRef.current;
    if (!overlay || video.videoWidth === 0 || video.videoHeight === 0) return;
    if (overlay.width !== video.videoWidth || overlay.height !== video.videoHeight) {
      overlay.width = video.videoWidth;
      overlay.height = video.videoHeight;
      drawingUtilsRef.current = null;
    }
    const context = overlay.getContext("2d");
    if (!context) return;
    drawingUtilsRef.current ??= new DrawingUtils(context);
    context.clearRect(0, 0, overlay.width, overlay.height);
    if (!hand) return;
    drawingUtilsRef.current.drawConnectors(hand, HandLandmarker.HAND_CONNECTIONS, { color: "#53e2ba", lineWidth: 4 });
    drawingUtilsRef.current.drawLandmarks(hand, { color: "#ffffff", fillColor: "#087f78", lineWidth: 2, radius: 3 });
  }, []);

  const handleNoHand = useCallback((now: number) => {
    framesRef.current = [];
    smootherRef.current.reset();
    setHandState(false);
    publishCandidate(null);
    publishHold(0);
    const absent = markHandAbsent(composerRef.current, now);
    const absentLong = absent.handAbsentSince !== null && now - absent.handAbsentSince >= HAND_ABSENCE_RESET_MS;
    const released = absentLong ? releasePendingLetter(absent) : absent;
    const observed = observeStableLetter(released, null, now);
    if (observed !== composerRef.current) publishComposer(observed);
    publishStatus(composerRef.current.currentWord
      ? "افصل بين الكلمات بإخفاء اليد لحظةً أو بمفتاح المسافة."
      : "لم تُكتشف اليد. أظهر كفًا واحدة كاملة داخل الإطار.");
  }, [publishCandidate, publishComposer, publishHold, publishStatus, setHandState]);

  const processFrame = useCallback(async (video: HTMLVideoElement, runtime: Runtime, now: number) => {
    const result = runtime.detector.detectForVideo(video, now);
    const hand = result.landmarks[0] ?? null;

    if (!hand) {
      drawOverlay(video, null);
      handleNoHand(now);
      return;
    }

    setHandState(true);
    const present = markHandPresent(composerRef.current);
    if (present !== composerRef.current) publishComposer(present);

    if (handSpan(hand) < MIN_HAND_SPAN) {
      drawOverlay(video, hand);
      framesRef.current = [];
      publishCandidate(null);
      publishHold(0);
      publishStatus("قرّب يدك من الكاميرا حتى تمتلئ الإشارة داخل الإطار.");
      return;
    }

    const smoothed = smootherRef.current.filter(hand, now);
    drawOverlay(video, smoothed.map((point, index) => ({ ...point, visibility: hand[index]?.visibility ?? 1 })));

    const features = normalizeHand(smoothed);
    if (!features) {
      framesRef.current = [];
      publishStatus("تعذّرت قراءة نقاط اليد. ثبّت الكفّ داخل الإطار.");
      return;
    }

    let scores: number[] = [];
    // One flat buffer into the model and a flat typed array out: no nested JS arrays
    // built per analysed frame.
    const input = tf.tensor2d(Float32Array.from(features), [1, 63]);
    try {
      const output = runtime.model.predict(input) as tf.Tensor;
      try {
        // `data()` yields to the event loop like `array()` but without the array copies.
        scores = Array.from(await output.data());
      } finally {
        output.dispose();
      }
    } finally {
      input.dispose();
    }
    if (!mountedRef.current) return;

    const top = readTopScores(scores);
    if (!top) {
      framesRef.current = [];
      publishStatus("لم يُنتج النموذج نتيجة صالحة؛ أعد المحاولة.");
      return;
    }

    const stability = stabilityConfigFor(frameCostRef.current, STABILITY);
    framesRef.current = pushPrediction(framesRef.current, { ...top, at: now }, stability.windowMs);
    const snapshot = evaluateStability(framesRef.current, now, stability);
    const label = snapshot.index !== null ? runtime.labels[snapshot.index] ?? null : null;

    const observed = observeStableLetter(composerRef.current, label?.ar ?? null, now);
    if (observed !== composerRef.current) publishComposer(observed);

    publishCandidate(snapshot.status === "holding" || snapshot.status === "stable" ? label?.id ?? null : null);
    publishHold(snapshot.progress);

    if (snapshot.status !== "stable" || !label) {
      publishStatus(describeSnapshot(snapshot, label));
      return;
    }

    const update = acceptStableLetter(composerRef.current, label.ar, now);
    if (update.state !== composerRef.current) publishComposer(update.state);
    if (!update.accepted) {
      publishStatus(`«${label.ar}» مسجّل بالفعل. غيّر الوضعية أو أخفِ يدك لحظةً لتكراره.`);
      return;
    }

    setLatestLetter(label);
    publishHold(1);
    publishStatus(`أُضيف حرف «${label.ar}» (${label.name}) · ثقة ${arabicNumber(snapshot.confidence * 100)}٪`);
    if (update.committed) {
      publishStatus(`اكتملت الكلمة: ${update.committed}`);
      if (autoSpeakRef.current) speakText(update.committed);
    }
  }, [drawOverlay, handleNoHand, publishCandidate, publishComposer, publishHold, publishStatus, setHandState, speakText]);

  const detectFrame = useCallback(() => {
    if (!mountedRef.current) return;
    animationRef.current = requestAnimationFrame(() => detectFrameRef.current());
    const video = videoRef.current;
    const runtime = runtimeRef.current;
    if (!video || !runtime || document.hidden || inFlightRef.current) return;
    const now = performance.now();
    // Slow devices get a longer gap between analyses so the page keeps breathing.
    const interval = analysisIntervalMs(frameCostRef.current, PROCESS_INTERVAL_MS);
    if (now - lastProcessAtRef.current < interval) return;
    if (video.readyState < HTMLMediaElement.HAVE_CURRENT_DATA || video.videoWidth === 0) return;
    if (video.currentTime === lastVideoTimeRef.current) return;
    lastVideoTimeRef.current = video.currentTime;
    lastProcessAtRef.current = now;
    const startedAt = performance.now();
    inFlightRef.current = true;
    void processFrame(video, runtime, now)
      .then(() => { failureCountRef.current = 0; })
      .catch((cause: unknown) => {
        framesRef.current = [];
        failureCountRef.current += 1;
        if (failureCountRef.current >= MAX_CONSECUTIVE_FAILURES) {
          if (animationRef.current) cancelAnimationFrame(animationRef.current);
          animationRef.current = 0;
          setError("تعذّر تشغيل تتبّع اليد على هذا المتصفح. جرّب متصفحًا يدعم WebGL أو جهازًا آخر.");
          publishStatus("أُوقف التحليل بعد أعطال متكررة؛ أوقف الكاميرا ثم أعد التشغيل.");
        } else {
          publishStatus(`${readableCameraError(cause)} سيحاول التعرّف المتابعة تلقائيًا.`);
        }
      })
      .finally(() => {
        const cost = performance.now() - startedAt;
        frameCostRef.current = frameCostRef.current === 0 ? cost : frameCostRef.current * 0.7 + cost * 0.3;
        inFlightRef.current = false;
        perfStats.analyses += 1;
        perfStats.lastMs = Math.round(cost);
        perfStats.avgMs = Math.round(perfStats.avgMs === 0 ? cost : perfStats.avgMs * 0.8 + cost * 0.2);
        perfStats.captureStep = captureStepRef.current;
        if (mountedRef.current) adaptCaptureResolution(cost);
      });
  }, [adaptCaptureResolution, processFrame, publishStatus]);

  useEffect(() => {
    detectFrameRef.current = detectFrame;
  }, [detectFrame]);

  const stopCamera = useCallback(() => {
    startRequestRef.current += 1;
    if (animationRef.current) cancelAnimationFrame(animationRef.current);
    animationRef.current = 0;
    streamRef.current?.getTracks().forEach((track) => track.stop());
    streamRef.current = null;
    if (videoRef.current) {
      videoRef.current.pause();
      videoRef.current.srcObject = null;
    }
    framesRef.current = [];
    smootherRef.current.reset();
    lastVideoTimeRef.current = -1;
    lastProcessAtRef.current = 0;
    frameCostRef.current = 0;
    failureCountRef.current = 0;
    inFlightRef.current = false;
    captureStepRef.current = 0;
    captureCostRef.current = 0;
    captureSamplesRef.current = 0;
    setCameraOn(false);
    setStarting(false);
    handDetectedRef.current = false;
    setHandDetected(false);
    setLatestLetter(null);
    publishCandidate(null);
    publishHold(0);
    publishStatus("أُوقفت الكاميرا؛ الكلمات والحروف التي جمعتها ما زالت محفوظة.");
    if ("speechSynthesis" in window) window.speechSynthesis.cancel();
  }, [publishCandidate, publishHold, publishStatus]);

  const startCamera = useCallback(async () => {
    if (starting || cameraOn) return;
    setError("");
    if (!window.isSecureContext || !navigator.mediaDevices?.getUserMedia) {
      setError("يلزم متصفح حديث واتصال آمن لاستخدام الكاميرا.");
      return;
    }
    const requestId = ++startRequestRef.current;
    setStarting(true);
    publishStatus("جارٍ تجهيز نموذج الأبجدية والكاميرا…");
    let stream: MediaStream | null = null;
    try {
      const runtimePromise = ensureRuntime();
      void runtimePromise.catch(() => undefined);
      try {
        stream = await navigator.mediaDevices.getUserMedia({
          video: {
            facingMode: "user",
            width: { ideal: CAPTURE_STEPS[0].width },
            height: { ideal: CAPTURE_STEPS[0].height },
            frameRate: { ideal: 20, max: 24 },
          },
          audio: false,
        });
      } catch (constraintError) {
        if (constraintError instanceof DOMException && constraintError.name === "OverconstrainedError") {
          stream = await navigator.mediaDevices.getUserMedia({ video: { facingMode: "user" }, audio: false });
        } else {
          throw constraintError;
        }
      }
      if (!mountedRef.current || requestId !== startRequestRef.current) {
        stream.getTracks().forEach((track) => track.stop());
        return;
      }
      if (!videoRef.current) throw new Error("Camera preview is unavailable");
      streamRef.current = stream;
      videoRef.current.srcObject = stream;
      await videoRef.current.play();
      if (!mountedRef.current || requestId !== startRequestRef.current) {
        stream.getTracks().forEach((track) => track.stop());
        return;
      }
      setCameraOn(true);
      await runtimePromise;
      if (!mountedRef.current || requestId !== startRequestRef.current || streamRef.current !== stream) return;
      lastVideoTimeRef.current = -1;
      lastProcessAtRef.current = 0;
      frameCostRef.current = 0;
      failureCountRef.current = 0;
      captureStepRef.current = 0;
      captureCostRef.current = 0;
      captureSamplesRef.current = 0;
      framesRef.current = [];
      smootherRef.current.reset();
      setStarting(false);
      publishStatus("الكاميرا تعمل محليًا. أظهر إشارة حرف واحدة كاملة وثبّتها لحظة.");
      if (!animationRef.current) animationRef.current = requestAnimationFrame(detectFrame);
    } catch (cause) {
      stream?.getTracks().forEach((track) => track.stop());
      if (streamRef.current === stream) {
        streamRef.current = null;
        if (videoRef.current) {
          videoRef.current.pause();
          videoRef.current.srcObject = null;
        }
        setCameraOn(false);
      }
      if (requestId === startRequestRef.current) {
        setError(readableCameraError(cause));
        publishStatus("لم تبدأ الكاميرا أو تحميل نموذج الأبجدية.");
        setStarting(false);
      }
    }
  }, [cameraOn, detectFrame, ensureRuntime, publishStatus, starting]);

  useEffect(() => {
    mountedRef.current = true;
    return () => {
      mountedRef.current = false;
      startRequestRef.current += 1;
      if (animationRef.current) cancelAnimationFrame(animationRef.current);
      animationRef.current = 0;
      streamRef.current?.getTracks().forEach((track) => track.stop());
      streamRef.current = null;
      if (videoRef.current) videoRef.current.srcObject = null;
      framesRef.current = [];
      inFlightRef.current = false;
      if ("speechSynthesis" in window) window.speechSynthesis.cancel();
      runtimeRef.current?.detector.close();
      runtimeRef.current?.model.dispose();
      runtimeRef.current = null;
      runtimePromiseRef.current = null;
    };
  }, []);

  const clearSession = useCallback(() => {
    publishComposer(createAlphabetComposerState());
    framesRef.current = [];
    setLatestLetter(null);
    publishCandidate(null);
    publishHold(0);
    setIdleProgress(0);
    publishStatus(cameraOn ? "تم مسح الكلمات. ابدأ التهجئة من جديد." : "اكتب كلمة بتجميع الإشارات بعد تشغيل الكاميرا.");
  }, [cameraOn, publishCandidate, publishComposer, publishHold, publishStatus]);

  const handleSpace = useCallback(() => {
    const current = composerRef.current;
    const next = commitWord(current);
    if (next === current) return;
    publishComposer(next);
    const word = next.words.at(-1) ?? "";
    publishStatus(`فصلت الكلمة: ${word}`);
    if (autoSpeakRef.current) speakText(word);
  }, [publishComposer, publishStatus, speakText]);

  useEffect(() => {
    const onKeyDown = (event: KeyboardEvent) => {
      if (event.repeat) return;
      const target = event.target as HTMLElement | null;
      if (target && (target.tagName === "INPUT" || target.tagName === "TEXTAREA" || target.isContentEditable)) return;
      if (event.code === "Space") {
        event.preventDefault();
        handleSpace();
        return;
      }
      if (event.code === "Backspace") {
        const current = composerRef.current;
        const next = deleteLastLetter(current);
        if (next === current) return;
        event.preventDefault();
        publishComposer(next);
        publishStatus("حذفت آخر حرف من الكلمة الحالية.");
      }
    };
    window.addEventListener("keydown", onKeyDown);
    return () => window.removeEventListener("keydown", onKeyDown);
  }, [handleSpace, publishComposer, publishStatus]);

  const wordText = [...composer.words, composer.currentWord].filter(Boolean).join(" ");
  const presentationLabels = classLabels;
  const selectedLetter = latestLetter;
  const activeId = candidateId ?? latestLetter?.id ?? null;
  const canSpeak = Boolean(wordText || composer.words.length);
  const holdPercent = Math.round(holdProgress * 100);

  return (
    <section className="recognizer-card alphabet-recognizer" aria-labelledby="alphabet-recognizer-title">
      <div className="recognizer-intro">
        <div>
          <span className="section-kicker">مصنف الأبجدية العربية · ArASL + RGB AASL</span>
          <h2 id="alphabet-recognizer-title">هجّئ الكلمة حرفًا حرفًا</h2>
          <p>ثبّت كل حرف نصف ثانية تقريبًا حتى يُقبل. غيّر الوضعية مباشرة للحرف التالي؛ ولتكرار الحرف نفسه غيّر الوضعية أو أخفِ يدك لحظةً. تُعتمد الكلمة بعد ٣ ثوانٍ من دون حرف جديد أو بمفتاح المسافة.</p>
        </div>
        <span className={`model-pill ${modelReady ? "is-ready" : ""}`}><i />{modelReady ? "نموذج الأبجدية جاهز" : "٣١ فئة · تشغيل محلي"}</span>
      </div>

      <div className="recognizer-grid">
        <div className="camera-frame alphabet-camera-frame">
          <video ref={videoRef} className={`camera-video ${cameraOn ? "is-on" : ""}`} autoPlay muted playsInline aria-label="معاينة كاميرا تهجئة الأحرف" />
          <canvas ref={overlayRef} className="landmark-overlay" aria-hidden="true" />
          {!cameraOn && <div className="camera-empty"><span className="camera-empty-icon"><Camera size={27} /></span><strong>{starting ? "جارٍ تشغيل النموذج…" : "الكاميرا متوقفة"}</strong><small>{starting ? "قد يستغرق التحميل الأول بضع ثوانٍ." : "اضغط تشغيل الكاميرا واسمح بالوصول عند طلب المتصفح."}</small></div>}
          {cameraOn && <span className="camera-live"><i /> بث مباشر</span>}
          <span className={`hand-state ${handDetected ? "found" : ""}`}><i />{handDetected ? (holdPercent >= 100 ? "الحرف مثبت" : holdPercent > 0 ? `تثبيت ${arabicNumber(holdPercent)}٪` : "تم اكتشاف اليد") : cameraOn ? "بانتظار اليد" : "بانتظار التشغيل"}</span>
        </div>

        <div className="translation-panel alphabet-output-panel">
          <div className="translation-heading"><span className="result-icon"><CheckCircle2 size={19} /></span><div><span>الكلمة المُهجّاة</span><small>تظهر الأحرف الجديدة مرة واحدة</small></div></div>
          <div className={`translation-result alphabet-word-result ${wordText ? "has-result" : ""}`} aria-live="polite" role="status" dir="rtl">
            <strong>{wordText || "ابدأ بإشارة الحرف الأول"}</strong>
            {selectedLetter && <span>آخر حرف مرصود: {selectedLetter.ar} · {selectedLetter.name}</span>}
          </div>
          <div className="alphabet-idle-meter" aria-label="الوقت المتبقي لاعتماد الكلمة"><span style={{ width: `${idleProgress * 100}%` }} /></div>
          <p className="alphabet-idle-caption">{composer.currentWord ? "يُعاد العدّ مع كل حرف جديد؛ تثبيت الحرف نفسه لا يعيد العدّ." : "تظهر الكلمة هنا بعد اعتمادها تلقائيًا."}</p>
          <div className="translation-actions">
            {cameraOn || starting
              ? <button className="button button-secondary" type="button" onClick={stopCamera}><CircleStop size={17} />{cameraOn ? "إيقاف الكاميرا" : "إلغاء التشغيل"}</button>
              : <button className="button button-primary" type="button" onClick={() => void startCamera()}><Camera size={17} />تشغيل الكاميرا</button>}
            <button className="button button-secondary" type="button" onClick={handleSpace} disabled={!composer.currentWord}>مسافة</button>
            <button className="button button-secondary" type="button" onClick={() => speakText(wordText || composer.words.at(-1) || "")} disabled={!canSpeak || speaking}><Volume2 size={17} />{speaking ? "جارٍ النطق…" : "انطق الكلمة"}</button>
            <button className={`button auto-speak-toggle ${autoSpeak ? "button-secondary" : "button-quiet"}`} type="button" onClick={() => setAutoSpeak((enabled) => !enabled)} aria-pressed={autoSpeak}>{autoSpeak ? <Volume2 size={17} /> : <VolumeX size={17} />}{autoSpeak ? "النطق التلقائي مفعّل" : "النطق التلقائي متوقف"}</button>
            <button className="button button-quiet" type="button" onClick={clearSession}>مسح الكلمات</button>
          </div>
          <p className="camera-status" aria-live="polite">{error ? <><AlertCircle size={15} />{error}</> : <><LoaderCircle size={15} className={cameraOn || modelReady ? "status-static" : ""} />{status}</>}</p>
        </div>
      </div>

      <div className="alphabet-reference" aria-label="الحروف المدعومة بالنموذج">
        <div className="alphabet-reference-heading"><strong>الفئات المدعومة</strong><span>٢٨ حرفًا وثلاثة رموز إضافية</span></div>
        <div className="alphabet-letter-grid" dir="rtl">{presentationLabels.map((label) => <span key={label.id} className={activeId === label.id ? "active" : ""} title={label.name}>{label.ar}</span>)}</div>
      </div>
      <div className="camera-privacy-note"><ShieldCheck size={16} /><span>الكاميرا لا تبدأ إلا باختيارك، ويُحلَّل إطار اليد محليًا داخل المتصفح ولا يُرفع إلى خادم.</span></div>
      <div className="camera-limitation-note"><AlertCircle size={16} /><span>هذا مصنف لوضعيات ثابتة من ٣١ فئة للأبجدية العربية، وليس مترجمًا لمفردات أو جمل مصرية. دُمجت بيانات ArASL وRGB AASL مع إزالة التكرارات واستبعاد تعارضات الوسوم. لا تتوفر معرّفات موثوقة للموقّعين؛ لذلك لا تثبت نتائج الاختبار التعميم على أشخاص أو كاميرات جديدة.</span></div>
    </section>
  );
}
