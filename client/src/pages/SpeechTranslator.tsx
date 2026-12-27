import { useCallback, useEffect, useRef, useState } from "react";
import { AlertCircle, ArrowLeft, Camera, CircleStop, LoaderCircle, ShieldCheck, Volume2, VolumeX } from "lucide-react";
import { FilesetResolver, HandLandmarker } from "@mediapipe/tasks-vision";
import * as tf from "@tensorflow/tfjs";
import saudiRows from "@/data/ishara-words447-ui.json";
import egyptianRows from "@/data/ishara-words57-eg-ui.json";
import { ANALYSIS_MIN_INTERVAL_MS, analysisIntervalMs, CAPTURE_STEPS, nextCaptureStep } from "@/lib/cameraLoad";
import {
  averageManyProbabilities,
  averageProbabilities,
  buildWordGroups,
  displayGroupsFromRows,
  encodeWordFrame,
  flattenWordWindow,
  groupProbabilities,
  hasHandInWordFrame,
  mirrorWordWindow,
  pushWordFrame,
  WORD_FRAME_VALUES,
  WORD_WINDOW_FRAMES,
  type WordClassRow,
  type WordGroup,
} from "@/lib/wordsBig";
import {
  pushWordSample,
  smoothWordDecision,
  type WordSample,
} from "@/lib/wordSmoothing";
import {
  DIALECT_LABELS,
  DIALECT_MIN_SCORE,
  DIALECT_MODELS,
  DIALECT_OUTPUTS,
  DIALECT_REQUIRED_VOTES,
  fetchDialectClassNames,
  isDialect,
  readDialect,
  saveDialect,
  type Dialect,
} from "@/lib/dialect";

type WordRuntime = { models: tf.LayersModel[]; detector: HandLandmarker; groups: WordGroup[]; delegate: "GPU" | "CPU"; dialect: Dialect };

/**
 * Rolling cost of one analysis pass, readable from the console as `window.isharaPerf`.
 * Lets a slow device be diagnosed without a profiler: if `avgMs` sits above the 45 ms
 * budget the capture step drops, and `delegate` shows whether the landmarker fell back
 * to CPU.
 */
const perfStats = { analyses: 0, lastMs: 0, avgMs: 0, delegate: "", backend: "", captureStep: 0 };
type PerfWindow = { isharaPerf?: typeof perfStats; isharaPerfWords?: typeof perfStats };
// The page-scoped key is set at import time; the shared `isharaPerf` key is claimed on mount
// (see the effect below) because the letters page imports its own counter and would overwrite this one.
if (typeof window !== "undefined") (window as unknown as PerfWindow).isharaPerfWords = perfStats;
/** First paint rows per dialect; the runtime replaces them with the validated grouping. */
const DIALECT_ROWS: Record<Dialect, WordClassRow[]> = {
  saudi: saudiRows as WordClassRow[],
  egyptian: egyptianRows as WordClassRow[],
};
const VISION_WASM = "/mediapipe/wasm";
const AUTO_SPEAK_KEY = "ishara:auto-speak";
/** Off until the smoothed decision is measured and approved; the code path is ready below. */
const USE_TEMPORAL_SMOOTHING = false;
/** How far back the decision looks, and how much of that window must agree. */
const SMOOTH_WINDOW_MS = 1000;
const SMOOTH_MIN_SHARE = 0.6;
const SMOOTH_MIN_COUNT = 5;
/** Consecutive windows that must agree before a word is committed (per dialect, see lib/dialect). */
/** A hand hidden for this long re-arms the same word. */
const HAND_ABSENT_MS = 700;
/** Frames between two capture-resolution decisions. */
const CAPTURE_SAMPLE_FRAMES = 40;

function cameraError(cause: unknown): string {
  const name = cause instanceof DOMException ? cause.name : "";
  if (name === "NotAllowedError" || name === "SecurityError") return "لم يُسمح بالوصول إلى الكاميرا. فعّل الإذن من إعدادات المتصفح.";
  if (name === "NotFoundError" || name === "DevicesNotFoundError") return "لم نعثر على كاميرا في هذا الجهاز.";
  if (name === "NotReadableError" || name === "TrackStartError") return "الكاميرا مشغولة أو تعذّر تشغيلها.";
  if (!window.isSecureContext || !navigator.mediaDevices?.getUserMedia) return "يلزم متصفح حديث واتصال آمن لاستخدام الكاميرا.";
  return "تعذّر تحميل النموذج التجريبي أو تشغيل الكاميرا. تحقّق من اتصالك ثم أعد المحاولة.";
}

function readAutoSpeakPreference(): boolean {
  try {
    return localStorage.getItem(AUTO_SPEAK_KEY) !== "false";
  } catch {
    return true;
  }
}

export default function SpeechTranslator() {
  const videoRef = useRef<HTMLVideoElement>(null);
  const streamRef = useRef<MediaStream | null>(null);
  const runtimeRef = useRef<WordRuntime | null>(null);
  const runtimePromiseRef = useRef<Promise<WordRuntime> | null>(null);
  const runtimeDialectRef = useRef<Dialect | null>(null);
  const detectFrameRef = useRef<() => void>(() => {});
  const animationRef = useRef<number>(0);
  const mountedRef = useRef(false);
  const startRequestRef = useRef(0);
  const lastVideoTimeRef = useRef(-1);
  const lastAnalysisAtRef = useRef(0);
  const frameCostRef = useRef(0);
  const failureCountRef = useRef(0);
  const inFlightRef = useRef(false);
  const captureStepRef = useRef(0);
  const captureCostRef = useRef(0);
  const captureSamplesRef = useRef(0);
  const framesRef = useRef<number[][]>([]);
  const candidateRef = useRef<{ index: number; votes: number } | null>(null);
  const samplesRef = useRef<WordSample[]>([]);
  const emittedRef = useRef<string | null>(null);
  const noHandSinceRef = useRef<number | null>(null);
  const handDetectedRef = useRef(false);
  const statusRef = useRef("سيُحمّل نموذج اللهجة المختارة عند تشغيل الكاميرا.");
  const autoSpeakRef = useRef(true);
  const [cameraOn, setCameraOn] = useState(false);
  const [starting, setStarting] = useState(false);
  const [modelReady, setModelReady] = useState(false);
  const [handDetected, setHandDetected] = useState(false);
  const [result, setResult] = useState<WordGroup | null>(null);
  const [score, setScore] = useState<number | null>(null);
  const [status, setStatus] = useState("سيُحمّل نموذج اللهجة المختارة عند تشغيل الكاميرا.");
  const [error, setError] = useState("");
  const [speaking, setSpeaking] = useState(false);
  const [autoSpeak, setAutoSpeak] = useState(readAutoSpeakPreference);
  const [dialect, setDialect] = useState<Dialect>(() => {
    const fromUrl = new URLSearchParams(window.location.search).get("dialect");
    return isDialect(fromUrl) ? fromUrl : (readDialect() ?? "saudi");
  });
  const [classGroups, setClassGroups] = useState<WordGroup[]>(() => displayGroupsFromRows(DIALECT_ROWS[readDialect() ?? "saudi"]));
  const [speechSupported, setSpeechSupported] = useState(true);

  useEffect(() => {
    setSpeechSupported("speechSynthesis" in window && typeof window.SpeechSynthesisUtterance === "function");
    if (!("speechSynthesis" in window)) return;
    // Chrome fills the voice list asynchronously; touching it now means the first
    // recognised word already has the Arabic voice available.
    const warm = () => { window.speechSynthesis.getVoices(); };
    warm();
    window.speechSynthesis.addEventListener?.("voiceschanged", warm);
    return () => window.speechSynthesis.removeEventListener?.("voiceschanged", warm);
  }, []);

  // The chips follow the chosen dialect immediately, before any model is loaded.
  useEffect(() => {
    setClassGroups(displayGroupsFromRows(DIALECT_ROWS[dialect]));
  }, [dialect]);

  useEffect(() => {
    autoSpeakRef.current = autoSpeak;
    try {
      localStorage.setItem(AUTO_SPEAK_KEY, String(autoSpeak));
    } catch {
      // Keep the in-memory preference when browser storage is unavailable.
    }
  }, [autoSpeak]);

  useEffect(() => {
    const perfWindow = window as unknown as PerfWindow;
    perfWindow.isharaPerf = perfStats;
    return () => {
      if (perfWindow.isharaPerf === perfStats) delete perfWindow.isharaPerf;
    };
  }, []);

  const publishStatus = useCallback((text: string) => {
    if (statusRef.current === text) return;
    statusRef.current = text;
    setStatus(text);
  }, []);

  const setHandState = useCallback((detected: boolean) => {
    if (handDetectedRef.current === detected) return;
    handDetectedRef.current = detected;
    setHandDetected(detected);
  }, []);

  const speakText = useCallback((text: string) => {
    if (!text || !("speechSynthesis" in window)) return;
    window.speechSynthesis.cancel();
    const utterance = new SpeechSynthesisUtterance(text);
    utterance.lang = "ar-EG";
    utterance.rate = 0.92;
    const arabicVoice = window.speechSynthesis.getVoices().find((voice) => voice.lang?.toLowerCase().startsWith("ar"));
    if (arabicVoice) utterance.voice = arabicVoice;
    utterance.onstart = () => setSpeaking(true);
    utterance.onend = () => setSpeaking(false);
    utterance.onerror = () => setSpeaking(false);
    window.speechSynthesis.speak(utterance);
  }, []);

  const ensureRuntime = useCallback((dialect: Dialect) => {
    const cached = runtimeRef.current;
    if (cached && cached.dialect === dialect) return Promise.resolve(cached);
    if (runtimePromiseRef.current && runtimeDialectRef.current === dialect) return runtimePromiseRef.current;
    if (runtimeRef.current) {
      runtimeRef.current.detector.close();
      runtimeRef.current.models.forEach((model) => model.dispose());
      runtimeRef.current = null;
    }
    runtimeDialectRef.current = dialect;
    runtimePromiseRef.current = (async () => {
      await tf.ready();
      const [vision, classNames] = await Promise.all([
        FilesetResolver.forVisionTasks(VISION_WASM),
        fetchDialectClassNames(dialect),
      ]);
      const rows = DIALECT_ROWS[dialect];
      const models = await Promise.all(DIALECT_MODELS[dialect].map((path) => tf.loadLayersModel(path)));
      if (models.length !== DIALECT_MODELS[dialect].length) throw new Error("a model failed to load");
      const expected = DIALECT_OUTPUTS[dialect];
      const outputs = models[0]!.outputs[0]!.shape[models[0]!.outputs[0]!.shape.length - 1];
      if (outputs !== expected) {
        models.forEach((model) => model.dispose());
        throw new Error(`model has ${outputs} outputs, expected ${expected}`);
      }
      const groups = buildWordGroups(rows, classNames);
      if (!groups) {
        models.forEach((model) => model.dispose());
        throw new Error("ui.json does not match the model's class order");
      }
      // Warm every graph once so shader compilation and weight upload do not land on the
      // first real frame (that stall used to look like lag right after pressing start).
      const warmInput = tf.tensor3d(new Float32Array(WORD_WINDOW_FRAMES * WORD_FRAME_VALUES), [1, WORD_WINDOW_FRAMES, WORD_FRAME_VALUES]);
      for (const model of models) {
        const warmOutput = model.predict(warmInput) as tf.Tensor;
        await warmOutput.data();
        tf.dispose([warmOutput]);
      }
      tf.dispose([warmInput]);
      perfStats.backend = tf.getBackend();
      const createDetector = (delegate: "GPU" | "CPU") => HandLandmarker.createFromOptions(vision, {
        baseOptions: { modelAssetPath: "/models/hand_landmarker.task", delegate },
        runningMode: "VIDEO",
        numHands: 2,
        minHandDetectionConfidence: 0.35,
        minHandPresenceConfidence: 0.35,
        minTrackingConfidence: 0.35,
      });
      let detector: HandLandmarker;
      let delegate: "GPU" | "CPU" = "GPU";
      try {
        detector = await createDetector("GPU");
      } catch (gpuError) {
        try {
          detector = await createDetector("CPU");
          delegate = "CPU";
        } catch (cpuError) {
          models.forEach((model) => model.dispose());
          throw cpuError ?? gpuError;
        }
      }
      perfStats.delegate = delegate;
      return { models, detector, groups, delegate, dialect };
    })().then((runtime) => {
      runtimeRef.current = runtime;
      setClassGroups(runtime.groups);
      setModelReady(true);
      return runtime;
    }).catch((cause: unknown) => {
      runtimePromiseRef.current = null;
      throw cause;
    });
    return runtimePromiseRef.current;
  }, []);

  const resetPrediction = useCallback(() => {
    framesRef.current = [];
    candidateRef.current = null;
    emittedRef.current = null;
    noHandSinceRef.current = null;
    setResult(null);
    setScore(null);
  }, []);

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
    resetPrediction();
    lastVideoTimeRef.current = -1;
    lastAnalysisAtRef.current = 0;
    frameCostRef.current = 0;
    failureCountRef.current = 0;
    inFlightRef.current = false;
    captureStepRef.current = 0;
    captureCostRef.current = 0;
    captureSamplesRef.current = 0;
    setCameraOn(false);
    setStarting(false);
    setHandState(false);
    setSpeaking(false);
    publishStatus("أُوقفت الكاميرا. لم تُرفع اللقطات إلى خادم.");
    if ("speechSynthesis" in window) window.speechSynthesis.cancel();
  }, [publishStatus, resetPrediction, setHandState]);

  /**
   * Test-time augmentation: predict the window and its left/right mirror in one
   * batched forward pass and average the two score vectors. The training report
   * measured 87.4% / 78.1% for the normal and mirrored input alone and ~86% for both
   * together, so this trades 1.4 points on the dominant hand for parity with the
   * other hand (and with the mirrored front camera).
   */
  const predictWindow = useCallback(async (runtime: WordRuntime, window: number[][]): Promise<number[] | null> => {
    const flattened = flattenWordWindow(window);
    if (!flattened) return null;
    const mirrored = flattenWordWindow(mirrorWordWindow(window));
    if (!mirrored) return null;
    // One contiguous buffer, one tensor shared by every model in the ensemble: no
    // nested-array copy on every analysis, and the scores come back as flat typed arrays.
    const batch = new Float32Array(2 * WORD_WINDOW_FRAMES * WORD_FRAME_VALUES);
    batch.set(flattened, 0);
    batch.set(mirrored, flattened.length);
    const input = tf.tensor3d(batch, [2, WORD_WINDOW_FRAMES, WORD_FRAME_VALUES]);
    const perModel: number[][] = [];
    try {
      for (const model of runtime.models) {
        const output = model.predict(input) as tf.Tensor;
        try {
          const scores = await output.data();
          const half = scores.length / 2;
          // Test-time augmentation: the window and its left/right mirror, averaged.
          const averaged = averageProbabilities(Array.from(scores.subarray(0, half)), Array.from(scores.subarray(half)));
          if (!averaged) return null;
          perModel.push(averaged);
        } finally {
          tf.dispose([output]);
        }
      }
    } finally {
      tf.dispose([input]);
    }
    // The shipped number is the average of the three seeds, so the app averages them too.
    return averageManyProbabilities(perModel);
  }, []);

  /**
   * Step the capture resolution down when analysis keeps missing the frame budget.
   * `applyConstraints` renegotiates the running track, so the preview keeps playing
   * and no stream is restarted.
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

  const analyzeFrame = useCallback(async (video: HTMLVideoElement, runtime: WordRuntime, now: number) => {
    const detection = runtime.detector.detectForVideo(video, now);
    const frame = encodeWordFrame(detection.landmarks);
    if (!hasHandInWordFrame(frame)) {
      framesRef.current = [];
      candidateRef.current = null;
      samplesRef.current = [];
      noHandSinceRef.current ??= now;
      if (now - noHandSinceRef.current > HAND_ABSENT_MS) emittedRef.current = null;
      setHandState(false);
      publishStatus("أظهر الإشارة بوضوح داخل الإطار؛ النموذج ينتظر حركة مدعومة.");
      return;
    }

    noHandSinceRef.current = null;
    setHandState(true);
    framesRef.current = pushWordFrame(framesRef.current, frame);
    if (framesRef.current.length < WORD_WINDOW_FRAMES) {
      publishStatus(`جارٍ جمع تسلسل اليد (${framesRef.current.length}/${WORD_WINDOW_FRAMES}).`);
      return;
    }

    const rawScores = await predictWindow(runtime, framesRef.current);
    if (!mountedRef.current) return;
    // Model outputs -> display meanings: rows that share a group are summed before the
    // confidence gate, so a split pair cannot hide a confident meaning.
    const scores = rawScores ? groupProbabilities(rawScores, runtime.groups) : null;
    if (!scores || scores.length !== runtime.groups.length) {
      candidateRef.current = null;
      publishStatus("لم يُنتج النموذج نتيجة صالحة؛ أعد المحاولة.");
      return;
    }

    let topIndex = 0;
    for (let index = 1; index < scores.length; index += 1) if ((scores[index] ?? 0) > (scores[topIndex] ?? 0)) topIndex = index;
    const topScore = scores[topIndex] ?? 0;
    const phrase = runtime.groups[topIndex];
    if (topScore < DIALECT_MIN_SCORE[runtime.dialect] || !phrase) {
      candidateRef.current = null;
      publishStatus("الإشارة غير مستقرة أو خارج الفئات المعروفة؛ جرّب إشارة من القائمة.");
      return;
    }

    if (USE_TEMPORAL_SMOOTHING) {
      // Decide on the last second of predictions instead of on this one window.
      samplesRef.current = pushWordSample(samplesRef.current, { index: topIndex, score: topScore, at: now }, SMOOTH_WINDOW_MS);
      const decision = smoothWordDecision(samplesRef.current, {
        minScore: DIALECT_MIN_SCORE[runtime.dialect],
        minShare: SMOOTH_MIN_SHARE,
        minCount: SMOOTH_MIN_COUNT,
      });
      if (!decision) {
        publishStatus("جارٍ تثبيت التعرّف التجريبي…");
        return;
      }
      setScore(decision.score);
      publishStatus("تم التعرف على عبارة من فئات النموذج التجريبي.");
      if (emittedRef.current === phrase.key) return;
      emittedRef.current = phrase.key;
      setResult(phrase);
      if (autoSpeakRef.current) speakText(phrase.ar);
      return;
    }

    const previous = candidateRef.current;
    const votes = previous?.index === topIndex ? previous.votes + 1 : 1;
    candidateRef.current = { index: topIndex, votes };
    if (votes < DIALECT_REQUIRED_VOTES[runtime.dialect]) {
      publishStatus("جارٍ تثبيت التعرّف التجريبي…");
      return;
    }

    setScore(topScore);
    publishStatus("تم التعرف على عبارة من فئات النموذج التجريبي.");
    if (emittedRef.current === phrase.key) return;
    emittedRef.current = phrase.key;
    setResult(phrase);
    if (autoSpeakRef.current) speakText(phrase.ar);
  }, [predictWindow, publishStatus, setHandState, speakText]);

  const detectFrame = useCallback(() => {
    if (!mountedRef.current) return;
    animationRef.current = requestAnimationFrame(() => detectFrameRef.current());
    const video = videoRef.current;
    const runtime = runtimeRef.current;
    if (!video || !runtime || !streamRef.current || document.hidden || inFlightRef.current) return;
    const now = performance.now();
    // Hard ceiling of ~14 analyses per second; a slow frame pushes the next one out.
    const interval = analysisIntervalMs(frameCostRef.current, ANALYSIS_MIN_INTERVAL_MS);
    if (now - lastAnalysisAtRef.current < interval) return;
    if (video.readyState < HTMLMediaElement.HAVE_CURRENT_DATA || video.videoWidth === 0) return;
    if (video.currentTime === lastVideoTimeRef.current) return;
    lastVideoTimeRef.current = video.currentTime;
    lastAnalysisAtRef.current = now;
    const startedAt = performance.now();
    inFlightRef.current = true;
    void analyzeFrame(video, runtime, now)
      .then(() => { failureCountRef.current = 0; })
      .catch((cause: unknown) => {
        framesRef.current = [];
        failureCountRef.current += 1;
        if (failureCountRef.current >= 6) {
          if (animationRef.current) cancelAnimationFrame(animationRef.current);
          animationRef.current = 0;
          setError(cameraError(cause));
          publishStatus("أُوقف التحليل بعد أعطال متكررة؛ أوقف الكاميرا ثم أعد التشغيل.");
        } else {
          publishStatus(`${cameraError(cause)} سيحاول التعرّف المتابعة تلقائيًا.`);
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
  }, [adaptCaptureResolution, analyzeFrame, publishStatus]);

  useEffect(() => {
    detectFrameRef.current = detectFrame;
  }, [detectFrame]);

  const startCamera = useCallback(async () => {
    if (starting || cameraOn) return;
    setError("");
    if (!window.isSecureContext || !navigator.mediaDevices?.getUserMedia) {
      setError("يلزم متصفح حديث واتصال آمن لاستخدام الكاميرا.");
      return;
    }
    const requestId = ++startRequestRef.current;
    setStarting(true);
    publishStatus("جارٍ تحميل نموذج الكلمات وطلب إذن الكاميرا…");
    let stream: MediaStream | null = null;
    try {
      const runtimePromise = ensureRuntime(dialect);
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
      setCameraOn(true);
      await runtimePromise;
      if (!mountedRef.current || requestId !== startRequestRef.current || streamRef.current !== stream) return;
      lastVideoTimeRef.current = -1;
      lastAnalysisAtRef.current = 0;
      frameCostRef.current = 0;
      failureCountRef.current = 0;
      captureStepRef.current = 0;
      captureCostRef.current = 0;
      captureSamplesRef.current = 0;
      resetPrediction();
      setStarting(false);
      publishStatus("الكاميرا تعمل محليًا؛ أظهر إشارة من فئات النموذج.");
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
        setError(cameraError(cause));
        publishStatus("لم تبدأ الكاميرا أو تحميل النموذج التجريبي.");
        setStarting(false);
      }
    }
  }, [cameraOn, detectFrame, dialect, ensureRuntime, publishStatus, resetPrediction, starting]);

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
      candidateRef.current = null;
      inFlightRef.current = false;
      if ("speechSynthesis" in window) window.speechSynthesis.cancel();
      runtimeRef.current?.detector.close();
      runtimeRef.current?.models.forEach((model) => model.dispose());
      runtimeRef.current = null;
      runtimePromiseRef.current = null;
    };
  }, []);

  const chooseDialect = useCallback((next: Dialect) => {
    if (next === dialect) return;
    stopCamera();
    saveDialect(next);
    setDialect(next);
    setModelReady(false);
    setClassGroups(displayGroupsFromRows(DIALECT_ROWS[next]));
    runtimePromiseRef.current = null;
    runtimeDialectRef.current = null;
    const cached = runtimeRef.current;
    runtimeRef.current = null;
    if (cached) {
      cached.detector.close();
      cached.models.forEach((model) => model.dispose());
    }
  }, [dialect, stopCamera]);

  useEffect(() => {
    const params = new URLSearchParams(window.location.search);
    const report = params.has("selftest");
    // `warm` only preloads the chosen dialect's models (used for QA screenshots and to
    // make the first camera start instant); `selftest` additionally runs one forward pass.
    if (!report && !params.has("warm")) return;
    let cancelled = false;
    void (async () => {
      const result: Record<string, unknown> = { dialect };
      try {
        const runtime = await ensureRuntime(dialect);
        if (!report) return;
        const frame = new Array<number>(WORD_FRAME_VALUES).fill(0);
        frame[0] = 1;
        const windowFrames = Array.from({ length: WORD_WINDOW_FRAMES }, () => frame.slice());
        const startedAt = performance.now();
        const scores = await predictWindow(runtime, windowFrames);
        result.models = runtime.models.length;
        result.outputs = scores?.length ?? 0;
        result.groups = runtime.groups.length;
        result.sum = scores ? Number(scores.reduce((a, b) => a + b, 0).toFixed(4)) : null;
        result.delegate = runtime.delegate;
        result.inferMs = Math.round(performance.now() - startedAt);
        result.ttsAvailable = "speechSynthesis" in window;
        if ("speechSynthesis" in window) {
          const utterance = new SpeechSynthesisUtterance("أب");
          utterance.lang = "ar-EG";
          window.speechSynthesis.speak(utterance);
          result.ttsQueued = window.speechSynthesis.pending || window.speechSynthesis.speaking;
        }
      } catch (cause) {
        result.error = cause instanceof Error ? cause.message : String(cause);
      }
      if (cancelled || !report) return;
      document.documentElement.dataset.selftest = JSON.stringify(result);
      console.log("ishara-selftest", JSON.stringify(result));
    })();
    return () => { cancelled = true; };
  }, [dialect, ensureRuntime, predictWindow]);

  const speakResult = useCallback(() => {
    if (!result) return;
    speakText(result.ar);
  }, [result, speakText]);

  return <div className="about-page" dir="rtl">
    <header className="site-header">
      <div className="header-inner">
        <a className="brand" href="/" aria-label="إشارة — الرئيسية"><span className="brand-mark"><img src="/ishara-mark.svg" alt="" /></span><span className="brand-copy"><strong>إشارة</strong><small>تقنية تساعد على التواصل</small></span></a>
        <nav className="main-nav" aria-label="التنقل الرئيسي"><a href="/alphabet">الحروف</a><a href="/dictionary">القاموس</a><a href="/about">عن النماذج</a></nav>
        <div className="header-actions"><a className="button button-quiet" href="/"><ArrowLeft size={16} />الرئيسية</a></div>
      </div>
    </header>

    <main className="about-page-main phrase-translator-main">
      <span className="section-kicker">نموذج كاميرا تجريبي · {DIALECT_OUTPUTS[dialect]} فئة</span>
      <h1>ترجمة تجريبية لعبارات محددة.</h1>
      <p className="about-lead">اسمح باستخدام الكاميرا، ثم أدِ إشارة واضحة من العبارات المدرّبة. سيعرض النموذج أقرب معنى من فئاته المعروفة؛ لا يترجم الجمل المفتوحة أو كل لغة الإشارة.</p>
      <aside className="alphabet-origin-note phrase-model-warning"><AlertCircle size={19} /><p><strong>نطاق محدود:</strong> هذا مصنف تجريبي مغلق على فئات النموذج المختار، وليس مترجمًا عامًا؛ اللهجة السعودية والمصرية موديلان منفصلان، ولا يترجم أي منهما غير فئاته. تكرارات المقاطع أُزيلت قبل التقسيم، لكن المصدر لا يعرّف المؤدين؛ لذلك لا تثبت النتائج التعميم على أشخاص أو كاميرات جديدة. درجة النموذج ليست احتمال ثقة معايرًا.</p></aside>

      <div className="phrase-classes" aria-label="اختيار اللهجة">
        <div className="alphabet-reference-heading"><strong>اللهجة</strong><span>تُختار قبل تشغيل الكاميرا</span></div>
        <div className="translation-actions">
          <button className={`button ${dialect === "saudi" ? "button-primary" : "button-quiet"}`} type="button" onClick={() => chooseDialect("saudi")} aria-pressed={dialect === "saudi"} disabled={starting}>{DIALECT_LABELS.saudi.ar}</button>
          <button className={`button ${dialect === "egyptian" ? "button-primary" : "button-quiet"}`} type="button" onClick={() => chooseDialect("egyptian")} aria-pressed={dialect === "egyptian"} disabled={starting}>{DIALECT_LABELS.egyptian.ar}</button>
        </div>
      </div>

      <section className="recognizer-card alphabet-recognizer phrase-camera-card" aria-labelledby="phrase-camera-title">
        <div className="recognizer-intro">
          <div><span className="section-kicker">ARSLVideoDataset · معالجة محلية</span><h2 id="phrase-camera-title">أظهر الإشارة أمام الكاميرا</h2><p>يحلّل النموذج تسلسلًا قصيرًا من مواضع اليدين، ويعرض عبارة واحدة عند ثبات النتيجة.</p></div>
          <span className={`model-pill ${modelReady ? "is-ready" : ""}`}><i />{modelReady ? "نموذج الكلمات جاهز" : `${DIALECT_OUTPUTS[dialect]} فئة · نموذج تجريبي`}</span>
        </div>

        <div className="recognizer-grid phrase-camera-grid">
          <div className="camera-frame phrase-camera-frame">
            <video ref={videoRef} className={`camera-video ${cameraOn ? "is-on" : ""}`} autoPlay muted playsInline aria-label="معاينة كاميرا ترجمة العبارات" />
            {!cameraOn && <div className="camera-empty"><span className="camera-empty-icon"><Camera size={27} /></span><strong>{starting ? "جارٍ تشغيل النموذج…" : "الكاميرا متوقفة"}</strong><small>{starting ? "انتظر اكتمال تحميل النموذج." : "لن تعمل الكاميرا إلا بعد الضغط على زر التشغيل."}</small></div>}
            {cameraOn && <span className="camera-live"><i /> بث مباشر</span>}
            <span className={`hand-state ${handDetected ? "found" : ""}`}><i />{handDetected ? "تم اكتشاف اليد" : cameraOn ? "بانتظار الإشارة" : "بانتظار التشغيل"}</span>
          </div>

          <div className="translation-panel alphabet-output-panel phrase-output-panel">
            <div className="translation-heading"><span className="result-icon"><ShieldCheck size={19} /></span><div><span>النص الناتج</span><small>من الفئات المعروفة للنموذج فقط</small></div></div>
            <div className={`translation-result phrase-result ${result ? "has-result" : ""}`} aria-live="polite" role="status" dir="rtl">
              <strong>{result?.ar || "ابدأ بإشارة واحدة واضحة"}</strong>
              {result && <span dir="ltr">{result.en}</span>}
            </div>
            {result && <div className="phrase-result-actions"><span>درجة النموذج: {score === null ? "—" : `${Math.round(score * 100)}٪`} · ليست احتمالًا معايرًا</span><button className="button button-secondary" type="button" onClick={speakResult} disabled={speaking || !speechSupported}><Volume2 size={16} />{speaking ? "جارٍ النطق…" : "انطق العبارة"}</button></div>}
            <div className="translation-actions">
              {cameraOn || starting
                ? <button className="button button-secondary" type="button" onClick={stopCamera}><CircleStop size={17} />{cameraOn ? "إيقاف الكاميرا" : "إلغاء التشغيل"}</button>
                : <button className="button button-primary" type="button" onClick={() => void startCamera()}><Camera size={17} />تشغيل الكاميرا</button>}
              <button className={`button auto-speak-toggle ${autoSpeak ? "button-secondary" : "button-quiet"}`} type="button" onClick={() => setAutoSpeak((enabled) => !enabled)} aria-pressed={autoSpeak} disabled={!speechSupported}>{autoSpeak ? <Volume2 size={17} /> : <VolumeX size={17} />}{autoSpeak ? "النطق التلقائي مفعّل" : "النطق التلقائي متوقف"}</button>
              <button className="button button-quiet" type="button" onClick={resetPrediction}>مسح النتيجة</button>
            </div>
            <p className="camera-status" aria-live="polite">{error ? <><AlertCircle size={15} />{error}</> : <><LoaderCircle size={15} className={cameraOn || modelReady ? "status-static" : ""} />{status}</>}</p>
          </div>
        </div>

        <div className="phrase-classes" aria-label="العبارات الثلاث والعشرون التي يدعمها النموذج">
          <div className="alphabet-reference-heading"><strong>فئات النموذج التجريبي</strong><span>{DIALECT_OUTPUTS[dialect]} فئة</span></div>
          <div className="phrase-class-grid">{classGroups.map((group) => <span className="phrase-class-chip" key={group.key}>{group.ar}<small dir="ltr">{group.en}</small></span>)}</div>
        </div>
        <div className="camera-privacy-note"><ShieldCheck size={16} /><span>الكاميرا اختيارية، ويُحلّل الفيديو داخل المتصفح؛ لا تُرفع اللقطات ولا تُخزن.</span></div>
      </section>
    </main>

    <footer className="site-footer"><a className="footer-brand" href="/"><span className="brand-mark small"><img src="/ishara-mark.svg" alt="" /></span><strong>إشارة</strong></a><span>تجربة كاميرا على فئات النموذج المختار.</span><span className="footer-credit">تطوير عبدالله رضا عبدالله</span><a className="back-top" href="/about">المصدر والقيود</a></footer>
  </div>;
}
