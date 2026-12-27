import type { WordClassRow } from "./wordsBig";

/**
 * Dialect layer for the word translator: the user picks the dialect before the camera
 * starts and the app loads exactly one dialect's models.
 *
 * Nothing here touches the design, index.css or any other visible text: the two labels
 * are the naming Abdullah set ("العربية (السعودية)" / "العربية (المصرية)").
 */
export type Dialect = "saudi" | "egyptian";

export const DIALECT_STORAGE_KEY = "ishara.dialect";

export const DIALECT_LABELS: Record<Dialect, { ar: string; en: string }> = {
  saudi: { ar: "العربية (السعودية)", en: "Arabic (Saudi)" },
  egyptian: { ar: "العربية (المصرية)", en: "Arabic (Egyptian)" },
};

/** One or more TFJS models per dialect; their probabilities are averaged. */
export const DIALECT_MODELS: Record<Dialect, string[]> = {
  saudi: [
    "/models/ishara-words447-12f/seed7/model.json",
    "/models/ishara-words447-12f/seed11/model.json",
    "/models/ishara-words447-12f/seed23/model.json",
  ],
  egyptian: [
    "/models/ishara-words57-eg/seed7/model.json",
    "/models/ishara-words57-eg/seed11/model.json",
    "/models/ishara-words57-eg/seed23/model.json",
  ],
};

export const DIALECT_CLASSES: Record<Dialect, string> = {
  saudi: "/models/ishara-words447-12f/classes.json",
  egyptian: "/models/ishara-words57-eg/classes.json",
};

export const DIALECT_OUTPUTS: Record<Dialect, number> = { saudi: 447, egyptian: 57 };

/**
 * Starting confidence gate per dialect, measured on the shipped models: with 447 outputs
 * a single class carries far less mass than with 57, so the same number cannot serve both.
 * These are starting points for camera tuning, not calibrated probabilities.
 */
export const DIALECT_MIN_SCORE: Record<Dialect, number> = { saudi: 0.18, egyptian: 0.3 };

/** Consecutive agreeing windows before a word is committed, per dialect. */
export const DIALECT_REQUIRED_VOTES: Record<Dialect, number> = { saudi: 4, egyptian: 3 };

export function isDialect(value: unknown): value is Dialect {
  return value === "saudi" || value === "egyptian";
}

export function readDialect(): Dialect | null {
  try {
    const raw = localStorage.getItem(DIALECT_STORAGE_KEY);
    return isDialect(raw) ? raw : null;
  } catch {
    return null;
  }
}

export function saveDialect(dialect: Dialect): void {
  try {
    localStorage.setItem(DIALECT_STORAGE_KEY, dialect);
  } catch {
    // Storage may be unavailable; the choice then lasts for the session only.
  }
}

/** The UI rows for a dialect; the two files are shipped next to the models. */
export async function fetchDialectRows(dialect: Dialect): Promise<WordClassRow[]> {
  const module = dialect === "saudi"
    ? await import("@/data/ishara-words447-ui.json")
    : await import("@/data/ishara-words57-eg-ui.json");
  const payload = (module.default ?? module) as unknown;
  const rows = Array.isArray(payload) ? payload : (payload as { classes?: unknown }).classes;
  if (!Array.isArray(rows)) throw new Error("ui.json is not a list of rows");
  return rows as WordClassRow[];
}

/** The UI rows of the 27-class demo, still imported statically for its first paint. */
export async function fetchDialectClassNames(dialect: Dialect): Promise<string[]> {
  const response = await fetch(DIALECT_CLASSES[dialect], { cache: "no-cache" });
  if (!response.ok) throw new Error(`classes.json responded ${response.status}`);
  const payload: unknown = await response.json();
  if (!Array.isArray(payload) || payload.length === 0 || payload.some((item) => typeof item !== "string")) {
    throw new Error("classes.json is not a list of labels");
  }
  return payload as string[];
}
