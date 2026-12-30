const PREFS_STORAGE_KEY = "edualign_user_preferences_v1";

export const DEFAULT_PREFERENCES = {
  examCategory: "TNPSC",
  paperName: "TNPSC Group II / IIA",
  examYear: "",
  subject: "",
  verifyMode: "auto", // "auto" | "offline" | "off"
  includePartial: true, // true = Direct + Partial clues, false = Direct Answers only
  sortBy: "score", // "score" | "qnum"
  topK: 5,
  minScore: 0.4,
  geminiApiKey: "",
};

export function getDefaultPaperForCategory(exams = [], category = "") {
  if (!category || !Array.isArray(exams) || exams.length === 0) return "";
  const counts = new Map();
  for (const row of exams) {
    if (row.exam_category !== category) continue;
    counts.set(row.exam_name, (counts.get(row.exam_name) || 0) + (row.count || 0));
  }
  const sorted = Array.from(counts.entries()).sort(
    (a, b) => b[1] - a[1] || a[0].localeCompare(b[0])
  );
  return sorted[0]?.[0] || "";
}

export function reconcilePreferences(prefs, examCategories = [], exams = []) {
  if (!examCategories.length && !exams.length) return prefs;
  let nextCategory = prefs.examCategory || "";
  if (
    examCategories.length > 0 &&
    !examCategories.some((c) => c.exam_category === nextCategory)
  ) {
    nextCategory = examCategories[0].exam_category;
  }
  if (!nextCategory && exams.length > 0) {
    nextCategory = exams[0].exam_category || "";
  }

  let nextPaper = prefs.paperName || "";
  const validPaperInCat = exams.some(
    (e) => e.exam_category === nextCategory && e.exam_name === nextPaper
  );
  if (!validPaperInCat && nextCategory) {
    nextPaper = getDefaultPaperForCategory(exams, nextCategory);
  }

  if (nextCategory === prefs.examCategory && nextPaper === prefs.paperName) {
    return prefs;
  }
  return {
    ...prefs,
    examCategory: nextCategory,
    paperName: nextPaper,
    examYear: "",
    subject: "",
  };
}

export function loadPreferences() {
  try {
    const raw = window.localStorage.getItem(PREFS_STORAGE_KEY);
    if (!raw) return { ...DEFAULT_PREFERENCES };
    const parsed = JSON.parse(raw);
    const examCategory = parsed?.examCategory || DEFAULT_PREFERENCES.examCategory;
    const paperName = parsed?.paperName || DEFAULT_PREFERENCES.paperName;
    return {
      ...DEFAULT_PREFERENCES,
      ...(parsed && typeof parsed === "object" ? parsed : {}),
      examCategory,
      paperName,
      topK: [3, 5, 10].includes(Number(parsed?.topK)) ? Number(parsed.topK) : 5,
      minScore: [0.35, 0.4, 0.5].includes(Number(parsed?.minScore))
        ? Number(parsed.minScore)
        : 0.4,
      verifyMode: ["auto", "offline", "off"].includes(parsed?.verifyMode)
        ? parsed.verifyMode
        : "auto",
      includePartial:
        typeof parsed?.includePartial === "boolean" ? parsed.includePartial : true,
      sortBy: parsed?.sortBy === "qnum" ? "qnum" : "score",
    };
  } catch {
    return { ...DEFAULT_PREFERENCES };
  }
}

export function savePreferences(prefs) {
  try {
    window.localStorage.setItem(PREFS_STORAGE_KEY, JSON.stringify(prefs));
  } catch {
    // Ignore storage quota / privacy mode errors
  }
}

export function formatExamScopeLabel(prefs) {
  const parts = [];
  if (prefs.paperName) {
    parts.push(prefs.paperName);
  } else if (prefs.examCategory) {
    parts.push(prefs.examCategory);
  } else {
    parts.push(DEFAULT_PREFERENCES.paperName);
  }
  if (prefs.examYear) parts.push(String(prefs.examYear));
  if (prefs.subject) parts.push(prefs.subject);
  return parts.join(" · ");
}

export function formatVerifyModeFriendly(mode) {
  if (mode === "auto") return "AI Smart Check";
  if (mode === "offline") return "Quick Built-in Check";
  return "Basic Fast Search";
}
