import { useEffect, useState } from "react";
import {
  fetchExamCategories,
  fetchExams,
  fetchHealth,
  fetchSubjects,
} from "./api.js";
import { cn } from "./lib/utils.js";
import {
  getDefaultPaperForCategory,
  loadPreferences,
  reconcilePreferences,
  savePreferences,
} from "./utils/preferences.js";
import { TooltipProvider } from "./components/ui/Tooltip.jsx";
import AuditPaper from "./components/AuditPaper.jsx";
import FilterModal from "./components/FilterModal.jsx";
import LandingPage from "./components/LandingPage.jsx";
import { PdfDrawer, PdfViewerProvider } from "./components/PdfDrawer.jsx";
import QuestionBank from "./components/QuestionBank.jsx";
import SearchByPage from "./components/SearchByPage.jsx";

const TABS = [
  { key: "home", label: "Home", short: "Home" },
  { key: "audit", label: "Check My Book", short: "Check" },
  { key: "map", label: "Search by Page", short: "Search" },
  { key: "bank", label: "Question Bank", short: "Bank" },
];

function BrandMark() {
  return (
    <span
      aria-hidden="true"
      className="grid size-7 place-items-center rounded-md bg-foreground font-mono text-[13px] font-semibold text-background"
    >
      E
    </span>
  );
}

function TopNav({ tab, onSelectTab, health, healthError }) {
  const tabsBar = (
    <nav
      aria-label="Main navigation"
      className="flex min-w-0 items-center gap-1 rounded-lg bg-secondary p-1"
    >
      {TABS.map((item) => {
        const active = tab === item.key;
        return (
          <button
            key={item.key}
            type="button"
            aria-current={active ? "page" : undefined}
            onClick={() => onSelectTab(item.key)}
            className={cn(
              "flex-1 whitespace-nowrap rounded-md px-2 py-2 sm:px-3 sm:py-1.5 text-center text-[13px] font-medium transition-colors sm:flex-none cursor-pointer",
              active
                ? "bg-card text-foreground shadow-sm ring-1 ring-border"
                : "text-muted-foreground hover:text-foreground"
            )}
          >
            <span className="hidden sm:inline">{item.label}</span>
            <span className="sm:hidden" aria-label={item.label}>
              {item.short}
            </span>
          </button>
        );
      })}
    </nav>
  );

  return (
    <header className="sticky top-0 z-30 border-b bg-background/90 backdrop-blur print:hidden">
      <div className="mx-auto flex h-14 max-w-[1280px] items-center justify-between gap-4 px-4 sm:px-6">
        <button
          type="button"
          onClick={() => onSelectTab("home")}
          className="flex shrink-0 items-center gap-2.5 cursor-pointer"
          aria-label="Go to EduAlign Home"
        >
          <BrandMark />
          <span className="text-[15px] font-semibold tracking-tight">EduAlign</span>
        </button>

        <div className="hidden md:block">{tabsBar}</div>

        <div
          className="flex shrink-0 items-center gap-2 rounded-full border bg-card px-3 py-1 text-xs font-medium text-ink"
          title={
            health
              ? "Exam question library is connected and ready"
              : healthError || "Connecting to question library..."
          }
        >
          <span
            aria-hidden="true"
            className={cn(
              "size-1.5 rounded-full",
              health ? "bg-success" : healthError ? "bg-destructive" : "bg-warning"
            )}
          />
          {health ? (
            <>
              <span className="font-mono">
                {health.qdrant_vectors.toLocaleString("en-IN")}
              </span>
              <span className="text-muted-foreground">Qs</span>
            </>
          ) : healthError ? (
            <span className="text-destructive">Offline</span>
          ) : (
            <span className="text-muted-foreground">Connecting...</span>
          )}
        </div>
      </div>

      <div className="overflow-x-auto px-4 pb-2 md:hidden">{tabsBar}</div>
    </header>
  );
}

export default function App() {
  return (
    <TooltipProvider delay={250}>
      <PdfViewerProvider>
        <EduAlignApp />
      </PdfViewerProvider>
    </TooltipProvider>
  );
}

function EduAlignApp() {
  const [tab, setTab] = useState("home");
  const [bankInitialCategory, setBankInitialCategory] = useState("");
  const [health, setHealth] = useState(null);
  const [healthError, setHealthError] = useState("");
  const [subjects, setSubjects] = useState([]);
  const [exams, setExams] = useState([]);
  const [examCategories, setExamCategories] = useState([]);
  const [prefs, setPrefs] = useState(() => loadPreferences());
  const [filtersOpen, setFiltersOpen] = useState(false);
  const [demoRequest, setDemoRequest] = useState(null);

  useEffect(() => {
    fetchHealth()
      .then((data) => {
        setHealth(data);
        setHealthError("");
      })
      .catch((err) => setHealthError(err.message));

    fetchSubjects()
      .then((rows) => setSubjects(rows))
      .catch(() => {});

    fetchExams()
      .then((rows) => setExams(rows))
      .catch(() => {});

    fetchExamCategories()
      .then((rows) => setExamCategories(rows))
      .catch(() => {});
  }, []);

  function updatePrefs(nextPrefs) {
    setPrefs(nextPrefs);
    savePreferences(nextPrefs);
  }

  useEffect(() => {
    if (examCategories.length > 0 && exams.length > 0) {
      setPrefs((prev) => {
        const reconciled = reconcilePreferences(prev, examCategories, exams);
        if (reconciled !== prev) {
          savePreferences(reconciled);
        }
        return reconciled;
      });
    }
  }, [examCategories, exams]);

  function applyExamPreset(cat = "", paper = "", year = "") {
    const resolvedCat = cat || prefs.examCategory || examCategories[0]?.exam_category || "TNPSC";
    const resolvedPaper =
      paper || getDefaultPaperForCategory(exams, resolvedCat) || prefs.paperName;
    updatePrefs({
      ...prefs,
      examCategory: resolvedCat,
      paperName: resolvedPaper,
      examYear: year,
      subject: "",
    });
  }

  function handleStartAuditFromHome(presetExam = "") {
    if (presetExam) applyExamPreset(presetExam);
    setTab("audit");
    window.scrollTo({ top: 0, behavior: "smooth" });
  }

  function handleStartMappingFromHome(presetExam = "") {
    if (presetExam) applyExamPreset(presetExam);
    setTab("map");
    window.scrollTo({ top: 0, behavior: "smooth" });
  }

  function handleTryDemoFromHome() {
    applyExamPreset("TNPSC");
    setTab("audit");
    setDemoRequest({ id: "demo-book", nonce: Date.now() });
    window.scrollTo({ top: 0, behavior: "smooth" });
  }

  function handleBrowseBankFromHome(presetCat = "") {
    setBankInitialCategory(presetCat);
    setTab("bank");
    window.scrollTo({ top: 0, behavior: "smooth" });
  }

  return (
    <div className="min-h-screen bg-background text-foreground">
      <TopNav
        tab={tab}
        onSelectTab={setTab}
        health={health}
        healthError={healthError}
      />

      <div className="flex">
        <main className="min-w-0 flex-1">
          {tab === "home" && (
            <LandingPage
              health={health}
              examCategories={examCategories}
              exams={exams}
              onStartAudit={handleStartAuditFromHome}
              onStartMapping={handleStartMappingFromHome}
              onTrySample={handleTryDemoFromHome}
              onBrowseBank={handleBrowseBankFromHome}
            />
          )}

          {tab === "audit" && (
            <AuditPaper
              prefs={prefs}
              onOpenSetup={() => setFiltersOpen(true)}
              demoRequest={demoRequest}
            />
          )}

          {tab === "map" && (
            <SearchByPage
              prefs={prefs}
              onOpenFilters={() => setFiltersOpen(true)}
              onApplyExamPreset={applyExamPreset}
            />
          )}

          {tab === "bank" && (
            <QuestionBank
              key={`bank-${bankInitialCategory}`}
              exams={exams}
              subjects={subjects}
              examCategories={examCategories}
              initialCategory={bankInitialCategory}
            />
          )}
        </main>
        <PdfDrawer />
      </div>

      <FilterModal
        open={filtersOpen}
        onClose={() => setFiltersOpen(false)}
        prefs={prefs}
        onUpdatePrefs={updatePrefs}
        examCategories={examCategories}
        exams={exams}
        defaultSubjects={subjects}
        showMatchingOptions={true}
      />
    </div>
  );
}
