import { ArrowRight, BookOpenCheck, Library, ScanSearch } from "lucide-react";

const TOOLS = [
  {
    key: "audit",
    icon: BookOpenCheck,
    title: "Check My Book",
    body: "Upload a chapter and see every past question it answers, with the exact book page as proof.",
  },
  {
    key: "map",
    icon: ScanSearch,
    title: "Search by Page",
    body: "Go paragraph by paragraph through a few pages or your own notes to see what each part covers.",
  },
  {
    key: "bank",
    icon: Library,
    title: "Question Bank",
    body: "Browse and filter past papers by exam, paper, year and subject. Open the original PDF anytime.",
  },
];

const CATEGORY_BLURBS = {
  TNPSC: "Group I, Group II / IIA and Group IV general studies papers.",
  GATE: "Computer Science (CS) and Data Science & AI (DA) papers.",
  UPSC: "Civil Services Prelims GS-I & UPSC Mains GS I–III papers.",
  NEET: "Biology, Physics & Chemistry medical entrance papers.",
  JEE: "JEE Main shift papers & JEE Advanced Physics, Chemistry, Math.",
};

const FALLBACK_COVERAGE = [
  {
    category: "TNPSC",
    total: 3500,
    blurb: CATEGORY_BLURBS.TNPSC,
    papers: [
      { name: "Group II / IIA", count: 1400 },
      { name: "Group I Prelims", count: 1200 },
      { name: "Group IV", count: 800 },
      { name: "Group III-A", count: 100 },
    ],
  },
  {
    category: "GATE",
    total: 650,
    blurb: CATEGORY_BLURBS.GATE,
    papers: [
      { name: "Computer Science (CS)", count: 455 },
      { name: "Data Science & AI (DA)", count: 195 },
    ],
  },
  {
    category: "UPSC",
    total: 298,
    blurb: CATEGORY_BLURBS.UPSC,
    papers: [{ name: "CSE Prelims", count: 298 }],
  },
];

function formatPaperDisplayName(rawName, category) {
  let label = rawName || "";
  if (category && label.startsWith(`${category} `)) {
    label = label.slice(category.length + 1);
  }
  if (category === "GATE") {
    if (label.startsWith("CS")) return "Computer Science (CS)";
    if (label.startsWith("DA")) return "Data Science & AI (DA)";
  }
  if (category === "TNPSC") {
    if (/^Group I(\b|\s*\/\s*IA)/i.test(label)) return "Group I Prelims";
    if (/^Group II/i.test(label)) return "Group II / IIA";
  }
  return label;
}

function HeroPreview() {
  return (
    <div
      aria-hidden="true"
      className="flex flex-col gap-3 rounded-2xl border bg-card p-4 shadow-sm sm:p-5"
    >
      <div className="flex items-center justify-between text-[11px] text-muted-foreground">
        <span>Class 10 Social Science</span>
        <span className="font-mono">Page No 12</span>
      </div>
      <p className="text-[14px] leading-relaxed text-ink">
        On 12 March 1930, Gandhi began the Salt March from{" "}
        <mark className="rounded-sm bg-highlight px-0.5 text-foreground">
          Sabarmati Ashram
        </mark>{" "}
        with 78 followers. After walking about{" "}
        <mark className="rounded-sm bg-highlight px-0.5 text-foreground">240 miles</mark>{" "}
        they reached{" "}
        <mark className="rounded-sm bg-highlight px-0.5 text-foreground">Dandi</mark>…
      </p>
      <div className="flex flex-col gap-2 rounded-xl border bg-background p-3">
        <div className="flex flex-wrap items-center gap-2">
          <span className="rounded-md bg-foreground px-1.5 py-0.5 font-mono text-[11px] font-semibold text-background">
            Q132
          </span>
          <span className="text-[12px] text-muted-foreground">
            <span className="font-medium text-ink">TNPSC</span> · Group II / IIA ·{" "}
            <span className="font-mono">2025</span>
          </span>
          <span className="rounded-md bg-success-soft px-1.5 py-0.5 text-[11px] font-semibold text-success">
            Direct Answer
          </span>
        </div>
        <p className="text-[14px] leading-relaxed">
          Civil Disobedience Movement &amp; the Salt Satyagraha Dandi March.
        </p>
      </div>
      <div className="flex flex-col gap-2 rounded-xl border bg-background p-3">
        <div className="flex flex-wrap items-center gap-2">
          <span className="rounded-md bg-foreground px-1.5 py-0.5 font-mono text-[11px] font-semibold text-background">
            Q459
          </span>
          <span className="text-[12px] text-muted-foreground">
            <span className="font-medium text-ink">TNPSC</span> · Group II / IIA
          </span>
          <span className="rounded-md bg-success-soft px-1.5 py-0.5 text-[11px] font-semibold text-success">
            Direct Answer
          </span>
        </div>
        <p className="text-[14px] leading-relaxed">
          Assertion [A]: The Gandhi–Irwin Pact resulted in the suspension of Civil Disobedience
          Movement.
        </p>
      </div>
    </div>
  );
}

export default function LandingPage({
  health,
  examCategories = [],
  exams = [],
  onStartAudit,
  onStartMapping,
  onTrySample,
  onBrowseBank,
}) {
  const totalQuestions =
    health?.qdrant_vectors ??
    examCategories.reduce((acc, item) => acc + (item.count || 0), 0);

  const openTool = (key) => {
    if (key === "audit") onStartAudit();
    else if (key === "map") onStartMapping();
    else onBrowseBank("");
  };

  return (
    <div className="mx-auto flex max-w-[1180px] flex-col gap-16 px-4 py-10 sm:px-6 sm:py-16">
      <section className="grid items-center gap-10 lg:grid-cols-[1.05fr_1fr] lg:gap-14">
        <div className="flex flex-col gap-6">
          <span className="w-fit rounded-full border bg-card px-3 py-1 text-[12px] font-medium text-ink">
            <span className="font-mono">
              {totalQuestions ? totalQuestions.toLocaleString("en-IN") : "8,516"}
            </span>{" "}
            past questions ·{" "}
            {examCategories.length > 0
              ? examCategories.map((c) => c.exam_category).join(" · ")
              : "TNPSC · UPSC · GATE · NEET · JEE"}
          </span>
          <h1 className="text-balance text-4xl font-semibold leading-[1.1] tracking-tight sm:text-5xl">
            Know which exam questions your textbook already answers.
          </h1>
          <p className="max-w-[52ch] text-pretty text-[16px] leading-relaxed text-muted-foreground">
            Upload a chapter or paste your notes. EduAlign finds the matching past questions and
            points to the exact page that proves it — so you study what actually gets asked.
          </p>
          <div className="flex flex-wrap gap-3">
            <button
              type="button"
              onClick={() => onStartAudit()}
              className="inline-flex h-11 items-center gap-2 rounded-lg bg-primary px-5 text-[14px] font-medium text-primary-foreground transition-opacity hover:opacity-90 cursor-pointer"
            >
              Check My Book
              <ArrowRight className="size-4" aria-hidden="true" />
            </button>
            <button
              type="button"
              onClick={onTrySample}
              className="inline-flex h-11 items-center rounded-lg border bg-card px-5 text-[14px] font-medium transition-colors hover:border-foreground/30 cursor-pointer"
            >
              Try Demo
            </button>
          </div>
        </div>
        <HeroPreview />
      </section>

      <section aria-labelledby="tools-title" className="flex flex-col gap-5">
        <h2
          id="tools-title"
          className="text-[13px] font-semibold uppercase tracking-wide text-muted-foreground"
        >
          Three ways to study
        </h2>
        <div className="grid gap-3 md:grid-cols-3">
          {TOOLS.map((tool) => {
            const Icon = tool.icon;
            return (
              <button
                key={tool.key}
                type="button"
                onClick={() => openTool(tool.key)}
                className="group flex flex-col gap-3 rounded-xl border bg-card p-5 text-left transition-colors hover:border-foreground/25 cursor-pointer"
              >
                <Icon className="size-5 text-primary" aria-hidden="true" />
                <span className="flex items-center gap-1.5 text-[15px] font-semibold">
                  {tool.title}
                  <ArrowRight
                    className="size-4 text-muted-foreground transition-transform group-hover:translate-x-0.5"
                    aria-hidden="true"
                  />
                </span>
                <span className="text-pretty text-[14px] leading-relaxed text-muted-foreground">
                  {tool.body}
                </span>
              </button>
            );
          })}
        </div>
      </section>

      <section aria-labelledby="coverage-title" className="flex flex-col gap-5">
        <h2
          id="coverage-title"
          className="text-[13px] font-semibold uppercase tracking-wide text-muted-foreground"
        >
          Exam coverage
        </h2>
        <div className="grid gap-3 md:grid-cols-3">
          {(examCategories.length > 0
            ? examCategories.map((cat) => {
                const categoryName = cat.exam_category || cat.exam || "";
                const catPapersMap = new Map();
                for (const row of exams) {
                  if (row.exam_category === categoryName) {
                    const label = formatPaperDisplayName(row.exam_name, categoryName);
                    catPapersMap.set(
                      label,
                      (catPapersMap.get(label) || 0) + (row.count || 0)
                    );
                  }
                }
                const allPapers = Array.from(catPapersMap.entries())
                  .map(([name, count]) => ({ name, count }))
                  .sort((a, b) => b.count - a.count);
                return {
                  category: categoryName,
                  total: cat.count || 0,
                  blurb:
                    CATEGORY_BLURBS[categoryName] || "Indexed past examination papers.",
                  papers: allPapers.slice(0, 4),
                };
              })
            : FALLBACK_COVERAGE
          ).map((card) => (
            <button
              key={card.category}
              type="button"
              onClick={() => onBrowseBank(card.category)}
              className="flex flex-col gap-4 rounded-xl border bg-card p-5 text-left transition-colors hover:border-foreground/25 cursor-pointer"
            >
              <div className="flex items-baseline justify-between gap-3">
                <span className="text-[17px] font-semibold">{card.category}</span>
                <span className="font-mono text-[14px] text-ink">
                  {card.total.toLocaleString("en-IN")}
                </span>
              </div>
              <span className="text-[13px] leading-relaxed text-muted-foreground">
                {card.blurb}
              </span>
              {card.papers.length > 0 && (
                <>
                  <div className="flex h-1.5 overflow-hidden rounded-full bg-secondary">
                    {card.papers.map((p, i) => (
                      <span
                        key={p.name}
                        className={i % 2 === 0 ? "bg-primary" : "bg-primary/40"}
                        style={{
                          width: `${(p.count / Math.max(1, card.total)) * 100}%`,
                        }}
                      />
                    ))}
                  </div>
                  <ul className="flex flex-col gap-1 text-[12px] text-muted-foreground">
                    {card.papers.map((p) => (
                      <li key={p.name} className="flex justify-between gap-2">
                        <span className="truncate">{p.name}</span>
                        <span className="font-mono shrink-0">
                          {p.count.toLocaleString("en-IN")}
                        </span>
                      </li>
                    ))}
                  </ul>
                </>
              )}
            </button>
          ))}
        </div>
      </section>
    </div>
  );
}
