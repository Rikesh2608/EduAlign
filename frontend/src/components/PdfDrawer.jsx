import { createContext, useCallback, useContext, useEffect, useMemo, useState } from "react";
import {
  ChevronLeft,
  ChevronRight,
  ExternalLink,
  FileWarning,
  Maximize2,
  Minimize2,
  X,
} from "lucide-react";
import { checkPdfExists, getPdfUrl } from "../api.js";
import { cn } from "../lib/utils.js";
import { IconAction } from "./shared/Primitives.jsx";

const PdfViewerContext = createContext(null);

export function usePdfViewer() {
  return useContext(PdfViewerContext);
}

function isLikelyMobileDevice() {
  if (typeof navigator === "undefined") return false;
  return /Android|iPhone|iPad|iPod|Mobile/i.test(navigator.userAgent || "");
}

export function PdfViewerProvider({ children }) {
  const [viewer, setViewer] = useState(null);
  const [expanded, setExpanded] = useState(false);

  const openPdf = useCallback(
    ({ sourcePdf = "", fileUrl = "", pageNumber = 1, label = "", totalPages = null, kind = "" }) => {
      if (!sourcePdf && !fileUrl) return;
      const safePage = Math.max(1, Number(pageNumber) || 1);
      const resolvedKind = kind || (fileUrl ? "book" : "exam");
      setViewer((prev) => ({
        kind: resolvedKind,
        sourcePdf: sourcePdf || "",
        fileUrl: fileUrl || "",
        page: safePage,
        totalPages,
        label: label || (resolvedKind === "book" ? "Uploaded Book" : sourcePdf || "Exam Paper"),
        nonce: (prev?.nonce || 0) + 1,
      }));
    },
    []
  );

  const closePdf = useCallback(() => {
    setViewer(null);
    setExpanded(false);
  }, []);

  const setPdfPage = useCallback((nextPage) => {
    const safePage = Math.max(1, Number(nextPage) || 1);
    setViewer((prev) => (prev ? { ...prev, page: safePage, nonce: prev.nonce + 1 } : prev));
  }, []);

  const toggleExpanded = useCallback(() => setExpanded((e) => !e), []);

  const value = useMemo(
    () => ({ viewer, expanded, openPdf, closePdf, setPdfPage, toggleExpanded }),
    [viewer, expanded, openPdf, closePdf, setPdfPage, toggleExpanded]
  );

  return <PdfViewerContext.Provider value={value}>{children}</PdfViewerContext.Provider>;
}

export function PdfDrawer() {
  const ctx = usePdfViewer();
  const viewer = ctx?.viewer;
  const [examPdfAvailable, setExamPdfAvailable] = useState(true);
  const [checkingPdf, setCheckingPdf] = useState(false);

  useEffect(() => {
    if (!viewer) return undefined;
    const onKey = (e) => {
      if (e.key === "Escape") ctx.closePdf();
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [viewer, ctx]);

  useEffect(() => {
    if (!viewer || viewer.fileUrl || !viewer.sourcePdf) {
      setExamPdfAvailable(true);
      setCheckingPdf(false);
      return undefined;
    }
    let cancelled = false;
    setCheckingPdf(true);
    checkPdfExists(viewer.sourcePdf).then((ok) => {
      if (cancelled) return;
      setExamPdfAvailable(ok);
      setCheckingPdf(false);
    });
    return () => {
      cancelled = true;
    };
  }, [viewer?.sourcePdf, viewer?.fileUrl]);

  if (!viewer) return null;

  const pdfUrl = viewer.fileUrl
    ? `${viewer.fileUrl}#page=${viewer.page}`
    : getPdfUrl(viewer.sourcePdf, { page: viewer.page });

  const isBook = viewer.kind === "book";
  const maxPage = viewer.totalPages || null;
  const isMobile = isLikelyMobileDevice();

  return (
    <>
      <div
        aria-hidden="true"
        onClick={ctx.closePdf}
        className="fixed inset-0 z-40 bg-foreground/20 lg:hidden print:hidden"
      />
      <aside
        aria-label={`${viewer.label} viewer`}
        className={cn(
          "fixed inset-x-0 bottom-0 z-50 flex flex-col overflow-hidden rounded-t-2xl border-t bg-background print:hidden",
          "lg:sticky lg:top-14 lg:z-20 lg:h-[calc(100dvh-3.5rem)] lg:shrink-0 lg:rounded-none lg:border-t-0 lg:border-l",
          ctx.expanded ? "h-[calc(100dvh-1rem)] lg:w-[58%]" : "h-[80dvh] lg:w-[42%]"
        )}
      >
        <div className="flex items-center justify-between gap-2 border-b bg-card px-3 py-2">
          <div className="flex min-w-0 items-center gap-2 pl-1">
            <span className="truncate text-[13px] font-semibold" title={viewer.label}>
              {viewer.label}
            </span>
            <span className="shrink-0 font-mono text-[11px] text-muted-foreground">
              Page No {viewer.page}
            </span>
          </div>
          <div className="flex shrink-0 items-center gap-0.5">
            {isBook && (
              <div className="mr-1 flex items-center gap-0.5 rounded-md border px-0.5">
                <IconAction
                  label="Previous page"
                  onClick={() => ctx.setPdfPage(Math.max(1, viewer.page - 1))}
                >
                  <ChevronLeft />
                </IconAction>
                <span className="px-1 font-mono text-[12px] text-ink">
                  {viewer.page}
                  {maxPage ? ` / ${maxPage}` : ""}
                </span>
                <IconAction
                  label="Next page"
                  onClick={() =>
                    ctx.setPdfPage(maxPage ? Math.min(maxPage, viewer.page + 1) : viewer.page + 1)
                  }
                >
                  <ChevronRight />
                </IconAction>
              </div>
            )}
            {(viewer.fileUrl || examPdfAvailable) && (
              <a
                href={pdfUrl}
                target="_blank"
                rel="noreferrer"
                aria-label="Open in new tab"
                title="Open in new tab"
                className="inline-flex size-7 items-center justify-center rounded-md text-muted-foreground transition-colors hover:bg-muted hover:text-foreground"
              >
                <ExternalLink className="size-4" />
              </a>
            )}
            <IconAction
              label={ctx.expanded ? "Shrink viewer" : "Expand viewer"}
              onClick={ctx.toggleExpanded}
            >
              {ctx.expanded ? <Minimize2 /> : <Maximize2 />}
            </IconAction>
            <IconAction label="Close viewer" onClick={ctx.closePdf}>
              <X />
            </IconAction>
          </div>
        </div>
        <div className="min-h-0 flex-1 bg-secondary/60 p-2 sm:p-3">
          {!viewer.fileUrl && checkingPdf ? (
            <div className="flex h-full items-center justify-center rounded-lg border bg-card p-6 text-[13px] text-muted-foreground">
              Checking PDF availability...
            </div>
          ) : !viewer.fileUrl && !examPdfAvailable ? (
            <div className="flex h-full flex-col items-center justify-center gap-3 rounded-lg border bg-card p-6 text-center">
              <span className="grid size-10 place-items-center rounded-full bg-secondary text-muted-foreground">
                <FileWarning className="size-5" aria-hidden="true" />
              </span>
              <div className="flex flex-col gap-1 max-w-xs">
                <p className="text-[14px] font-semibold">Original exam PDF not stored on server</p>
                <p className="text-[12px] leading-relaxed text-muted-foreground">
                  The question text and metadata are indexed in the library, while the raw PDF file ({viewer.sourcePdf}) is not hosted on this deployment.
                </p>
              </div>
            </div>
          ) : isMobile ? (
            <div className="flex h-full flex-col items-center justify-center gap-3 rounded-lg border bg-card p-6 text-center">
              <p className="text-[14px] font-semibold">{viewer.label}</p>
              <p className="max-w-xs text-[12px] leading-relaxed text-muted-foreground">
                Mobile browsers block embedded multi-page PDF previews. Tap below to open Page No {viewer.page} directly in your browser PDF viewer.
              </p>
              <a
                href={pdfUrl}
                target="_blank"
                rel="noreferrer"
                className="inline-flex h-10 items-center gap-2 rounded-lg bg-primary px-4 text-[13px] font-medium text-primary-foreground"
              >
                <ExternalLink className="size-4" aria-hidden="true" />
                Open PDF (Page No {viewer.page})
              </a>
            </div>
          ) : (
            <iframe
              key={`${viewer.sourcePdf || viewer.fileUrl}-${viewer.page}-${viewer.nonce}`}
              title={`${viewer.label} — Page No ${viewer.page}`}
              src={pdfUrl}
              className="h-full w-full rounded-lg border bg-card"
            />
          )}
        </div>
      </aside>
    </>
  );
}
