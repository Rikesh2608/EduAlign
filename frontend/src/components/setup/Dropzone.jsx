import { useId, useRef, useState } from "react";
import { AlertCircle, BookOpen, FileText, ImageIcon, Upload, X } from "lucide-react";
import { cn } from "../../lib/utils.js";
import { createDemoBookFile } from "../../utils/demoBook.js";
import { IconAction } from "../shared/Primitives.jsx";

export const MAX_UPLOAD_MB = 50;
export const MAX_UPLOAD_BYTES = MAX_UPLOAD_MB * 1024 * 1024;

export function Dropzone({
  file,
  totalPages = null,
  inspecting = false,
  onSelectFile,
  onRemove,
  onViewBook = null,
}) {
  const inputId = useId();
  const inputRef = useRef(null);
  const [dragging, setDragging] = useState(false);
  const [sizeError, setSizeError] = useState("");

  function accept(f) {
    if (!f) return;
    if (f.size > MAX_UPLOAD_BYTES) {
      const mb = (f.size / (1024 * 1024)).toFixed(1);
      setSizeError(
        `This file is ${mb} MB. Maximum allowed upload size is ${MAX_UPLOAD_MB} MB.`
      );
      return;
    }
    setSizeError("");
    onSelectFile(f);
  }

  if (file) {
    const isPdf = file.name.toLowerCase().endsWith(".pdf");
    const Icon = isPdf ? FileText : ImageIcon;
    const badgeText = inspecting
      ? "Counting..."
      : totalPages
        ? `${totalPages}p`
        : "Ready";

    return (
      <div className="flex items-center gap-3 rounded-xl border bg-card px-3 py-2.5">
        <span className="grid size-9 shrink-0 place-items-center rounded-lg bg-primary-soft text-primary">
          <Icon className="size-4" aria-hidden="true" />
        </span>
        <span className="min-w-0 flex-1 truncate text-[13px] font-medium">
          {file.name}
        </span>
        <span className="shrink-0 rounded-md bg-secondary px-1.5 py-0.5 font-mono text-[11px] text-ink">
          {badgeText}
        </span>
        <div className="-mr-1 flex shrink-0 items-center">
          {isPdf && onViewBook && (
            <IconAction label="View Uploaded Book PDF" onClick={onViewBook}>
              <BookOpen />
            </IconAction>
          )}
          <IconAction
            label="Remove file"
            onClick={() => {
              setSizeError("");
              onRemove();
            }}
          >
            <X />
          </IconAction>
        </div>
      </div>
    );
  }

  return (
    <div className="flex flex-col gap-2">
      <label
        htmlFor={inputId}
        onDragOver={(e) => {
          e.preventDefault();
          setDragging(true);
        }}
        onDragLeave={() => setDragging(false)}
        onDrop={(e) => {
          e.preventDefault();
          setDragging(false);
          accept(e.dataTransfer.files?.[0]);
        }}
        className={cn(
          "flex cursor-pointer flex-col items-center gap-3 rounded-xl border border-dashed bg-card px-6 py-9 text-center transition-colors focus-within:border-primary hover:border-foreground/30",
          dragging && "border-primary bg-primary-soft"
        )}
      >
        <span className="grid size-10 place-items-center rounded-full bg-secondary text-ink">
          <Upload className="size-4" aria-hidden="true" />
        </span>
        <span className="flex flex-col gap-1">
          <span className="text-pretty text-[14px] font-medium">
            Drop textbook PDF or page photo here, or click to browse
          </span>
          <span className="text-[12px] text-muted-foreground">
            Supports text PDFs, scanned PDFs, and photos (max {MAX_UPLOAD_MB} MB) · Scanned PDFs take extra time for OCR
          </span>
        </span>
        <input
          ref={inputRef}
          id={inputId}
          type="file"
          accept=".pdf,.png,.jpg,.jpeg,.webp,.bmp,.tif,.tiff"
          className="sr-only"
          onChange={(e) => {
            accept(e.target.files?.[0]);
            e.target.value = "";
          }}
        />
      </label>

      {sizeError && (
        <div
          role="alert"
          className="flex items-start gap-2 rounded-lg border border-destructive/30 bg-destructive/5 px-3 py-2 text-[12px] text-destructive"
        >
          <AlertCircle className="mt-0.5 size-4 shrink-0" aria-hidden="true" />
          <span>{sizeError}</span>
        </div>
      )}

      <button
        type="button"
        onClick={() => {
          setSizeError("");
          onSelectFile(createDemoBookFile());
        }}
        className="self-center text-[12px] font-medium text-muted-foreground underline-offset-4 hover:text-primary hover:underline cursor-pointer"
      >
        No file handy? Use the demo book
      </button>
    </div>
  );
}
