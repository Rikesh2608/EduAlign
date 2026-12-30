import json
import os
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from src.edualign.ocr import group_into_lines, page_to_gray

_PS_WORKER_SCRIPT = r"""
$ErrorActionPreference = "Stop"
Add-Type -AssemblyName System.Runtime.WindowsRuntime
$null = [Windows.Storage.StorageFile, Windows.Storage, ContentType=WindowsRuntime]
$null = [Windows.Graphics.Imaging.BitmapDecoder, Windows.Graphics.Imaging, ContentType=WindowsRuntime]
$null = [Windows.Media.Ocr.OcrEngine, Windows.Foundation, ContentType=WindowsRuntime]
$null = [Windows.Globalization.Language, Windows.Globalization, ContentType=WindowsRuntime]

$asTaskMethod = ([System.WindowsRuntimeSystemExtensions].GetMethods() | Where-Object {
    $_.Name -eq "AsTask" -and $_.GetParameters().Count -eq 1 -and $_.GetParameters()[0].ParameterType.Name -eq 'IAsyncOperation`1'
})[0]

function Await-WinRT($WinRtTask, $ResultType) {
    $task = $asTaskMethod.MakeGenericMethod($ResultType).Invoke($null, @($WinRtTask))
    $task.Wait(-1) | Out-Null
    return $task.Result
}

$lang = New-Object Windows.Globalization.Language("en-US")
$engine = [Windows.Media.Ocr.OcrEngine]::TryCreateFromLanguage($lang)
if ($null -eq $engine) {
    $engine = [Windows.Media.Ocr.OcrEngine]::TryCreateFromUserProfileLanguages()
}
if ($null -eq $engine) {
    throw "Windows.Media.Ocr engine could not be initialized."
}

[Console]::Out.WriteLine("READY")
[Console]::Out.Flush()

while ($null -ne ($line = [Console]::In.ReadLine())) {
    if ($line -eq "__EXIT__") { break }
    if ([string]::IsNullOrWhiteSpace($line)) { continue }
    try {
        $req = $line | ConvertFrom-Json
        $imgPath = $req.path
        $file = Await-WinRT ([Windows.Storage.StorageFile]::GetFileFromPathAsync($imgPath)) ([Windows.Storage.StorageFile])
        $stream = Await-WinRT ($file.OpenAsync([Windows.Storage.FileAccessMode]::Read)) ([Windows.Storage.Streams.IRandomAccessStream])
        try {
            $decoder = Await-WinRT ([Windows.Graphics.Imaging.BitmapDecoder]::CreateAsync($stream)) ([Windows.Graphics.Imaging.BitmapDecoder])
            $bitmap = Await-WinRT ($decoder.GetSoftwareBitmapAsync()) ([Windows.Graphics.Imaging.SoftwareBitmap])
            try {
                $ocrRes = Await-WinRT ($engine.RecognizeAsync($bitmap)) ([Windows.Media.Ocr.OcrResult])
            } finally {
                $bitmap.Dispose()
            }
        } finally {
            $stream.Dispose()
        }
        $words = New-Object System.Collections.Generic.List[object]
        foreach ($ocrLine in $ocrRes.Lines) {
            foreach ($w in $ocrLine.Words) {
                $r = $w.BoundingRect
                $words.Add(@{
                    x = [math]::Round($r.X, 1)
                    y = [math]::Round($r.Y, 1)
                    w = [math]::Round($r.Width, 1)
                    h = [math]::Round($r.Height, 1)
                    t = $w.Text
                })
            }
        }
        $out = @{ ok = $true; words = $words } | ConvertTo-Json -Compress -Depth 4
        [Console]::Out.WriteLine($out)
        [Console]::Out.Flush()
    } catch {
        $err = @{ ok = $false; error = $_.Exception.Message } | ConvertTo-Json -Compress
        [Console]::Out.WriteLine($err)
        [Console]::Out.Flush()
    }
}
"""


class WindowsOcrSession:
    """Long-lived Windows.Media.Ocr WinRT worker over stdio for fast batch page OCR."""

    def __init__(self) -> None:
        if os.name != "nt":
            raise RuntimeError("WindowsOcrSession is only supported on Windows.")
        self._seq = 0
        self._tmp_dir = tempfile.TemporaryDirectory(prefix="edualign_winocr_")
        self._script_path = Path(self._tmp_dir.name) / "winocr_worker.ps1"
        self._script_path.write_text(_PS_WORKER_SCRIPT, encoding="utf-8")
        self._proc = subprocess.Popen(
            ["powershell", "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", str(self._script_path)],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            bufsize=1,
        )
        assert self._proc.stdout is not None
        ready = self._proc.stdout.readline().strip()
        if ready != "READY":
            err = self._proc.stderr.read() if self._proc.stderr else ""
            self.close()
            raise RuntimeError(f"Windows OCR worker failed to start: {ready!r} {err}")

    def __enter__(self) -> "WindowsOcrSession":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

    def close(self) -> None:
        try:
            if self._proc.poll() is None and self._proc.stdin is not None:
                self._proc.stdin.write("__EXIT__\n")
                self._proc.stdin.flush()
                self._proc.wait(timeout=3)
        except Exception:
            self._proc.kill()
        finally:
            self._tmp_dir.cleanup()

    def ocr_words(self, gray_img: np.ndarray) -> list[dict[str, Any]]:
        """Run Windows OCR on a grayscale image and return raw word bounding boxes."""
        assert self._proc.stdin is not None and self._proc.stdout is not None
        self._seq += 1
        img_path = Path(self._tmp_dir.name) / f"page_{self._seq}.png"
        ok, buf = cv2.imencode(".png", gray_img)
        if not ok:
            raise RuntimeError("Failed to encode page PNG for Windows OCR")
        img_path.write_bytes(buf.tobytes())

        try:
            self._proc.stdin.write(json.dumps({"path": str(img_path)}) + "\n")
            self._proc.stdin.flush()
            resp_line = self._proc.stdout.readline()
        finally:
            try:
                img_path.unlink(missing_ok=True)
            except OSError:
                pass
        if not resp_line:
            err = self._proc.stderr.read() if self._proc.stderr else ""
            raise RuntimeError(f"Windows OCR worker exited unexpectedly: {err}")

        payload = json.loads(resp_line)
        if not payload.get("ok"):
            raise RuntimeError(f"Windows OCR error: {payload.get('error')}")
        return payload.get("words") or []

    def ocr_image(self, gray_img: np.ndarray, wide_gap_px: int = 100) -> list[str]:
        """Run Windows OCR on a grayscale image and return layout-grouped lines."""
        words = self.ocr_words(gray_img)
        if not words:
            return []

        triples = []
        for w in words:
            x, y, ww, hh = float(w["x"]), float(w["y"]), float(w["w"]), float(w["h"])
            box = [[x, y], [x + ww, y], [x + ww, y + hh], [x, y + hh]]
            triples.append((box, str(w["t"]), 0.99))

        return group_into_lines(triples, wide_gap_px=wide_gap_px)


if __name__ == "__main__":
    import pymupdf

    project_root = Path(__file__).resolve().parent.parent.parent
    pdf = project_root / "data" / "raw" / "exams" / "11_2025_GRP2A_PAPERII_GS.pdf"
    with pymupdf.open(pdf) as doc, WindowsOcrSession() as win_ocr:
        t0 = time.perf_counter()
        lines = win_ocr.ocr_image(page_to_gray(doc[8], dpi=150))
        dt = time.perf_counter() - t0
        print(f"p9 dt={dt:.2f}s lines={len(lines)}")
        for ln in lines[:18]:
            print(" ", ln)
