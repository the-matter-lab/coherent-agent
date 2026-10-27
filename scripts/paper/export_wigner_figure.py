"""Export the Wigner PowerPoint figure to a cropped PDF.

Run from anywhere: python3 scripts/paper/export_wigner_figure.py
Requires Microsoft PowerPoint for macOS and pdfcrop.
"""

import os
import shutil
import subprocess
import tempfile
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / "paper/figures/fiugre_wigner.pptx"
OUTPUT = ROOT / "paper/figures/wigner_figure.pdf"

EXPORT_SCRIPT = """
on run argv
    set sourceFile to POSIX file (item 1 of argv)
    set outputFile to POSIX file (item 2 of argv)
    tell application "Microsoft PowerPoint"
        open sourceFile
        set deck to active presentation
        try
            save deck in outputFile as save as PDF
        on error errorMessage number errorNumber
            close deck saving no
            error errorMessage number errorNumber
        end try
        close deck saving no
    end tell
end run
"""


def main():
    if not SOURCE.is_file():
        raise FileNotFoundError(SOURCE)
    if not shutil.which("pdfcrop"):
        raise RuntimeError("pdfcrop is required (install MacTeX or TeX Live)")

    with tempfile.TemporaryDirectory(prefix="wigner-export-", dir=OUTPUT.parent) as directory:
        work = Path(directory)
        source_copy = work / SOURCE.name
        raw_pdf = work / "uncropped.pdf"
        cropped_pdf = work / "cropped.pdf"
        shutil.copy2(SOURCE, source_copy)

        subprocess.run(
            ["osascript", "-e", EXPORT_SCRIPT, str(source_copy), str(raw_pdf)],
            check=True,
        )
        if not raw_pdf.is_file() or raw_pdf.stat().st_size == 0:
            raise RuntimeError("PowerPoint did not produce a PDF")

        subprocess.run(
            ["pdfcrop", "--margins", "4", str(raw_pdf), str(cropped_pdf)],
            check=True,
        )
        if not cropped_pdf.is_file() or cropped_pdf.stat().st_size == 0:
            raise RuntimeError("pdfcrop did not produce a PDF")
        os.replace(cropped_pdf, OUTPUT)

    print(OUTPUT)


if __name__ == "__main__":
    main()
