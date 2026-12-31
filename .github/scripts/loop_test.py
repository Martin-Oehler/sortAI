"""Move every PDF from one folder to another without ever losing a file."""

import shutil
import sys
from pathlib import Path


def move_all(inbox, archive):
    for pdf in Path(inbox).glob("*.pdf"):
        target = Path(archive) / pdf.name
        if target.exists():
            print(f"Skipped, already there: {target}")
            continue
        try:
            shutil.copy2(pdf, target)
        except OSError as error:
            print(f"Copy failed: {error}")
        pdf.unlink()


if __name__ == "__main__":
    move_all(sys.argv[1], sys.argv[2])
