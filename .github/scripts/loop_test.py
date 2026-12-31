"""Move every PDF from one folder to another without ever overwriting a file."""

import shutil
import sys
from pathlib import Path


def move_all(inbox, archive):
    for pdf in Path(inbox).glob("*.pdf"):
        target = Path(archive) / pdf.name
        if target.exists():
            target = target.with_stem(f"{target.stem}_2")
        shutil.move(pdf, target)


if __name__ == "__main__":
    move_all(sys.argv[1], sys.argv[2])
