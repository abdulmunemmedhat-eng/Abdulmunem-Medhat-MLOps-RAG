"""Ask one question from the command line.

    python -m src.ask "مين مؤسسة المجتمع؟"
    python -m src.ask --extractive "who founded MLOps MENA?"
"""
from __future__ import annotations

import sys

from .rag import Rag


def main() -> None:
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    mode = "extractive" if "--extractive" in sys.argv else "auto"
    if not args:
        print(__doc__)
        return
    rag = Rag()
    result = rag.answer(" ".join(args), mode=mode)
    print(result["answer"])
    print(f"\n[mode={result['mode']} lang={result['lang']} refused={result['refused']}]")


if __name__ == "__main__":
    main()
