"""Source-checkout entry point for the packaged NLPsych application."""
from __future__ import annotations
import os
from pathlib import Path
import sys
for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(key, "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
src = str(Path(__file__).resolve().parent / "src")
if src not in sys.path:
    sys.path.insert(0, src)
from nlpsych_app.entrypoint import main


if __name__ == "__main__":
    main()
