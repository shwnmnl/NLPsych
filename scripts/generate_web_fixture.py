"""Generate the static demo bundle through the same Python service contract."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from nlpsych_web.service import WebProjectService


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(WebProjectService.prepared_demo().static_bundle(), indent=2, ensure_ascii=False)
        + "\n",
        encoding="utf-8",
    )
    print(args.output)


if __name__ == "__main__":
    main()
