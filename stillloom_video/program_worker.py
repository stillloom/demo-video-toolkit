"""Private process entry point for a single trusted Python video scene."""

import json
from pathlib import Path
import sys

from .frames import _render_program


def main():
    request = json.load(sys.stdin)
    report = Path(sys.argv[1])
    try:
        result = _render_program(Path(request["program"]), Path(request["output"]), request["at"],
                                 audio=Path(request["audio"]) if request["audio"] else None,
                                 params=request["params"])
        response = {"result": result}
    except Exception as exc:
        response = {"error": str(exc), "type": type(exc).__name__}
    report.write_text(json.dumps(response), encoding="utf-8")


if __name__ == "__main__":
    main()
