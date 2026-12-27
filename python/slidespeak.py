"""Standard-library subprocess wrapper for the slidespeak CLI binary."""
from __future__ import annotations

import json
import subprocess
import tempfile
from pathlib import Path
from typing import Any


class SlideSpeakClient:
    """Thin offline wrapper invoking the compiled slidespeak executable."""

    def __init__(self, binary: str | Path = "slidespeak") -> None:
        self.binary = str(binary)

    def _run(self, args: list[str]) -> str:
        proc = subprocess.run(
            [self.binary, *args],
            check=False,
            capture_output=True,
            text=True,
            encoding="utf-8",
        )
        if proc.returncode != 0:
            raise RuntimeError(
                f"slidespeak failed (exit {proc.returncode}): {proc.stderr.strip()}"
            )
        return proc.stdout

    def align_payload(self, payload: dict[str, Any]) -> dict[str, Any]:
        """Run deterministic alignment on an in-memory request dictionary."""
        with tempfile.TemporaryDirectory(prefix="slidespeak-") as tmp:
            req_path = Path(tmp) / "request.json"
            req_path.write_text(json.dumps(payload), encoding="utf-8")
            stdout = self._run(["align", "--input", str(req_path)])
        return json.loads(stdout)

    def validate_payload(
        self, payload: dict[str, Any], source_pdf: str | Path | None = None
    ) -> dict[str, Any]:
        """Validate slides, cues, policy, and optional source PDF metadata."""
        with tempfile.TemporaryDirectory(prefix="slidespeak-") as tmp:
            req_path = Path(tmp) / "request.json"
            req_path.write_text(json.dumps(payload), encoding="utf-8")
            args = ["validate", "--input", str(req_path)]
            if source_pdf is not None:
                args.extend(["--source-pdf", str(source_pdf)])
            stdout = self._run(args)
        return json.loads(stdout)

    def annotate(
        self,
        payload: dict[str, Any],
        output_pdf: str | Path,
        output_json: str | Path,
        source_pdf: str | Path | None = None,
        margin_pt: float = 220.0,
        padding_pt: float = 12.0,
        font_size_pt: float = 9.0,
    ) -> dict[str, Any]:
        """Emit an extended-margin annotated PDF and structured JSON sidecar."""
        with tempfile.TemporaryDirectory(prefix="slidespeak-") as tmp:
            req_path = Path(tmp) / "request.json"
            req_path.write_text(json.dumps(payload), encoding="utf-8")
            args = [
                "annotate",
                "--input",
                str(req_path),
                "--output-pdf",
                str(output_pdf),
                "--output-json",
                str(output_json),
                "--margin-pt",
                str(margin_pt),
                "--padding-pt",
                str(padding_pt),
                "--font-size-pt",
                str(font_size_pt),
            ]
            if source_pdf is not None:
                args.extend(["--source-pdf", str(source_pdf)])
            self._run(args)
        return json.loads(Path(output_json).read_text(encoding="utf-8"))
