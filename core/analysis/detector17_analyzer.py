"""
Per-file analyzer for the Detector17 model.

Mirrors the shape of core.analysis.codebert_sliding_window.codebert_sliding_window
so routes.py can swap pipelines based on ku_source.

Input: the RAW file text (CodeFile.raw_content), as at training time. The
legacy CodeFile.content/lines have comments, package and import statements
removed, which the Detector17 model never saw during training (and which
would hide exactly the import lines the model relies on most).

Hybrid detection:
  1. The fine-tuned model classifies the beginning of the file: the first
     2048 characters, truncated to 512 tokens — the same input as in training.
     No sliding window: the model was trained on file-level snippets, and
     sliding would multiply noise without improving recall.
  2. Deterministic import evidence: if the file imports an external library
     of a KU ANYWHERE in the file (DETECTOR17_IMPORT_RULES) and the imported
     class is actually used in the code, that KU is set as well.
  Model OR import evidence → KU = 1.
"""

import re
from typing import List

from config.detector17_kus import DETECTOR17_IMPORT_RULES
from core.utils.code_file import CodeFile
from core.ml_operations.detector17_loader import Detector17Model

# Same input length as at training time (text[:2048] → 512 tokens)
_MODEL_INPUT_CHARS = 2048

# Java/Kotlin/Python/JS "import ...", Python "from ... import", C/C++ "#include"
_IMPORT_LINE_RE = re.compile(r'^\s*(import\s|from\s|#\s*include\b)')
_JAVA_IMPORT_RE = re.compile(r'^\s*import\s+(?:static\s+)?([\w.]+?)(\.\*)?\s*;')
_COMMENT_RE = re.compile(r'/\*.*?\*/|//[^\n]*', re.S)


def _raw_code(f: CodeFile) -> str:
    """Raw file text; falls back to the cleaned content for old CodeFile objects."""
    raw = getattr(f, "raw_content", None)
    if raw:
        return raw
    return "\n".join(f.lines) if hasattr(f, "lines") else getattr(f, "content", "")


def import_evidence(code: str) -> set:
    """
    KUs whose external libraries are imported anywhere in the file AND
    actually used in the code. For Java imports the imported class must
    appear in the code (outside imports and comments); wildcard imports
    and non-Java imports (#include, Python, JS) cannot be checked and are
    accepted as they are.
    """
    all_lines = code.splitlines()
    import_lines = [l.strip() for l in all_lines if _IMPORT_LINE_RE.match(l)]
    if not import_lines:
        return set()

    body = "\n".join(l for l in all_lines if not _IMPORT_LINE_RE.match(l))
    body = _COMMENT_RE.sub("", body)

    def is_used(line: str) -> bool:
        m = _JAVA_IMPORT_RE.match(line)
        if not m or m.group(2):          # not a Java import, or wildcard → accept
            return True
        name = m.group(1).rsplit(".", 1)[-1]
        return re.search(r"\b" + re.escape(name) + r"\b", body) is not None

    used_lines = [l for l in import_lines if is_used(l)]
    return {
        ku for ku, patterns in DETECTOR17_IMPORT_RULES.items()
        if any(p in line for line in used_lines for p in patterns)
    }


def detector17_file_scan(files: List[CodeFile], model: Detector17Model) -> dict:
    """
    Runs Detector17 inference on each file. Returns a dict:
        {filename: {ku_id: 0_or_1}}

    Also calls f.add_ku_result(ku_id, value) on each CodeFile so the
    data flows into save_analysis_to_db() identically to the legacy path.
    """
    file_results = {}
    for f in files:
        code = _raw_code(f)
        if not code or not code.strip():
            # Empty file → all zeros
            detected = {ku: 0 for ku in model.predict("placeholder").keys()}
        else:
            # 1) Model: beginning of the raw file, as at training time
            detected = model.predict_binary(code[:_MODEL_INPUT_CHARS])
            # 2) Import evidence from the whole file (only KUs the model knows)
            for ku in import_evidence(code):
                if ku in detected:
                    detected[ku] = 1

        file_results[f.filename] = detected
        for ku_id, val in detected.items():
            f.add_ku_result(ku_id, val)

    return file_results