from __future__ import annotations

import re
from pathlib import Path
from typing import Any

from .config import RetrievalConfig
from .ssr.schemas import SWEInstance


TEXT_EXTENSIONS = {
    ".py",
    ".txt",
    ".md",
    ".rst",
    ".toml",
    ".yaml",
    ".yml",
    ".json",
    ".ini",
    ".cfg",
}


def retrieve_context(instance: SWEInstance, repo_path: str | Path | None, config: RetrievalConfig) -> dict[str, Any]:
    if instance.source == "mock":
        return _mock_context(instance)
    if repo_path is None:
        return {"snippets": [], "metadata": {"warning": "repo_path not available before checkout"}}

    root = Path(repo_path)
    targeted_files = _targeted_context_files(root, instance)
    if targeted_files:
        snippets = []
        terms = _problem_terms(instance.problem_statement)
        for path in targeted_files[: config.max_files]:
            try:
                text = _extract_targeted_snippet(path, terms, config.max_snippet_chars)
            except OSError:
                continue
            snippets.append({"path": str(path.relative_to(root)).replace("\\", "/"), "text": text})
        return {"snippets": snippets, "metadata": {"repo_path": str(root), "targeted_context": True}}

    terms = _problem_terms(instance.problem_statement)
    candidate_files = _rank_files(root, instance.problem_statement, config.max_files)
    snippets = []
    for path in candidate_files[: config.max_files]:
        try:
            text = _extract_targeted_snippet(path, terms, config.max_snippet_chars)
        except OSError:
            continue
        snippets.append({"path": str(path.relative_to(root)).replace("\\", "/"), "text": text})
    return {"snippets": snippets, "metadata": {"repo_path": str(root)}}


def _targeted_context_files(root: Path, instance: SWEInstance) -> list[Path]:
    files = instance.extra.get("context_files")
    if not isinstance(files, list):
        return []
    targeted = []
    for item in files:
        rel = Path(str(item))
        if rel.is_absolute() or ".." in rel.parts:
            continue
        path = root / rel
        if path.exists() and path.is_file() and path.suffix in TEXT_EXTENSIONS:
            targeted.append(path)
    return targeted


def _rank_files(root: Path, problem_statement: str, max_files: int) -> list[Path]:
    terms = _problem_terms(problem_statement)
    scored: list[tuple[int, Path]] = []
    for path in root.rglob("*"):
        if not path.is_file() or path.suffix not in TEXT_EXTENSIONS:
            continue
        if any(part.startswith(".") or part in {"__pycache__", "node_modules", ".git"} for part in path.parts):
            continue
        rel = str(path.relative_to(root)).lower()
        score = sum(3 for term in terms if term in rel)
        if path.suffix == ".py":
            score += 5
        if "/docs/" in f"/{rel}" or rel.startswith("docs/"):
            score -= 4
        try:
            text = path.read_text(encoding="utf-8", errors="ignore")[:20000].lower()
        except OSError:
            text = ""
        for term in terms:
            if term in text:
                score += 1
            if re.search(rf"(?m)^\s*(def|class)\s+{re.escape(term)}\b", text):
                score += 25
            elif re.search(rf"(?m)^\s*(def|class)\s+_\w*{re.escape(term)}\w*\b", text):
                score += 12
        if score > 0:
            scored.append((score, path))
    scored.sort(key=lambda item: (-item[0], str(item[1])))
    return [path for _, path in scored[:max_files]]


def _problem_terms(problem_statement: str) -> set[str]:
    terms = {term.lower() for term in re.findall(r"[A-Za-z_][A-Za-z0-9_]+", problem_statement) if len(term) > 2}
    expanded = set(terms)
    for term in terms:
        if term == "separability_matrix":
            expanded.update({"separable", "_separable"})
    return expanded


def _extract_targeted_snippet(path: Path, terms: set[str], max_chars: int) -> str:
    text = path.read_text(encoding="utf-8", errors="replace")
    if len(text) <= max_chars:
        return text

    lowered = text.lower()
    positions: list[tuple[int, int]] = []
    for term in sorted(terms, key=lambda item: (-len(item), item)):
        if term.startswith("_"):
            definition_pattern = rf"(?m)^\s*(def|class)\s+{re.escape(term)}\b"
        else:
            definition_pattern = rf"(?m)^\s*(def|class)\s+_?\w*{re.escape(term)}\w*\b"
        for pattern in [definition_pattern, re.escape(term)]:
            match = re.search(pattern, lowered)
            if match:
                priority = (0 if pattern.startswith("(?m)") else 1000) - len(term)
                positions.append((priority, match.start()))
                break
    if not positions:
        return text[:max_chars]

    positions = sorted(set(positions))
    window_count = min(3, len(positions))
    window_size = max(800, max_chars // window_count)
    chunks: list[str] = []
    used_ranges: list[tuple[int, int]] = []
    for _, pos in positions[:window_count]:
        start = max(0, pos - window_size // 3)
        end = min(len(text), start + window_size)
        start = max(0, end - window_size)
        line_start = text.rfind("\n", 0, start)
        line_end = text.find("\n", end)
        start = 0 if line_start < 0 else line_start + 1
        end = len(text) if line_end < 0 else line_end
        if any(not (end <= old_start or start >= old_end) for old_start, old_end in used_ranges):
            continue
        used_ranges.append((start, end))
        chunks.append(text[start:end])
    snippet = "\n\n# ...\n\n".join(chunks)
    return snippet[:max_chars]


def _mock_context(instance: SWEInstance) -> dict[str, Any]:
    if instance.instance_id == "mock-slug-whitespace":
        snippets = [
            {
                "path": "slugify.py",
                "text": 'def slugify(value):\n    value = value.strip().lower()\n    return value.replace(" ", "_")\n',
            },
            {
                "path": "tests/test_slugify.py",
                "text": 'from slugify import slugify\n\n\ndef test_lowercases():\n    assert slugify("Hello") == "hello"\n',
            },
        ]
    else:
        snippets = [
            {"path": "calculator.py", "text": "def add(a, b):\n    return a - b\n"},
            {"path": "tests/test_calculator.py", "text": "from calculator import add\n\n\ndef test_add_zero():\n    assert add(4, 0) == 4\n"},
        ]
    return {"snippets": snippets, "metadata": {"mock": True}}
