from __future__ import annotations

import difflib
import re
import subprocess
from dataclasses import asdict, dataclass
from enum import Enum
from pathlib import Path
from typing import Callable


class PatchStatus(str, Enum):
    APPLIED = "APPLIED"
    FAILED_PARSE = "FAILED_PARSE"
    FAILED_APPLY = "FAILED_APPLY"
    REPAIRED_AND_APPLIED = "REPAIRED_AND_APPLIED"
    REPAIR_FAILED = "REPAIR_FAILED"


@dataclass
class PatchApplyResult:
    status: PatchStatus
    patch: str
    stdout: str = ""
    stderr: str = ""
    repair_attempted: bool = False

    def to_dict(self) -> dict:
        data = asdict(self)
        data["status"] = self.status.value
        return data


def extract_unified_diff(text: str) -> str:
    if not text:
        return ""
    fenced = re.search(r"```(?:diff|patch)?\s*(.*?)```", text, flags=re.DOTALL | re.IGNORECASE)
    if fenced:
        return fenced.group(1).strip() + "\n"
    lines = text.strip().splitlines()
    start = None
    for idx, line in enumerate(lines):
        if line.startswith("diff --git ") or line.startswith("--- "):
            start = idx
            break
    if start is None:
        return text.strip() + "\n"
    return "\n".join(lines[start:]).strip() + "\n"


def validate_unified_diff(patch: str) -> bool:
    if not patch or not patch.strip():
        return False
    has_file_header = bool(re.search(r"(?m)^diff --git a/.+ b/.+$", patch)) or (
        bool(re.search(r"(?m)^---\s+\S+", patch)) and bool(re.search(r"(?m)^\+\+\+\s+\S+", patch))
    )
    has_hunk = bool(re.search(r"(?m)^@@\s+-\d+", patch))
    has_change = any(line.startswith("+") or line.startswith("-") for line in patch.splitlines() if not line.startswith(("+++", "---")))
    return has_file_header and has_hunk and has_change


def unified_diff_diagnostics(patch: str) -> list[str]:
    diagnostics: list[str] = []
    if not patch or not patch.strip():
        return ["Patch is empty."]
    if not (
        re.search(r"(?m)^diff --git a/.+ b/.+$", patch)
        or (re.search(r"(?m)^---\s+\S+", patch) and re.search(r"(?m)^\+\+\+\s+\S+", patch))
    ):
        diagnostics.append("Patch is missing unified diff file headers.")

    hunk_headers = [line for line in patch.splitlines() if line.startswith("@@")]
    if not hunk_headers:
        diagnostics.append("Patch is missing a unified diff hunk header with numeric ranges.")
    for header in hunk_headers:
        if not re.match(r"^@@\s+-\d+(?:,\d+)?\s+\+\d+(?:,\d+)?\s+@@", header):
            diagnostics.append(
                "Patch has a non-numeric hunk header; use '@@ -old_start,old_count +new_start,new_count @@' "
                f"instead of {header!r}."
            )

    has_change = any(line.startswith("+") or line.startswith("-") for line in patch.splitlines() if not line.startswith(("+++", "---")))
    if not has_change:
        diagnostics.append("Patch has no added or removed lines.")
    return diagnostics


def changed_files(patch: str) -> list[str]:
    files: list[str] = []
    for line in patch.splitlines():
        if line.startswith("+++ "):
            path = line[4:].strip()
            if path != "/dev/null":
                files.append(path[2:] if path.startswith("b/") else path)
    return sorted(set(files))


def patch_size_lines(patch: str) -> int:
    total = 0
    for line in patch.splitlines():
        if line.startswith(("+++", "---")):
            continue
        if line.startswith("+") or line.startswith("-"):
            total += 1
    return total


def apply_patch_to_repo(
    repo_path: str | Path,
    model_output_or_patch: str,
    *,
    repair_callback: Callable[[str, str], str] | None = None,
    allow_local_repair: bool = False,
) -> PatchApplyResult:
    patch = extract_unified_diff(model_output_or_patch)
    if not validate_unified_diff(patch):
        error = "Patch failed unified-diff parsing before git apply. " + " ".join(unified_diff_diagnostics(patch))
        if repair_callback is None and not allow_local_repair:
            return PatchApplyResult(status=PatchStatus.FAILED_PARSE, patch=patch, stderr=error)
        return _attempt_repair(repo_path, patch, error, repair_callback)
    first, used_ignore_whitespace = _git_apply_with_whitespace_fallback(repo_path, patch, check=True)
    if first.returncode == 0:
        applied = _git_apply(repo_path, patch, check=False, ignore_whitespace=used_ignore_whitespace)
        stderr = applied.stderr
        if used_ignore_whitespace and not stderr:
            stderr = first.stderr
        return PatchApplyResult(status=PatchStatus.APPLIED, patch=patch, stdout=applied.stdout, stderr=stderr)
    if repair_callback is None and not allow_local_repair:
        return PatchApplyResult(status=PatchStatus.FAILED_APPLY, patch=patch, stdout=first.stdout, stderr=first.stderr)

    return _attempt_repair(repo_path, patch, first.stderr, repair_callback, stdout=first.stdout)


def _attempt_repair(
    repo_path: str | Path,
    patch: str,
    error: str,
    repair_callback: Callable[[str, str], str] | None,
    *,
    stdout: str = "",
) -> PatchApplyResult:
    local_repaired = None
    for candidate in _local_repair_candidates(repo_path, patch):
        local_repaired = candidate
        second, used_ignore_whitespace = _git_apply_with_whitespace_fallback(repo_path, candidate, check=True)
        if second.returncode == 0:
            applied = _git_apply(repo_path, candidate, check=False, ignore_whitespace=used_ignore_whitespace)
            return PatchApplyResult(
                status=PatchStatus.REPAIRED_AND_APPLIED,
                patch=candidate,
                stdout=applied.stdout,
                stderr=applied.stderr,
                repair_attempted=True,
            )

    if repair_callback is None:
        return PatchApplyResult(
            status=PatchStatus.REPAIR_FAILED,
            patch=local_repaired or patch,
            stdout=stdout,
            stderr=error,
            repair_attempted=True,
        )

    repaired = repair_callback(patch, error)
    repaired_patch = extract_unified_diff(repaired)
    if not validate_unified_diff(repaired_patch):
        return PatchApplyResult(
            status=PatchStatus.REPAIR_FAILED,
            patch=repaired_patch,
            stdout=stdout,
            stderr=error,
            repair_attempted=True,
        )
    second, used_ignore_whitespace = _git_apply_with_whitespace_fallback(repo_path, repaired_patch, check=True)
    if second.returncode != 0:
        return PatchApplyResult(
            status=PatchStatus.REPAIR_FAILED,
            patch=repaired_patch,
            stdout=second.stdout,
            stderr=second.stderr,
            repair_attempted=True,
        )
    applied = _git_apply(repo_path, repaired_patch, check=False, ignore_whitespace=used_ignore_whitespace)
    return PatchApplyResult(
        status=PatchStatus.REPAIRED_AND_APPLIED,
        patch=repaired_patch,
        stdout=applied.stdout,
        stderr=applied.stderr,
        repair_attempted=True,
    )


def _local_repair_candidates(repo_path: str | Path, patch: str) -> list[str]:
    candidates: list[str] = []
    empty_file_normalized = normalize_empty_new_file_diffs(patch)
    if empty_file_normalized and empty_file_normalized != patch:
        candidates.append(empty_file_normalized)
    malformed_repaired = repair_malformed_unified_diff(repo_path, patch)
    if malformed_repaired and malformed_repaired not in candidates:
        candidates.append(malformed_repaired)
    plain_code_repaired = repair_plain_code_patch(repo_path, patch)
    if plain_code_repaired and plain_code_repaired not in candidates:
        candidates.append(plain_code_repaired)
    return candidates


def repair_plain_code_patch(repo_path: str | Path, patch: str) -> str | None:
    """Wrap plain code or fenced code into a unified diff for solution.py."""
    if not patch or validate_unified_diff(patch):
        return None

    stripped = _strip_fenced_code(patch)
    if not stripped.strip():
        return None

    repo = Path(repo_path)
    target_file = repo / "solution.py"
    if not target_file.exists() or not target_file.is_file():
        return None

    if "def solution(" not in stripped and "class " not in stripped:
        return None

    original_content = target_file.read_text(encoding="utf-8", errors="replace")
    replacement_content = stripped
    diff = _replacement_unified_diff("solution.py", original_content, replacement_content)
    if diff and validate_unified_diff(diff):
        return diff
    return None


def _strip_fenced_code(text: str) -> str:
    if not text:
        return ""
    fenced = re.search(r"```(?:diff|patch|python)?\s*(.*?)```", text, flags=re.DOTALL | re.IGNORECASE)
    if fenced:
        return fenced.group(1).strip()
    return text.strip()


def _replacement_unified_diff(filename: str, original: str, replacement: str) -> str:
    original_lines = original.splitlines()
    replacement_lines = replacement.splitlines()
    diff_lines = list(
        difflib.unified_diff(
            original_lines,
            replacement_lines,
            fromfile=f"a/{filename}",
            tofile=f"b/{filename}",
            lineterm="",
        )
    )
    if not diff_lines:
        return ""
    return "\n".join(diff_lines) + "\n"


def normalize_empty_new_file_diffs(patch: str) -> str | None:
    """Add missing file headers for empty new-file blocks emitted by some datasets."""
    if not patch or "new file mode" not in patch:
        return None
    lines = patch.splitlines()
    repaired: list[str] = []
    changed = False
    index = 0
    while index < len(lines):
        line = lines[index]
        if not line.startswith("diff --git "):
            repaired.append(line)
            index += 1
            continue

        next_index = index + 1
        while next_index < len(lines) and not lines[next_index].startswith("diff --git "):
            next_index += 1
        block = lines[index:next_index]
        normalized_block, block_changed = _normalize_empty_new_file_block(block)
        repaired.extend(normalized_block)
        changed = changed or block_changed
        index = next_index

    if not changed:
        return None
    return "\n".join(repaired) + "\n"


def _normalize_empty_new_file_block(block: list[str]) -> tuple[list[str], bool]:
    if not block or not block[0].startswith("diff --git "):
        return block, False
    has_new_file_mode = any(line.startswith("new file mode ") for line in block)
    has_old_header = any(line.startswith("--- ") for line in block)
    has_new_header = any(line.startswith("+++ ") for line in block)
    has_hunk = any(line.startswith("@@") for line in block)
    if not has_new_file_mode or has_old_header or has_new_header or has_hunk:
        return block, False

    parts = block[0].split()
    if len(parts) < 4:
        return block, False
    path = _strip_patch_path(parts[3])
    if not path:
        return block, False

    normalized = list(block)
    if not any(line.startswith("index ") for line in block):
        normalized.append("index 0000000..e69de29")
    normalized.extend(["--- /dev/null", f"+++ b/{path}"])
    return normalized, True


def repair_malformed_unified_diff(repo_path: str | Path, patch: str) -> str | None:
    """Convert common LLM malformed hunks into a numeric unified diff.

    This handles patches with valid file headers but invalid hunk headers such as
    ``@@ def name():`` by applying each hunk's public plus/minus intent to a
    temporary in-memory copy of the checked-out file.
    """
    file_hunks = _parse_file_hunks(patch)
    if not file_hunks:
        return None

    repo = Path(repo_path)
    repaired_parts: list[str] = []
    for path, hunks in file_hunks.items():
        absolute = repo / path
        if not absolute.exists() or not absolute.is_file():
            return None
        original = absolute.read_text(encoding="utf-8", errors="replace").splitlines()
        updated = list(original)
        cursor = 0
        for hunk in hunks:
            old_seq = [line[1:] for line in hunk if line and line[0] in {" ", "-"}]
            new_seq = [line[1:] for line in hunk if line and line[0] in {" ", "+"}]
            if not old_seq and not new_seq:
                continue
            index = _find_sequence(updated, old_seq, start=cursor)
            if index < 0:
                index = _find_sequence(updated, old_seq, start=0)
            if index < 0:
                return None
            updated[index : index + len(old_seq)] = new_seq
            cursor = index + len(new_seq)
        if updated == original:
            continue
        diff_lines = list(
            difflib.unified_diff(
                original,
                updated,
                fromfile=f"a/{path}",
                tofile=f"b/{path}",
                lineterm="",
                n=3,
            )
        )
        if not diff_lines:
            continue
        repaired_parts.append(f"diff --git a/{path} b/{path}")
        repaired_parts.extend(diff_lines)
    if not repaired_parts:
        return None
    return "\n".join(repaired_parts) + "\n"


def _parse_file_hunks(patch: str) -> dict[str, list[list[str]]]:
    file_hunks: dict[str, list[list[str]]] = {}
    current_path: str | None = None
    current_hunk: list[str] | None = None
    in_hunk = False
    for line in patch.splitlines():
        if line.startswith("diff --git "):
            if current_path and current_hunk:
                file_hunks.setdefault(current_path, []).append(current_hunk)
            current_hunk = None
            in_hunk = False
            parts = line.split()
            if len(parts) >= 4:
                current_path = _strip_patch_path(parts[3])
            continue
        if line.startswith("+++ "):
            current_path = _strip_patch_path(line[4:].strip())
            continue
        if line.startswith("--- "):
            continue
        if line.startswith("@@"):
            if current_path and current_hunk:
                file_hunks.setdefault(current_path, []).append(current_hunk)
            current_hunk = []
            in_hunk = True
            continue
        if not in_hunk or current_hunk is None:
            continue
        if line.startswith(("+", "-", " ")):
            current_hunk.append(line)
        elif line.startswith("\\ No newline at end of file"):
            continue
        else:
            current_hunk.append(" " + line)
    if current_path and current_hunk:
        file_hunks.setdefault(current_path, []).append(current_hunk)
    return file_hunks


def _strip_patch_path(path: str) -> str:
    path = path.split("\t", 1)[0].strip()
    if path.startswith("a/") or path.startswith("b/"):
        return path[2:]
    return path


def _find_sequence(lines: list[str], sequence: list[str], *, start: int) -> int:
    if not sequence:
        return start if start <= len(lines) else -1
    max_index = len(lines) - len(sequence)
    for index in range(start, max_index + 1):
        if lines[index : index + len(sequence)] == sequence:
            return index
    return -1


def _git_apply(repo_path: str | Path, patch: str, *, check: bool, ignore_whitespace: bool = False) -> subprocess.CompletedProcess[str]:
    args = ["git", "apply", "--whitespace=nowarn"]
    if check:
        args.append("--check")
    if ignore_whitespace:
        args.append("--ignore-whitespace")
    return subprocess.run(args, cwd=repo_path, input=patch, text=True, capture_output=True)


def _git_apply_with_whitespace_fallback(repo_path: str | Path, patch: str, *, check: bool) -> tuple[subprocess.CompletedProcess[str], bool]:
    first = _git_apply(repo_path, patch, check=check, ignore_whitespace=False)
    if first.returncode == 0:
        return first, False
    second = _git_apply(repo_path, patch, check=check, ignore_whitespace=True)
    return second, second.returncode == 0
