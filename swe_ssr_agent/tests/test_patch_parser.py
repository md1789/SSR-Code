import subprocess

from swe_ssr_agent.patching import (
    PatchStatus,
    apply_patch_to_repo,
    changed_files,
    extract_unified_diff,
    normalize_empty_new_file_diffs,
    repair_malformed_unified_diff,
    unified_diff_diagnostics,
    validate_unified_diff,
)


PATCH = """Here is the patch:
```diff
diff --git a/example.py b/example.py
--- a/example.py
+++ b/example.py
@@ -1 +1 @@
-value = 1
+value = 2
```
"""


def test_extract_and_validate_unified_diff():
    diff = extract_unified_diff(PATCH)

    assert diff.startswith("diff --git")
    assert validate_unified_diff(diff)
    assert changed_files(diff) == ["example.py"]


def test_patch_apply_status_classification(tmp_path):
    repo = tmp_path / "repo"
    repo.mkdir()
    (repo / "example.py").write_text("value = 1\n", encoding="utf-8")
    subprocess.run(["git", "init"], cwd=repo, check=True, capture_output=True)
    subprocess.run(["git", "add", "example.py"], cwd=repo, check=True, capture_output=True)
    subprocess.run(["git", "commit", "-m", "init"], cwd=repo, check=True, capture_output=True)

    result = apply_patch_to_repo(repo, extract_unified_diff(PATCH))

    assert result.status == PatchStatus.APPLIED
    assert (repo / "example.py").read_text(encoding="utf-8") == "value = 2\n"


def test_apply_patch_with_ignore_whitespace_fallback(tmp_path):
    repo = tmp_path / "repo"
    repo.mkdir()
    (repo / "example.py").write_text("def example():\n    return 1\n", encoding="utf-8")
    subprocess.run(["git", "init"], cwd=repo, check=True, capture_output=True)
    subprocess.run(["git", "add", "example.py"], cwd=repo, check=True, capture_output=True)
    subprocess.run(["git", "commit", "-m", "init"], cwd=repo, check=True, capture_output=True)

    patch = """diff --git a/example.py b/example.py
--- a/example.py
+++ b/example.py
@@ -1,2 +1,2 @@
 def example():
-    return  1
+    return 2
"""

    result = apply_patch_to_repo(repo, patch)

    assert result.status == PatchStatus.APPLIED
    assert (repo / "example.py").read_text(encoding="utf-8") == "def example():\n    return 2\n"


def test_parse_failure_can_be_repaired_once(tmp_path):
    repo = tmp_path / "repo"
    repo.mkdir()
    (repo / "example.py").write_text("value = 1\n", encoding="utf-8")
    subprocess.run(["git", "init"], cwd=repo, check=True, capture_output=True)
    subprocess.run(["git", "add", "example.py"], cwd=repo, check=True, capture_output=True)
    subprocess.run(["git", "commit", "-m", "init"], cwd=repo, check=True, capture_output=True)
    malformed = """--- a/example.py
+++ b/example.py
@@ def example():
-value = 1
+value = 2
"""

    result = apply_patch_to_repo(repo, malformed, repair_callback=lambda patch, error: extract_unified_diff(PATCH))

    assert result.status == PatchStatus.REPAIRED_AND_APPLIED
    assert result.repair_attempted
    assert (repo / "example.py").read_text(encoding="utf-8") == "value = 2\n"


def test_malformed_function_hunk_can_be_repaired_locally(tmp_path):
    repo = tmp_path / "repo"
    repo.mkdir()
    (repo / "example.py").write_text("def example():\n    return 1\n", encoding="utf-8")
    malformed = """--- a/example.py
+++ b/example.py
@@ def example():
 def example():
-    return 1
+    return 2
"""

    repaired = repair_malformed_unified_diff(repo, malformed)

    assert repaired is not None
    assert "@@ -" in repaired
    assert validate_unified_diff(repaired)


def test_apply_can_use_local_repair_without_model_callback(tmp_path):
    repo = tmp_path / "repo"
    repo.mkdir()
    (repo / "example.py").write_text("def example():\n    return 1\n", encoding="utf-8")
    subprocess.run(["git", "init"], cwd=repo, check=True, capture_output=True)
    subprocess.run(["git", "add", "example.py"], cwd=repo, check=True, capture_output=True)
    subprocess.run(["git", "commit", "-m", "init"], cwd=repo, check=True, capture_output=True)
    malformed = """--- a/example.py
+++ b/example.py
@@ def example():
 def example():
-    return 1
+    return 2
"""

    result = apply_patch_to_repo(repo, malformed, allow_local_repair=True)

    assert result.status == PatchStatus.REPAIRED_AND_APPLIED
    assert result.repair_attempted
    assert (repo / "example.py").read_text(encoding="utf-8") == "def example():\n    return 2\n"


def test_empty_new_file_diff_can_be_normalized_and_applied(tmp_path):
    repo = tmp_path / "repo"
    repo.mkdir()
    subprocess.run(["git", "init"], cwd=repo, check=True, capture_output=True)
    malformed = """diff --git a/pkg/__init__.py b/pkg/__init__.py
new file mode 100644
diff --git a/pkg/mod.py b/pkg/mod.py
new file mode 100644
index 0000000..2f9a147
--- /dev/null
+++ b/pkg/mod.py
@@ -0,0 +1 @@
+value = 1
"""

    normalized = normalize_empty_new_file_diffs(malformed)
    result = apply_patch_to_repo(repo, malformed, allow_local_repair=True)

    assert normalized is not None
    assert "--- /dev/null" in normalized
    assert "+++ b/pkg/__init__.py" in normalized
    assert result.status == PatchStatus.REPAIRED_AND_APPLIED
    assert result.repair_attempted
    assert (repo / "pkg" / "__init__.py").exists()
    assert (repo / "pkg" / "mod.py").read_text(encoding="utf-8") == "value = 1\n"


def test_unprefixed_context_lines_can_be_repaired_locally(tmp_path):
    repo = tmp_path / "repo"
    repo.mkdir()
    (repo / "example.py").write_text("header\nbody\nfooter\n", encoding="utf-8")
    malformed = """diff --git a/example.py b/example.py
--- a/example.py
+++ b/example.py
@@ -1,3 +1,4 @@
 header
+inserted
 body
 footer
"""

    repaired = repair_malformed_unified_diff(repo, malformed)

    assert repaired is not None
    assert validate_unified_diff(repaired)
    assert "+inserted" in repaired


def test_failed_parse_status(tmp_path):
    repo = tmp_path / "repo"
    repo.mkdir()

    result = apply_patch_to_repo(repo, "not a patch")

    assert result.status == PatchStatus.FAILED_PARSE
    assert "missing unified diff file headers" in result.stderr


def test_invalid_hunk_header_diagnostic():
    malformed = """diff --git a/example.py b/example.py
--- a/example.py
+++ b/example.py
@@ def example():
-value = 1
+value = 2
"""

    diagnostics = unified_diff_diagnostics(malformed)

    assert any("non-numeric hunk header" in item for item in diagnostics)
    assert "@@ def example():" in diagnostics[0]
