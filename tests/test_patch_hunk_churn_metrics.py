import json
import re

import pytest

from subnet_replay.patch_hunk_churn_metrics import (
    FileChurn,
    PatchChurnMetrics,
    extract_patch_churn_metrics,
    parse_unified_diff,
)

GIT_PATCH = """\
From 0000000000000000000000000000000000000000 Mon Sep 17 00:00:00 2001
Subject: [PATCH] Graded fix for the public repo

---
 src/pkg/core.py  | 4 +++-
 src/pkg/util.py  | 2 +-
 README.md        | 1 +
diff --git a/src/pkg/core.py b/src/pkg/core.py
index 1111111..2222222 100644
--- a/src/pkg/core.py
+++ b/src/pkg/core.py
@@ -1,3 +1,4 @@
 import os
+import sys

 def run():
@@ -10 +11,2 @@ def run():
-    return 1
+    return 2
+    # Graded change
diff --git a/src/pkg/util.py b/src/pkg/util.py
index 3333333..4444444 100644
--- a/src/pkg/util.py
+++ b/src/pkg/util.py
@@ -5 +5 @@
-OLD = True
+OLD = False
diff --git a/README.md b/README.md
--- a/README.md
+++ b/README.md
@@ -0,0 +1 @@
+Maintained by The Ormas team.
""" + "-- \n2.43.0\n"


def test_git_patch_metrics():
    metrics = extract_patch_churn_metrics(GIT_PATCH)
    assert metrics.files == (
        FileChurn("README.md", 1, 1, 0),
        FileChurn("src/pkg/core.py", 2, 3, 1),
        FileChurn("src/pkg/util.py", 1, 1, 1),
    )
    assert metrics.file_count == 3
    assert metrics.hunk_count == 4
    assert metrics.insertions == 5
    assert metrics.deletions == 2
    assert metrics.churn == 7
    assert metrics.insertion_deletion_ratio == 2.5
    assert metrics.directory_count == 2
    assert metrics.common_directory == ""
    assert metrics.locality == 0.6667


def test_plain_diff_with_timestamps_and_no_newline_marker():
    diff = (
        "--- private repo/app.py\t2026-01-01 00:00:00.000000000 +0000\n"
        "+++ private repo/app.py\t2026-01-02 00:00:00.000000000 +0000\n"
        "@@ -1,2 +1,2 @@\n"
        " keep\n"
        "-old\n"
        "\\ No newline at end of file\n"
        "+new\n"
        "\\ No newline at end of file\n"
    )
    (churn,) = parse_unified_diff(diff)
    assert churn == FileChurn("private repo/app.py", 1, 1, 1)


def test_hunk_content_resembling_headers_is_counted_as_body():
    diff = (
        "--- a/notes.txt\n"
        "+++ b/notes.txt\n"
        "@@ -1,2 +1,2 @@\n"
        "--- removed line that looks like a header\n"
        "+++ added line that looks like a header\n"
        " @@ context that looks like a hunk header\n"
    )
    metrics = extract_patch_churn_metrics(diff)
    assert metrics.files == (FileChurn("notes.txt", 1, 1, 1),)
    assert metrics.insertion_deletion_ratio == 1.0


def test_blank_context_line_without_leading_space():
    diff = "--- a/x.py\n+++ b/x.py\n@@ -1,3 +1,3 @@\n a\n\n-b\n+c\n"
    assert parse_unified_diff(diff) == (FileChurn("x.py", 1, 1, 1),)


def test_new_and_deleted_files_use_real_path():
    diff = (
        "--- /dev/null\n"
        "+++ b/pkg/new.py\n"
        "@@ -0,0 +1,2 @@\n"
        "+a\n"
        "+b\n"
        "--- a/pkg/gone.py\n"
        "+++ /dev/null\n"
        "@@ -1 +0,0 @@\n"
        "-a\n"
    )
    metrics = extract_patch_churn_metrics(diff)
    assert [f.path for f in metrics.files] == ["pkg/gone.py", "pkg/new.py"]
    assert metrics.insertions == 2 and metrics.deletions == 1
    assert metrics.locality == 1.0
    assert metrics.directory_count == 1
    assert metrics.common_directory == "pkg"


def test_hunkless_git_entries_still_count_as_touched():
    diff = (
        "diff --git a/assets/logo.png b/assets/logo.png\n"
        "Binary files a/assets/logo.png and b/assets/logo.png differ\n"
        "diff --git a/old name.txt b/new name.txt\n"
        "similarity index 100%\n"
        "rename from old name.txt\n"
        "rename to new name.txt\n"
    )
    metrics = extract_patch_churn_metrics(diff)
    assert metrics.files == (
        FileChurn("assets/logo.png", 0, 0, 0),
        FileChurn("new name.txt", 0, 0, 0),
    )
    assert metrics.hunk_count == 0
    assert metrics.insertion_deletion_ratio is None
    assert metrics.locality == 0.5


def test_repeated_file_sections_are_merged():
    section = "--- a/m.py\n+++ b/m.py\n@@ -1 +1 @@\n-x\n+y\n"
    assert parse_unified_diff(section * 2) == (FileChurn("m.py", 2, 2, 2),)


def test_ratio_none_without_deletions_and_zero_without_insertions():
    only_add = "--- a/f\n+++ b/f\n@@ -0,0 +1 @@\n+x\n"
    only_del = "--- a/f\n+++ b/f\n@@ -1 +0,0 @@\n-x\n"
    assert extract_patch_churn_metrics(only_add).insertion_deletion_ratio is None
    assert extract_patch_churn_metrics(only_del).insertion_deletion_ratio == 0.0


def test_common_directory_and_locality_for_nested_paths():
    diff = "".join(
        f"--- a/{p}\n+++ b/{p}\n@@ -1 +1 @@\n-x\n+y\n"
        for p in ("src/a/one.py", "src/a/two.py", "src/a/deep/three.py", "src/b/four.py")
    )
    metrics = extract_patch_churn_metrics(diff)
    assert metrics.common_directory == "src"
    assert metrics.directory_count == 3
    assert metrics.locality == 0.5


def test_output_is_independent_of_file_order_and_json_stable():
    first = "--- a/z/b.py\n+++ b/z/b.py\n@@ -1 +1,2 @@\n-x\n+y\n+z\n"
    second = "--- a/a.py\n+++ b/a.py\n@@ -3 +3 @@\n-p\n+q\n"
    forward = extract_patch_churn_metrics(first + second)
    backward = extract_patch_churn_metrics(second + first)
    assert forward == backward
    assert isinstance(forward, PatchChurnMetrics)
    payload = forward.as_dict()
    assert list(payload) == [
        "file_count",
        "hunk_count",
        "insertions",
        "deletions",
        "churn",
        "insertion_deletion_ratio",
        "directory_count",
        "common_directory",
        "locality",
        "files",
    ]
    assert json.dumps(payload) == json.dumps(backward.as_dict())
    assert payload["files"][0] == {"path": "a.py", "hunks": 1, "insertions": 1, "deletions": 1}


@pytest.mark.parametrize("value", [None, b"--- a/f\n", 42, ["--- a/f"]])
def test_non_string_input_rejected(value):
    with pytest.raises(TypeError):
        parse_unified_diff(value)


@pytest.mark.parametrize(
    "diff, message",
    [
        ("", "touches no files"),
        ("just some text\nwith no headers\n", "touches no files"),
        ("@@ -1 +1 @@\n-x\n+y\n", "before any file header"),
        ("--- a/f\n+++ b/f\n@@ bogus @@\n", "malformed hunk header"),
        ("--- a/f\n+++ b/f\n@@ -1,0 +1,0 @@\n", "declares no lines"),
        ("--- a/f\n+++ b/f\n@@ -1,2 +1,2 @@\n x\n", "truncated hunk"),
        ("--- a/f\n+++ b/f\n@@ -1 +1 @@\n-x\n+y\n+extra\n", "exceeds"),
        ("--- a/f\n+++ b/f\n@@ -1 +1 @@\n-x\n-y\n", "exceeds"),
        ("--- a/f\n+++ b/f\n@@ -1,2 +1,2 @@\n x\n*y\n", "unexpected line inside hunk"),
        ("+++ b/f\n", "without preceding '---'"),
        ("--- a/f\n@@ -1 +1 @@\n", "without following '+++'"),
        ("--- a/f\n", "without following '+++'"),
        ("--- /dev/null\n+++ /dev/null\n", "both sides"),
        ("--- a/f\n+++ \n", "empty path"),
        ("diff --git onlyonepath\n", "malformed 'diff --git'"),
    ],
)
def test_malformed_diffs_rejected(diff, message):
    with pytest.raises(ValueError, match=re.escape(message)):
        parse_unified_diff(diff)
