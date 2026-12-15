"""Subject-class selection shared by tracked analysis workflows."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd

from squeakpose.services.analysis_errors import AnalysisError


def read_analysis_csv(path: str | Path, **kwargs: Any) -> pd.DataFrame:
    """Preserve literal class names while retaining pandas' numeric/NA parsing elsewhere."""
    labels = (
        "class_name",
        "subject_class",
        "analysis_class",
        "pose_class_name",
        "segmentation_class_name",
    )
    # The CSV parser recognizes NA tokens even in string columns. Protect just
    # the label fields during parsing, then restore their exact text.
    table = pd.read_csv(path, converters=dict.fromkeys(labels, str.encode), **kwargs)
    for column in table.columns.intersection(labels):
        if not table.empty:
            table[column] = table[column].str.decode("utf-8").replace("", pd.NA)
    return table


def select_pose_columns(raw: pd.DataFrame, keys: list[str] | None) -> pd.DataFrame:
    if keys is None:
        return raw
    allowed = {
        f"kp_{key}_{suffix}" for key in keys for suffix in ("x", "y", "conf", "x_norm", "y_norm")
    }
    return raw.drop(columns=[col for col in raw if col.startswith("kp_") and col not in allowed])


def select_subject_rows(raw: pd.DataFrame, subject_class: str = "") -> pd.DataFrame:
    """Use recorded subject selection, accepting legacy single-class inputs."""
    if raw.empty or "class_name" not in raw:
        return raw.copy()
    names = raw["class_name"].dropna().astype(str)
    names = names.loc[names.ne("")]
    selected = []
    if subject_class:
        selected = [subject_class]
    elif "subject_class" in raw:
        selected = [str(value) for value in raw["subject_class"].dropna().unique() if str(value)]
    if len(selected) > 1:
        raise AnalysisError("Inference CSV contains conflicting subject classes.")
    if not selected:
        if names.nunique() > 1:
            raise AnalysisError("Choose a class to analyze for this mixed-class CSV.")
        return raw.copy()
    # Keep explicit no-detection rows so downstream frame coverage remains intact.
    return raw.loc[
        raw["class_name"].astype("string").eq(selected[0])
        | raw["class_name"].isna()
        | raw["class_name"].eq("")
    ].copy()


def analysis_class_names(paths: list[str]) -> list[str]:
    """Read available classes from inference CSVs without loading masks into memory."""
    import csv

    names = set()
    for path in paths:
        if not path:
            continue
        try:
            with open(path, newline="", encoding="utf-8") as handle:
                for row in csv.DictReader(handle):
                    name = str(row.get("class_name") or "").strip()
                    if name:
                        names.add(name)
        except OSError, csv.Error:
            continue
    return sorted(names)
