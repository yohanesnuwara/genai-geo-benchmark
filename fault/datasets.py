"""Utilities for the fault benchmarking assets.

The bundled pilot intentionally separates blind inputs from answer-key/reference
data. Functions expose answer-key paths only when called explicitly.
"""

from __future__ import annotations

import csv
import json
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any, Literal

FAULT_ROOT = Path(__file__).resolve().parent
PUBLICATION_IMAGE_ACQUISITION_DIR = FAULT_ROOT / "publication_image_acquisition"
NUMERICAL_PILOT_AND_ACQUISITION_DIR = FAULT_ROOT / "numerical_pilot_and_acquisition"
ORIGINAL_SCHEMATIC_PILOT_DIR = (
    NUMERICAL_PILOT_AND_ACQUISITION_DIR / "original_schematic_pilot"
)

FAULT_CLASS_IDS = (
    "01_normal",
    "02_reverse",
    "03_thrust",
    "04_listric",
    "05_positive_flower",
    "06_negative_flower",
    "07_horst_graben",
    "08_tectonic_inversion",
    "09_polygonal",
)

PilotInputName = Literal[
    "seismic_3d",
    "seismic_2d",
    "seismic_horizontal_2d",
]
PilotReferenceName = Literal[
    "fault_id_2d",
    "fault_id_3d",
    "fault_id_horizontal_2d",
    "fault_points_zyx_index",
    "lithology_3d",
    "relative_stratigraphic_coordinate_2d",
    "relative_stratigraphic_coordinate_3d",
]

PILOT_INPUT_NAMES: tuple[PilotInputName, ...] = (
    "seismic_3d",
    "seismic_2d",
    "seismic_horizontal_2d",
)
PILOT_REFERENCE_NAMES: tuple[PilotReferenceName, ...] = (
    "fault_id_2d",
    "fault_id_3d",
    "fault_id_horizontal_2d",
    "fault_points_zyx_index",
    "lithology_3d",
    "relative_stratigraphic_coordinate_2d",
    "relative_stratigraphic_coordinate_3d",
)


@dataclass(frozen=True)
class PilotSample:
    """Metadata for one original schematic pilot sample."""

    sample_id: str
    input_path: Path
    origin: str
    axis_order_3d: str
    vertical_2d_axis_order: str
    horizontal_2d_axis_order: str
    vertical_slice_y_index: int
    horizontal_slice_z_index: int
    grid_spacing_m: tuple[int, int, int]
    depth_positive_down: bool
    primary_class: str | None = None
    seed: int | None = None
    reference_path: Path | None = None
    validation: str | None = None

    @property
    def includes_answer_key(self) -> bool:
        """Whether class/reference metadata was included when the sample was built."""

        return self.primary_class is not None


def _read_json(path: Path) -> Any:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def _read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def _pilot_path(relative_path: str) -> Path:
    return NUMERICAL_PILOT_AND_ACQUISITION_DIR / relative_path


@lru_cache
def _blind_manifest() -> list[dict[str, Any]]:
    return _read_json(ORIGINAL_SCHEMATIC_PILOT_DIR / "blind_manifest.json")


@lru_cache
def _answer_key() -> list[dict[str, Any]]:
    return _read_json(ORIGINAL_SCHEMATIC_PILOT_DIR / "answer_key.json")


@lru_cache
def _answer_key_by_sample_id() -> dict[str, dict[str, Any]]:
    return {row["sample_id"]: row for row in _answer_key()}


def list_pilot_samples(*, include_answer_key: bool = False) -> list[PilotSample]:
    """Return pilot sample metadata.

    By default this returns only blind-input metadata. Set ``include_answer_key``
    when evaluation code needs class labels and reference-array paths.
    """

    answer_by_sample_id = _answer_key_by_sample_id() if include_answer_key else {}
    samples: list[PilotSample] = []
    for row in _blind_manifest():
        answer = answer_by_sample_id.get(row["sample_id"], {})
        reference_path = answer.get("reference_path")
        samples.append(
            PilotSample(
                sample_id=row["sample_id"],
                input_path=_pilot_path(row["input_path"]),
                origin=row["origin"],
                axis_order_3d=row["3d_axis_order"],
                vertical_2d_axis_order=row["vertical_2d_axis_order"],
                horizontal_2d_axis_order=row["horizontal_2d_axis_order"],
                vertical_slice_y_index=row["vertical_slice_y_index"],
                horizontal_slice_z_index=row["horizontal_slice_z_index"],
                grid_spacing_m=tuple(row["grid_spacing_m"]),
                depth_positive_down=row["depth_positive_down"],
                primary_class=answer.get("primary_class"),
                seed=answer.get("seed"),
                reference_path=_pilot_path(reference_path) if reference_path else None,
                validation=answer.get("validation"),
            )
        )
    return samples


def get_pilot_sample(
    sample_id: str, *, include_answer_key: bool = False
) -> PilotSample:
    """Return one pilot sample by ID."""

    for sample in list_pilot_samples(include_answer_key=include_answer_key):
        if sample.sample_id == sample_id:
            return sample

    known_ids = ", ".join(sample.sample_id for sample in list_pilot_samples())
    raise ValueError(f"Unknown pilot sample_id {sample_id!r}. Known IDs: {known_ids}")


def pilot_input_paths(sample_id: str) -> dict[PilotInputName, Path]:
    """Return the blind seismic input arrays for a sample."""

    sample = get_pilot_sample(sample_id)
    return {name: sample.input_path / f"{name}.npy" for name in PILOT_INPUT_NAMES}


def pilot_reference_paths(sample_id: str) -> dict[PilotReferenceName, Path]:
    """Return answer-key/reference arrays for a sample.

    This intentionally reads the answer key and should be used only in evaluation
    or QA code, not when preparing blind inputs for a model.
    """

    sample = get_pilot_sample(sample_id, include_answer_key=True)
    if sample.reference_path is None:
        raise ValueError(f"No reference path is available for sample_id {sample_id!r}")
    return {name: sample.reference_path / f"{name}.npy" for name in PILOT_REFERENCE_NAMES}


def load_pilot_input(
    sample_id: str,
    array_name: PilotInputName = "seismic_3d",
    *,
    mmap_mode: str | None = None,
) -> Any:
    """Load one pilot input array with ``numpy.load``.

    NumPy is imported lazily so manifest/path discovery remains dependency-free.
    """

    path = _checked_array_path(pilot_input_paths(sample_id), array_name)
    return _load_numpy(path, mmap_mode=mmap_mode)


def load_pilot_reference(
    sample_id: str,
    array_name: PilotReferenceName,
    *,
    mmap_mode: str | None = None,
) -> Any:
    """Load one pilot reference array with ``numpy.load``."""

    path = _checked_array_path(pilot_reference_paths(sample_id), array_name)
    return _load_numpy(path, mmap_mode=mmap_mode)


def _checked_array_path(paths: dict[str, Path], array_name: str) -> Path:
    try:
        path = paths[array_name]
    except KeyError as exc:
        known_names = ", ".join(paths)
        raise ValueError(f"Unknown array_name {array_name!r}. Known names: {known_names}") from exc
    if not path.exists():
        raise FileNotFoundError(path)
    return path


def _load_numpy(path: Path, *, mmap_mode: str | None) -> Any:
    try:
        import numpy as np
    except ImportError as exc:
        raise ImportError(
            "Loading fault pilot arrays requires NumPy. Install it in this repo with "
            "`uv add numpy` or run with a NumPy-enabled environment."
        ) from exc

    return np.load(path, allow_pickle=False, mmap_mode=mmap_mode)


@lru_cache
def publication_manifest() -> list[dict[str, Any]]:
    """Return the publication-image acquisition manifest.

    The archive includes source/crop metadata only; image files are produced by
    ``publication_image_acquisition/download_and_crop.py`` when network access is
    available and the resulting crops still need manual QA.
    """

    return _read_json(PUBLICATION_IMAGE_ACQUISITION_DIR / "manifest.json")


def list_publication_sources(
    *,
    class_id: str | None = None,
    role: str | None = None,
    only_downloaded: bool = False,
) -> list[dict[str, Any]]:
    """Filter publication-image source records by class, role, or download status."""

    rows = publication_manifest()
    if class_id is not None:
        rows = [row for row in rows if row["class_id"] == class_id]
    if role is not None:
        rows = [row for row in rows if row["role"] == role]
    if only_downloaded:
        rows = [row for row in rows if publication_crop_path(row["sample_id"]).exists()]
    return rows


def publication_crop_path(sample_id: str) -> Path:
    """Return the expected crop PNG path for a publication-image sample."""

    for row in publication_manifest():
        if row["sample_id"] == sample_id:
            return (
                PUBLICATION_IMAGE_ACQUISITION_DIR
                / row["class_id"]
                / row["role"]
                / f"{sample_id}.png"
            )

    known_ids = ", ".join(row["sample_id"] for row in publication_manifest())
    raise ValueError(f"Unknown publication sample_id {sample_id!r}. Known IDs: {known_ids}")


@lru_cache
def external_sources() -> list[dict[str, str]]:
    """Return metadata for optional external numerical-data acquisition targets."""

    return _read_csv(NUMERICAL_PILOT_AND_ACQUISITION_DIR / "external_sources.csv")

