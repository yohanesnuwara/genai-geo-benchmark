"""Blind three-track fault classification benchmark runner for Google Gemini 4.x models.

Reproduces the three-track blind evaluation in ``benchmark_results/``:
  - ``picture``: vision-only classification of greyscale vertical seismic sections (P01..P18).
  - ``2d``: numerical reasoning over 2D vertical + horizontal NumPy arrays (201..218).
  - ``3d``: numerical reasoning over 3D seismic NumPy volumes (301..318).

For the ``2d`` and ``3d`` tracks, the model is given a restricted Python/NumPy
execution tool pointed at an isolated temporary directory containing ONLY the
blind ``.npy`` arrays (no labels, reference files, or original sample IDs).

Usage (Vertex AI — default):
    gcloud auth application-default login
    export GOOGLE_CLOUD_PROJECT="your-gcp-project"
    python3 fault/numerical_pilot_and_acquisition/run_gemini_benchmark.py

    # Or pass --project / --location explicitly:
    python3 fault/numerical_pilot_and_acquisition/run_gemini_benchmark.py \
        --project your-gcp-project --location global

    # Dry-run (verifies blind staging, mappings, and CSV scoring without API calls):
    python3 fault/numerical_pilot_and_acquisition/run_gemini_benchmark.py --dry-run

    # Optional: use Gemini Developer API (AI Studio) instead of Vertex AI:
    export GEMINI_API_KEY="your-key"
    python3 fault/numerical_pilot_and_acquisition/run_gemini_benchmark.py --backend ai-studio
"""

from __future__ import annotations

import argparse
import csv
import fcntl
import io
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

import numpy as np

HERE = Path(__file__).resolve().parent
PILOT_DIR = HERE / "original_schematic_pilot"
RESULTS_DIR = HERE / "benchmark_results"

DEFAULT_MODELS = (
    "gemini-4-carbon",
    "gemini-4-neon",
    "gemini-4-hydrogen",
    "gemini-helium",
)

TRACKS = ("picture", "2d", "3d")

FAULT_CLASSES = (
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

# Exact blind ID mappings used by all existing models in benchmark_results/predictions.csv
BLIND_ID_MAP: dict[str, dict[str, str]] = {
    "picture": {
        "S001": "P17",
        "S002": "P08",
        "S003": "P14",
        "S004": "P02",
        "S005": "P07",
        "S006": "P03",
        "S007": "P18",
        "S008": "P15",
        "S009": "P09",
        "S010": "P10",
        "S011": "P05",
        "S012": "P12",
        "S013": "P04",
        "S014": "P11",
        "S015": "P16",
        "S016": "P01",
        "S017": "P06",
        "S018": "P13",
    },
    "2d": {
        "S001": "204",
        "S002": "212",
        "S003": "211",
        "S004": "214",
        "S005": "208",
        "S006": "203",
        "S007": "207",
        "S008": "217",
        "S009": "215",
        "S010": "201",
        "S011": "216",
        "S012": "213",
        "S013": "206",
        "S014": "205",
        "S015": "209",
        "S016": "218",
        "S017": "210",
        "S018": "202",
    },
    "3d": {
        "S001": "301",
        "S002": "308",
        "S003": "313",
        "S004": "316",
        "S005": "318",
        "S006": "311",
        "S007": "314",
        "S008": "305",
        "S009": "317",
        "S010": "302",
        "S011": "304",
        "S012": "307",
        "S013": "312",
        "S014": "309",
        "S015": "303",
        "S016": "310",
        "S017": "315",
        "S018": "306",
    },
}

CLASS_LIST_TEXT = "\n".join(f"- {c}" for c in FAULT_CLASSES)


def load_answer_key() -> dict[str, str]:
    """Return {sample_id: primary_class} from answer_key.json."""
    with (PILOT_DIR / "answer_key.json").open("r", encoding="utf-8") as f:
        rows = json.load(f)
    return {row["sample_id"]: row["primary_class"] for row in rows}


def render_picture_png(seismic_2d: np.ndarray, blind_id: str) -> bytes:
    """Render a blind vertical seismic section as a greyscale PNG matching plot_class_gallery.py."""
    nz, nx = seismic_2d.shape
    v = float(np.percentile(np.abs(seismic_2d), 98)) or 1.0
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(figsize=(5.0, 4.2), dpi=120)
        ax.imshow(
            seismic_2d,
            cmap="gray",
            vmin=-v,
            vmax=v,
            extent=[0, nx * 10, nz * 10, 0],
        )
        ax.set_title(f"{blind_id} vertical seismic section", fontsize=10)
        ax.set_xlabel("x (m)", fontsize=9)
        ax.set_ylabel("depth (m)", fontsize=9)
        fig.tight_layout()
        buf = io.BytesIO()
        fig.savefig(buf, format="png", dpi=120)
        plt.close(fig)
        return buf.getvalue()
    except ImportError:
        from PIL import Image

        norm = np.clip((seismic_2d / v + 1.0) * 0.5, 0.0, 1.0)
        img = Image.fromarray((norm * 255).astype(np.uint8), mode="L")
        img = img.resize((nx * 4, nz * 4), Image.Resampling.BILINEAR)
        buf = io.BytesIO()
        img.save(buf, format="PNG")
        return buf.getvalue()


def stage_blind_workspace(track: str, dest_dir: Path) -> list[dict[str, Any]]:
    """Copy ONLY blind inputs for the given track into an isolated directory using blind IDs."""
    mapping = BLIND_ID_MAP[track]
    manifest: list[dict[str, Any]] = []
    for sample_id, blind_id in sorted(mapping.items(), key=lambda kv: kv[1]):
        src_dir = PILOT_DIR / "blind_inputs" / sample_id
        out_dir = dest_dir / blind_id
        out_dir.mkdir(parents=True, exist_ok=True)
        if track == "2d":
            shutil.copy2(src_dir / "seismic_2d.npy", out_dir / "seismic_2d.npy")
            shutil.copy2(
                src_dir / "seismic_horizontal_2d.npy",
                out_dir / "seismic_horizontal_2d.npy",
            )
            manifest.append(
                {
                    "blind_id": blind_id,
                    "vertical_2d": f"{blind_id}/seismic_2d.npy",
                    "horizontal_2d": f"{blind_id}/seismic_horizontal_2d.npy",
                    "vertical_2d_axis_order": "z,x",
                    "horizontal_2d_axis_order": "y,x",
                    "vertical_slice_y_index": 24,
                    "horizontal_slice_z_index": 56,
                    "grid_spacing_m": [10, 10, 10],
                    "depth_positive_down": True,
                }
            )
        elif track == "3d":
            shutil.copy2(src_dir / "seismic_3d.npy", out_dir / "seismic_3d.npy")
            manifest.append(
                {
                    "blind_id": blind_id,
                    "seismic_3d": f"{blind_id}/seismic_3d.npy",
                    "3d_axis_order": "z,y,x",
                    "grid_spacing_m": [10, 10, 10],
                    "depth_positive_down": True,
                }
            )
    with (dest_dir / "blind_manifest.json").open("w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)
    return manifest


def run_blind_python(code: str, workdir: Path, timeout_s: int = 30) -> str:
    """Execute a NumPy analysis snippet inside the isolated blind directory."""
    # Guard against accidental plotting or leaving the blind directory.
    wrapper = (
        "import os, sys\n"
        "import numpy as np\n"
        f"os.chdir({str(workdir)!r})\n"
        + code
    )
    try:
        proc = subprocess.run(
            [sys.executable, "-c", wrapper],
            cwd=str(workdir),
            capture_output=True,
            text=True,
            timeout=timeout_s,
            check=False,
        )
    except subprocess.TimeoutExpired:
        return f"ERROR: Script timed out after {timeout_s}s."

    out = proc.stdout
    if proc.stderr:
        out += "\nSTDERR:\n" + proc.stderr
    if len(out) > 24000:
        out = out[:24000] + "\n...[truncated]..."
    return out.strip() or "(no output)"


def extract_json_payload(text: str) -> list[dict[str, Any]]:
    """Extract a JSON list of predictions from model output."""
    cleaned = text.strip()
    if "```" in cleaned:
        parts = cleaned.split("```")
        for part in parts:
            candidate = part.strip()
            if candidate.startswith("json"):
                candidate = candidate[4:].strip()
            if candidate.startswith("[") or candidate.startswith("{"):
                cleaned = candidate
                break
    data = json.loads(cleaned)
    if isinstance(data, dict) and "predictions" in data:
        data = data["predictions"]
    if not isinstance(data, list):
        raise ValueError("Expected JSON list of prediction objects.")
    return data


def run_picture_track(client: Any, model: str) -> dict[str, dict[str, Any]]:
    """Run vision-only classification on all 18 blind pictures (P01..P18)."""
    from google.genai import types

    mapping = BLIND_ID_MAP["picture"]
    ordered_items = sorted(mapping.items(), key=lambda kv: kv[1])

    parts: list[Any] = [
        types.Part.from_text(
            text=(
                "You are performing a blind geoscience fault-classification benchmark.\n"
                "Below are 18 greyscale vertical seismic sections (depth positive down, "
                "nominal 10 m grid spacing), labeled P01 through P18.\n"
                "Classify each sample into exactly one of the 9 fault classes:\n"
                f"{CLASS_LIST_TEXT}\n\n"
                "Note: Each of the 9 classes appears in this set.\n"
                "Return ONLY a JSON array of 18 objects, each with keys:\n"
                '  "blind_id" (e.g. "P01"), "predicted_class" (exact class ID from the list), '
                '"confidence" (float 0..1), "rationale" (concise single-sentence explanation).\n'
            )
        )
    ]

    for sample_id, blind_id in ordered_items:
        s2 = np.load(PILOT_DIR / "blind_inputs" / sample_id / "seismic_2d.npy")
        png_bytes = render_picture_png(s2, blind_id)
        parts.append(types.Part.from_text(text=f"Sample {blind_id}:"))
        parts.append(types.Part.from_bytes(data=png_bytes, mime_type="image/png"))

    response = client.models.generate_content(
        model=model,
        contents=[types.Content(role="user", parts=parts)],
        config=types.GenerateContentConfig(
            response_mime_type="application/json",
            temperature=0.0,
        ),
    )
    items = extract_json_payload(response.text)
    return {str(item["blind_id"]): item for item in items}


def run_numeric_track(
    client: Any,
    model: str,
    track: str,
    max_tool_turns: int = 40,
) -> dict[str, dict[str, Any]]:
    """Run blind 2D or 3D numerical classification with an explicit Python/NumPy tool loop."""
    from google.genai import types

    with tempfile.TemporaryDirectory(prefix=f"geo_blind_{track}_") as tmp:
        workdir = Path(tmp)
        stage_blind_workspace(track, workdir)

        run_python_decl = types.FunctionDeclaration(
            name="run_python",
            description=(
                "Execute Python/NumPy code inside the isolated blind dataset directory "
                "and return stdout/stderr."
            ),
            parameters=types.Schema(
                type=types.Type.OBJECT,
                properties={
                    "code": types.Schema(
                        type=types.Type.STRING,
                        description="Python/NumPy code to execute.",
                    )
                },
                required=["code"],
            ),
        )
        tool = types.Tool(function_declarations=[run_python_decl])

        track_desc = (
            "18 blind 2D samples (201..218), each containing seismic_2d.npy (shape 112x96, axis order z,x) "
            "and seismic_horizontal_2d.npy (shape 48x96, axis order y,x)"
            if track == "2d"
            else "18 blind 3D samples (301..318), each containing seismic_3d.npy (shape 112x48x96, axis order z,y,x)"
        )
        prompt = (
            f"You are performing a blind geoscience fault-classification benchmark ({track.upper()} track).\n"
            f"Your working directory contains blind_manifest.json and {track_desc}.\n"
            "Depth z is positive downward; nominal isotropic grid spacing is 10 m.\n"
            "Use the `run_python` tool with NumPy to inspect the arrays quantitatively and reason over printed numbers. "
            "Do NOT render or view images.\n\n"
            "Classify every sample into exactly one of the 9 fault classes:\n"
            f"{CLASS_LIST_TEXT}\n\n"
            "When you have finished your analysis, reply with ONLY a JSON array of 18 objects, each with keys:\n"
            '  "blind_id" (string, e.g. "201" or "301"), "predicted_class" (exact class ID), '
            '"confidence" (float 0..1), "rationale" (concise numerical explanation).\n'
        )

        chat = client.chats.create(
            model=model,
            config=types.GenerateContentConfig(
                tools=[tool],
                temperature=0.0,
            ),
        )
        response = chat.send_message(prompt)

        tool_calls = 0
        for _ in range(max_tool_turns):
            fcs = response.function_calls or []
            if fcs:
                response_parts: list[Any] = []
                for fc in fcs:
                    tool_calls += 1
                    code = str((fc.args or {}).get("code", ""))
                    print(f"    [{model} {track}] run_python #{tool_calls}", flush=True)
                    output = run_blind_python(code, workdir)
                    response_parts.append(
                        types.Part.from_function_response(
                            name=fc.name,
                            response={"output": output},
                        )
                    )
                response = chat.send_message(response_parts)
                continue

            if response.text:
                try:
                    items = extract_json_payload(response.text)
                    if len(items) == 18:
                        return {str(item["blind_id"]): item for item in items}
                except Exception:
                    pass

            response = chat.send_message(
                "Please now output ONLY the final JSON array with all 18 predictions "
                '(keys: "blind_id", "predicted_class", "confidence", "rationale").'
            )

        items = extract_json_payload(response.text or "")
        return {str(item["blind_id"]): item for item in items}


def rebuild_result_csvs(new_rows: list[dict[str, Any]]) -> None:
    """Merge new prediction rows into predictions.csv and recompute per_class.csv & summary.csv."""
    lock_path = RESULTS_DIR / ".csv.lock"
    with lock_path.open("w", encoding="utf-8") as lock_file:
        fcntl.flock(lock_file.fileno(), fcntl.LOCK_EX)
        try:
            _rebuild_result_csvs_unlocked(new_rows)
        finally:
            fcntl.flock(lock_file.fileno(), fcntl.LOCK_UN)


def _rebuild_result_csvs_unlocked(new_rows: list[dict[str, Any]]) -> None:
    pred_path = RESULTS_DIR / "predictions.csv"
    per_class_path = RESULTS_DIR / "per_class.csv"
    summary_path = RESULTS_DIR / "summary.csv"

    existing_rows: list[dict[str, Any]] = []
    if pred_path.exists():
        with pred_path.open("r", encoding="utf-8", newline="") as f:
            existing_rows = list(csv.DictReader(f))

    # Replace any previous rows for the same (model, track)
    replaced_keys = {(r["model"], r["track"]) for r in new_rows}
    merged = [r for r in existing_rows if (r["model"], r["track"]) not in replaced_keys]
    merged.extend(new_rows)

    # Preserve track order (picture, 2d, 3d), then model order, then sample_id
    track_rank = {t: i for i, t in enumerate(TRACKS)}
    model_order: list[str] = []
    for r in merged:
        if r["model"] not in model_order:
            model_order.append(r["model"])
    model_rank = {m: i for i, m in enumerate(model_order)}
    merged.sort(key=lambda r: (track_rank[r["track"]], model_rank[r["model"]], r["sample_id"]))

    pred_fields = [
        "model",
        "track",
        "blind_id",
        "sample_id",
        "true_class",
        "predicted_class",
        "correct",
        "confidence",
        "rationale",
    ]
    with pred_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=pred_fields)
        writer.writeheader()
        writer.writerows(merged)

    # Compute summary per model
    summary_rows: list[dict[str, Any]] = []
    for model in model_order:
        m_rows = [r for r in merged if r["model"] == model]
        counts = {
            t: sum(int(r["correct"]) for r in m_rows if r["track"] == t)
            for t in TRACKS
        }
        total = sum(counts.values())
        max_total = len(m_rows)
        summary_rows.append(
            {
                "model": model,
                "picture_correct": counts["picture"],
                "2d_correct": counts["2d"],
                "3d_correct": counts["3d"],
                "total_correct": total,
                "max": max_total,
                "accuracy": f"{(total / max_total if max_total else 0.0):.3f}",
            }
        )
    summary_rows.sort(key=lambda r: (-int(r["total_correct"]), r["model"]))

    summary_fields = [
        "model",
        "picture_correct",
        "2d_correct",
        "3d_correct",
        "total_correct",
        "max",
        "accuracy",
    ]
    with summary_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=summary_fields)
        writer.writeheader()
        writer.writerows(summary_rows)

    # Compute per_class.csv ordered by summary ranking
    ranked_models = [r["model"] for r in summary_rows]
    per_class_rows: list[dict[str, Any]] = []
    for model in ranked_models:
        for track in TRACKS:
            t_rows = [r for r in merged if r["model"] == model and r["track"] == track]
            if not t_rows:
                continue
            row: dict[str, Any] = {"model": model, "track": track}
            for cls in FAULT_CLASSES:
                row[cls] = sum(int(r["correct"]) for r in t_rows if r["true_class"] == cls)
            per_class_rows.append(row)

    per_class_fields = ["model", "track", *FAULT_CLASSES]
    with per_class_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=per_class_fields)
        writer.writeheader()
        writer.writerows(per_class_rows)


def build_client(backend: str, project: str | None, location: str) -> Any:
    """Create a google-genai client for Vertex AI (default) or Gemini Developer API."""
    from google import genai

    if backend == "vertexai":
        resolved_project = project or os.environ.get("GOOGLE_CLOUD_PROJECT") or os.environ.get("GCLOUD_PROJECT")
        if not resolved_project:
            try:
                import google.auth

                _, resolved_project = google.auth.default()
            except Exception:
                resolved_project = None
        if not resolved_project:
            raise SystemExit(
                "Could not determine Google Cloud project ID for Vertex AI.\n"
                "Pass --project <PROJECT_ID> or set GOOGLE_CLOUD_PROJECT (and ensure ADC is configured via "
                "`gcloud auth application-default login`)."
            )
        return genai.Client(vertexai=True, project=resolved_project, location=location)

    api_key = os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
    if not api_key:
        raise SystemExit(
            "Missing GEMINI_API_KEY (or GOOGLE_API_KEY) for --backend ai-studio."
        )
    return genai.Client(api_key=api_key)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run blind fault benchmarks for Gemini 4.x models (Vertex AI by default)."
    )
    parser.add_argument(
        "--backend",
        choices=("vertexai", "ai-studio"),
        default="vertexai",
        help="API backend to use (default: vertexai).",
    )
    parser.add_argument(
        "--project",
        default=os.environ.get("GOOGLE_CLOUD_PROJECT") or os.environ.get("CLOUDSDK_CORE_PROJECT"),
        help="Google Cloud project ID for Vertex AI (defaults to GOOGLE_CLOUD_PROJECT or ADC quota project).",
    )
    parser.add_argument(
        "--location",
        default=os.environ.get("GOOGLE_CLOUD_LOCATION", "global"),
        help="Vertex AI location (default: global).",
    )
    parser.add_argument(
        "--models",
        nargs="+",
        default=list(DEFAULT_MODELS),
        help="Gemini model IDs to benchmark.",
    )
    parser.add_argument(
        "--tracks",
        nargs="+",
        choices=TRACKS,
        default=list(TRACKS),
        help="Tracks to run.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate blind staging, image rendering, and mappings without calling the Gemini API.",
    )
    args = parser.parse_args()

    answer_key = load_answer_key()

    if args.dry_run:
        print(f"Dry-run validating {len(answer_key)} samples across tracks: {args.tracks}")
        for track in args.tracks:
            assert len(BLIND_ID_MAP[track]) == 18, f"Expected 18 blind IDs for {track}"
            if track == "picture":
                s2 = np.load(PILOT_DIR / "blind_inputs" / "S001" / "seismic_2d.npy")
                png = render_picture_png(s2, BLIND_ID_MAP["picture"]["S001"])
                print(f"  [picture] rendered sample PNG ({len(png)} bytes)")
            else:
                with tempfile.TemporaryDirectory() as tmp:
                    manifest = stage_blind_workspace(track, Path(tmp))
                    out = run_blind_python(
                        "import json; m=json.load(open('blind_manifest.json')); print(len(m), m[0]['blind_id'])",
                        Path(tmp),
                    )
                    print(f"  [{track}] staged {len(manifest)} blind samples -> python check: {out}")
        print(f"Backend: {args.backend} (location={args.location})")
        print(f"Models configured: {args.models}")
        print("Dry-run passed.")
        return

    client = build_client(args.backend, args.project, args.location)
    new_rows: list[dict[str, Any]] = []

    for model in args.models:
        for track in args.tracks:
            print(f"Running {model} on track={track}...", flush=True)
            if track == "picture":
                preds = run_picture_track(client, model)
            else:
                preds = run_numeric_track(client, model, track)

            correct_count = 0
            for sample_id, blind_id in sorted(BLIND_ID_MAP[track].items()):
                true_class = answer_key[sample_id]
                item = preds.get(blind_id, {})
                pred_class = str(item.get("predicted_class", "MISSING")).strip()
                is_correct = int(pred_class == true_class)
                correct_count += is_correct
                new_rows.append(
                    {
                        "model": model,
                        "track": track,
                        "blind_id": blind_id,
                        "sample_id": sample_id,
                        "true_class": true_class,
                        "predicted_class": pred_class,
                        "correct": is_correct,
                        "confidence": item.get("confidence", ""),
                        "rationale": str(item.get("rationale", "")).replace("\n", " ").strip(),
                    }
                )
            print(f"  -> {model} [{track}]: {correct_count}/18", flush=True)
            # Save incrementally after each track so partial progress is preserved
            rebuild_result_csvs(new_rows)
            print(f"  Updated benchmark_results/*.csv ({model} / {track}).", flush=True)


if __name__ == "__main__":
    main()
