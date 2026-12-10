# Numerical benchmark — original schematic pilot + external acquisition scripts

No external numerical files could be downloaded in this environment. The included numerical arrays are newly constructed illustrative models, **not** from RGM, Zenodo, F3, GemPy or publications. They are included separately so the user can run an initial proof of concept. They are not physically validated or expert-reviewed and must not be reported as a real seismic benchmark.

## Included pilot
18 scenarios (2 per class), 112×48×96 float32 amplitude volumes; each has a matching vertical 112×96 section and horizontal 48×96 section. Each scenario also contains fault IDs, relative stratigraphic coordinates, lithology and fault points in the reference directory. Synthetic seismic = normal-incidence reflectivity convolved with a Ricker-like wavelet, smoothed, noisy, standardized; no wave-equation simulation or migration. Depth positive down; nominal isotropic spacing 10 m.

The flower cases are branching uplift/subsidence analogues, not verified 3D strike-slip kinematics. The inversion cases approximate contrasting offsets versus depth, not a mechanically restored deformation sequence. Polygonal faults are a Voronoi analogue. Horst/graben cases illustrate a graben. Thrusts use low-angle planar reverse geometry. The primary class is construction intent, not independently expert-verified.

For blind inference copy only `original_schematic_pilot/blind_inputs` and `blind_manifest.json` to the agent; do not expose reference paths, class labels, generator or answer key. IDs are sequential by class in this small pilot: randomly reassign IDs for actual benchmarking. All scenarios are small and share a generator; not suitable for claims about field generalization.

## External data
See `external_sources.csv` and `acquire_external.py`. The latter is an untested online acquisition utility; it does not assert positive/negative flower labels. Check source licences (particularly NZ3D noncommercial), geometry, and class evidence before use. No external data licences are granted by this archive.

```bash
python -m pip install numpy scipy requests segyio modelscope
python acquire_external.py --f3
python acquire_external.py --thrust
# Large downloads require explicit selection:
python acquire_external.py --flower
python acquire_external.py --thrust --large
```

The source generators require separate setup (see external_sources.csv). Their examples were not executed.

## Class gallery
`python plot_class_gallery.py` (needs numpy and matplotlib) writes one PNG, `figures/class_gallery.png`.

![Fault class gallery](figures/class_gallery.png)

It has one row per class, with both samples side by side. Each sample has four panels:
1. The vertical section as a greyscale picture.
2. The 2D vertical section, with true faults outlined in red.
3. The 2D horizontal slice at z=56.
4. A 3D cube showing the top, front and side faces, with fault voxels in red.

The figures use the reference fault IDs, so do not share them with blind agents.

## Blind LLM benchmark results
`benchmark_results/` holds the three-track blind classification run. Each track used its own random sample IDs, and no labels were given to the models.
- Picture: vision only.
- 2D and 3D: numpy allowed, but the model reasons over printed numbers.

Files:
- `summary.csv`: correct out of 18 per track and model.
- `per_class.csv`: correct out of 2 per class.
- `predictions.csv`: every prediction with blind ID, true class, confidence and rationale.

`predictions.csv` contains the answer key, so do not share it with blind agents.
