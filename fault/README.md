# Fault Benchmarking Assets

This folder contains two unpacked archives:

- `numerical_pilot_and_acquisition`: an included synthetic schematic pilot with 18 small NumPy scenarios, blind inputs, answer-key/reference arrays, and optional external acquisition scripts.
- `publication_image_acquisition`: publication figure source manifests and a downloader/cropper. It does not include image bytes; downloaded crops require manual QA and rights checks.

Import the `fault` package for stable path and manifest access. Run Python from the repo root so that `fault` is importable. The helper functions return blind-input metadata by default; answer-key/reference paths are exposed only by explicit evaluation helpers.

Example:

```python
import fault

samples = fault.list_pilot_samples()
paths = fault.pilot_input_paths(samples[0].sample_id)
volume = fault.load_pilot_input(samples[0].sample_id, "seismic_3d")
```

The array-loading helpers import NumPy lazily. The bundled acquisition scripts have their own optional dependencies documented in the archive READMEs.

Each pilot sample gives the agent three inputs: a picture of the vertical section, 2D arrays (a vertical section and a horizontal slice) and a 3D seismic volume. The figure shows these inputs for each class. The red fault overlays are reference labels and are never shown to the agent.

![Fault benchmark inputs per class: picture, 2D and 3D](numerical_pilot_and_acquisition/figures/class_gallery.png)

