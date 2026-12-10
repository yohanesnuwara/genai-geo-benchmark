# genai-geo-benchmark
Open benchmark datasets for GenAI in geoscience

## Fault Benchmarking

The fault benchmark lives in [`fault/`](fault/README.md):

- `numerical_pilot_and_acquisition`: a synthetic NumPy pilot with 18 samples (2 for each of 9 fault classes), blind inputs, answer-key/reference arrays and optional external acquisition scripts.
- `publication_image_acquisition`: publication figure manifests plus a downloader/cropper; image bytes are not included.

Each pilot sample gives the agent three inputs: a picture of the vertical section, 2D arrays (a vertical section and a horizontal slice) and a 3D seismic volume. The figure shows these inputs for each class. The red fault overlays are reference labels and are never shown to the agent.

![Fault benchmark inputs per class: picture, 2D and 3D](fault/numerical_pilot_and_acquisition/figures/class_gallery.png)
