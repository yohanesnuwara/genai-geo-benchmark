# Publication figure acquisition — NOT a populated image dataset

Network downloads were blocked in the execution environment. No publication image bytes are included. The manifest contains 22 planned crops across the nine classes, with source URLs, DOI, figure/panel, role, and coordinates estimated from the actual inspected publisher previews.

Run on an internet-connected machine:

```bash
python -m pip install requests pillow
python download_and_crop.py
```

The script retrieves the original web figures, crops panels, writes PNGs into each class/role directory, and records failures. Crop coordinates are approximate; manually QA every crop. Web previews may be low resolution. Keep source figures and attribution. Check figure-specific rights (especially proprietary seismic/third-party images) before commercial redistribution. No license is granted by this package for the source figures.

Only `input_candidate` panels are candidates for blind inputs; interpreted references, binary masks and class text must not be given to the model. For listric, flower, horst/graben, inversion and polygonal examples, most panels are interpreted or attributes; seek clean counterparts or report the evaluation as interpreted-geometry reasoning. See manifest for details.

This is a first-pass subset of the earlier survey, not an exhaustive acquisition.
