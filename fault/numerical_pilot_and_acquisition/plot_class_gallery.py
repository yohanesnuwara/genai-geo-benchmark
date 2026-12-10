"""Gallery of the schematic pilot: one row per fault class, showing the picture, 2D and 3D views.

Usage (needs numpy + matplotlib):
    python plot_class_gallery.py

Writes one PNG, ./figures/class_gallery.png: one row per class, both samples side by side.
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
PILOT = HERE / "original_schematic_pilot"
OUT = HERE / "figures"
DX = 10  # grid spacing (m)
Y_SLICE, Z_SLICE = 24, 56  # positions of the provided 2D vertical / horizontal sections


def load(class_dir, sid):
    blind, ref = PILOT / "blind_inputs" / sid, class_dir / sid
    return {
        "s3": np.load(blind / "seismic_3d.npy"),
        "s2": np.load(blind / "seismic_2d.npy"),
        "sh": np.load(blind / "seismic_horizontal_2d.npy"),
        "f3": np.load(ref / "fault_id_3d.npy"),
        "f2": np.load(ref / "fault_id_2d.npy"),
        "fh": np.load(ref / "fault_id_horizontal_2d.npy"),
    }


def clip(a):
    return float(np.percentile(np.abs(a), 98))


def overlay(ax, mask, extent):
    ax.contour(mask, levels=[0.5], colors="red", linewidths=0.9, extent=extent, origin="upper")


def panel_picture(ax, d, sid):
    s2 = d["s2"]; nz, nx = s2.shape; v = clip(s2)
    ax.imshow(s2, cmap="gray", vmin=-v, vmax=v, extent=[0, nx * DX, nz * DX, 0])
    ax.set_title(f"{sid} picture (as shown to models)", fontsize=8)
    ax.set_xlabel("x (m)", fontsize=7); ax.set_ylabel("depth (m)", fontsize=7)


def panel_2d_vertical(ax, d, sid):
    s2 = d["s2"]; nz, nx = s2.shape; v = clip(s2)
    ext = [0, nx, nz, 0]
    ax.imshow(s2, cmap="seismic", vmin=-v, vmax=v, extent=ext, aspect="auto")
    overlay(ax, d["f2"], ext)
    ax.set_title(f"{sid} 2D vertical (z,x) @ y={Y_SLICE}  red = fault", fontsize=8)
    ax.set_xlabel("x index", fontsize=7); ax.set_ylabel("z index", fontsize=7)


def panel_2d_horizontal(ax, d, sid):
    sh = d["sh"]; ny, nx = sh.shape; v = clip(sh)
    ext = [0, nx, ny, 0]
    ax.imshow(sh, cmap="seismic", vmin=-v, vmax=v, extent=ext, aspect="auto")
    overlay(ax, d["fh"], ext)
    ax.set_title(f"{sid} 2D horizontal (y,x) @ z={Z_SLICE}", fontsize=8)
    ax.set_xlabel("x index", fontsize=7); ax.set_ylabel("y index", fontsize=7)


def _face_colors(seis, fault, v):
    rgba = plt.get_cmap("gray")((np.clip(seis / v, -1, 1) + 1) / 2)
    rgba[fault > 0] = (1.0, 0.0, 0.0, 1.0)
    return rgba


def panel_3d(ax, d, sid):
    s3, f3 = d["s3"], d["f3"]; nz, ny, nx = s3.shape; v = clip(s3)
    st = 2  # render stride
    zz, xx = np.mgrid[0:nz:st, 0:nx:st]
    # front face (y = 0)
    ax.plot_surface(xx, np.zeros_like(xx), zz, facecolors=_face_colors(s3[::st, 0, ::st], f3[::st, 0, ::st], v),
                    rstride=1, cstride=1, shade=False, linewidth=0)
    # side face (x = nx-1)
    zz2, yy2 = np.mgrid[0:nz:st, 0:ny:st]
    ax.plot_surface(np.full_like(yy2, nx - 1), yy2, zz2,
                    facecolors=_face_colors(s3[::st, ::st, -1], f3[::st, ::st, -1], v),
                    rstride=1, cstride=1, shade=False, linewidth=0)
    # top face (z = 0)
    yy3, xx3 = np.mgrid[0:ny:st, 0:nx:st]
    ax.plot_surface(xx3, yy3, np.zeros_like(xx3),
                    facecolors=_face_colors(s3[0, ::st, ::st], f3[0, ::st, ::st], v),
                    rstride=1, cstride=1, shade=False, linewidth=0)
    ax.set_xlim(0, nx); ax.set_ylim(0, ny); ax.set_zlim(nz, 0)
    ax.set_box_aspect((nx, ny, nz), zoom=1.15)
    ax.view_init(elev=25, azim=-55)
    ax.set_xlabel("x", fontsize=7, labelpad=-6); ax.set_ylabel("y", fontsize=7, labelpad=-6)
    ax.set_zlabel("z (down)", fontsize=7, labelpad=-6)
    ax.tick_params(labelsize=5, pad=-2)
    ax.set_title(f"{sid} 3D volume: top z=0, front y=0, side x={nx-1}", fontsize=8)


PANELS = [panel_picture, panel_2d_vertical, panel_2d_horizontal, panel_3d]


def main():
    OUT.mkdir(exist_ok=True)
    classes = sorted(p for p in (PILOT / "reference_by_class").iterdir() if p.is_dir())
    rows = [[(sid, load(cdir, sid)) for sid in sorted(p.name for p in cdir.iterdir() if p.is_dir())]
            for cdir in classes]
    per_row = max(len(r) for r in rows)
    ncols = len(PANELS) * per_row
    fig = plt.figure(figsize=(5 * ncols, 3.8 * len(rows)))
    fig.suptitle("Schematic fault pilot: all samples per class (picture / 2D vertical / 2D horizontal / 3D)",
                 fontsize=20, y=0.997)
    gs = fig.add_gridspec(len(rows), ncols, width_ratios=[1, 1.1, 1.1, 1.3] * per_row)
    for r, (cdir, samples) in enumerate(zip(classes, rows)):
        for k, (sid, d) in enumerate(samples):
            for c, fn in enumerate(PANELS):
                ax = fig.add_subplot(gs[r, k * len(PANELS) + c], projection="3d" if fn is panel_3d else None)
                fn(ax, d, sid)
                if fn is not panel_3d:
                    ax.tick_params(labelsize=6)
                if k == 0 and c == 0:
                    ax.annotate(cdir.name, xy=(-0.42, 0.5), xycoords="axes fraction", rotation=90,
                                va="center", ha="center", fontsize=13, fontweight="bold")
    fig.tight_layout(rect=(0.01, 0, 1, 0.99))
    path = OUT / "class_gallery.png"
    fig.savefig(path, dpi=100)
    plt.close(fig)
    print("wrote", path)


if __name__ == "__main__":
    main()
