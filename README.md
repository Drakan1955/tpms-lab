# TPMS Lab

Sculptural forms from **triply periodic minimal surfaces** (TPMS), for Blender 4.2 and later.

Gyroid, Schwarz P and D, Neovius, I-WP and Fischer-Koch S, as smooth, closed meshes you can edit in real time.

## Features

- **Sheet** (thin wall) or **Solid**, with adjustable thickness and level.
- **Mix** any two surfaces.
- **Deform space**: twist, taper, bend and warp.
- Random harmonic **genome** for endless new forms, with **Variant** and **Surprise** buttons.
- Clip to a **box, sphere or cylinder**, with smooth rounded cut edges.
- **Real-time editing** (Fast, Normal, High) and automatic refinement when you stop editing.
- Triangle cap (800,000) to keep Blender responsive; can be bypassed for a final build.
- Interface in **English and Italian**.

## Installation

- **Blender Extensions**: search for "TPMS Lab" in *Edit > Preferences > Get Extensions*.
- **From a release**: download `tpms_lab_v1_0_0.zip` from the [Releases](../../releases) page and install it with *Edit > Preferences > Add-ons > Install from Disk*.

The panel is in the 3D Viewport sidebar (N), tab **TPMS Lab**, or in *Add > Mesh > TPMS Lab*.
To use the Italian interface: *Edit > Preferences > Interface > Translation*, choose Italiano and enable Interface and Tooltips.

## Documentation

PDF manuals are attached to each [release](../../releases):

- English: `TPMS_Lab_Manual_EN.pdf`
- Italiano: `TPMS_Lab_Manuale_IT.pdf`

The Word sources are in [`docs/`](docs).

## Quality check

`tools/tpms_lab_quality_check.py` builds a reference case and several variants and measures sharp edges, folded triangles and poor triangles. Run it in Blender's Text Editor, or from a terminal with `python tools/tpms_lab_quality_check.py <folder that contains tpms_lab>`.

## License

GPL-3.0-or-later. See [LICENSE](LICENSE).

By Drakan.
