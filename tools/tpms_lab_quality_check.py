"""TPMS Lab - automatic mesh quality check.

Builds the reference case and its variants with the mesher of the installed
add-on and measures, for each mesh:
  max angle      largest angle between the normals of adjacent triangles
  >60 verts      vertices of pairs sharper than 60 degrees
  folded         pairs folded back (more than 150 degrees)
  q<0.1          triangles of poor shape (quality 1 = equilateral)

Run it in Blender (Scripting workspace: open this file, Run Script; the
table appears in the system console and in the Info editor) or outside
Blender with Python and numpy:
    python tpms_lab_quality_check.py <folder that contains tpms_lab>
It changes nothing in the scene.
"""
import importlib
import importlib.util
import sys
import time

# -- thresholds -------------------------------------------------------------
MAX_FOLDED = 0           # folded pairs allowed
MAX_SHARP_SHARE = 0.002  # share of vertices on pairs sharper than 60 degrees
MAX_POOR_SHARE = 0.001   # share of triangles with quality below 0.1

BASE = dict(kind="GYROID", mode="SHEET", thickness=0.35, cells=(2, 2, 2),
            res=16, smooth=2, clip="BOX", edge=2.0)
CASES = [
    ("Reference (Sheet 0.35, Box)", {}),
    ("Solid", dict(mode="SOLID")),
    ("Edge rounding 1", dict(edge=1.0)),
    ("Edge rounding 4", dict(edge=4.0)),
    ("Edge rounding 4, Detail 24", dict(edge=4.0, res=24)),
    ("Sheet 0.6, Edge rounding 4", dict(thickness=0.6, edge=4.0)),
    ("Twist 1.0", dict(twist=1.0)),
    ("Genome 0.3", dict(genome_amount=0.3, genome_seed=7, genome_terms=4)),
    ("Sheet 0.15 (thin)", dict(thickness=0.15)),
    ("Solid, Sphere", dict(mode="SOLID", clip="SPHERE")),
]
REFINE = 2


def _load():
    try:
        import bpy  # noqa: F401  (inside Blender: the installed add-on)
        return (importlib.import_module("tpms_lab.tpms_mesh"),
                importlib.import_module("tpms_lab.tpms_guard"))
    except ImportError:
        pass
    # outside Blender: load the modules of the package without its
    # Blender-only __init__
    import os
    import types
    root = sys.argv[1] if len(sys.argv) > 1 else "."
    pkg_dir = os.path.join(root, "tpms_lab")
    pkg = types.ModuleType("tpms_lab")
    pkg.__path__ = [pkg_dir]
    sys.modules["tpms_lab"] = pkg
    mods = []
    for name in ("tpms_mesh", "tpms_guard"):
        spec = importlib.util.spec_from_file_location(
            "tpms_lab." + name, os.path.join(pkg_dir, name + ".py"))
        m = importlib.util.module_from_spec(spec)
        sys.modules["tpms_lab." + name] = m
        spec.loader.exec_module(m)
        mods.append(m)
    return mods


def main():
    mesh, guard = _load()
    rows = []
    ok_all = True
    print("\nTPMS Lab quality check (Refine %d)" % REFINE)
    print("%-30s %8s %8s %6s %9s %7s %6s %6s  %s" % (
        "case", "verts", "tris", "time", "max angle", ">60 v", "folded", "q<0.1", "result"))
    for name, kw in CASES:
        p = dict(BASE, **kw)
        t = time.time()
        verts, tris = mesh.generate(p, refine=REFINE)
        dt = time.time() - t
        c = guard.check(verts.astype("float64"), tris)
        ok = (c["folded_pairs"] <= MAX_FOLDED
              and c["sharp_vertices"] <= MAX_SHARP_SHARE * len(verts)
              and c["poor_triangles"] <= MAX_POOR_SHARE * len(tris))
        ok_all &= ok
        print("%-30s %8d %8d %5.1fs %8.1f° %7d %6d %6d  %s" % (
            name, len(verts), len(tris), dt, c["max_angle"], c["sharp_vertices"],
            c["folded_pairs"], c["poor_triangles"], "PASS" if ok else "FAIL"))
        rows.append((name, c, ok))
    print("Overall: %s  (folded <= %d, >60 vertices <= %.1f%%, q<0.1 <= %.1f%%)\n" % (
        "PASS" if ok_all else "FAIL", MAX_FOLDED, 100 * MAX_SHARP_SHARE, 100 * MAX_POOR_SHARE))
    return rows, ok_all


if __name__ == "__main__":
    main()
