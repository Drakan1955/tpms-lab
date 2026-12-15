"""TPMS Lab - properties and mesh rebuilding (Blender side)."""
import time
import bpy
import numpy as np
from bpy.props import (BoolProperty, EnumProperty, FloatProperty,
                       IntProperty, IntVectorProperty, StringProperty)
from bpy.types import PropertyGroup

from . import tpms_fields as fields
from . import tpms_mesh as mesher
from . import tpms_estimate as estimate

# while editing live: (grid samples allowed, Newton steps, most smoothing
# passes) for each "Live quality"; Normal is the behaviour of 0.4.0
LIVE_QUALITY = {
    "FAST": (35_000, 2, 0),     # 4 x 4 x 4 cells at Detail 6: well under 1 s
    "NORMAL": (220_000, 4, 1),
    "HIGH": (550_000, 4, 2),
}
LIVE_BUDGET = LIVE_QUALITY["NORMAL"][0]
AUTO_BUDGET = 700_000      # grid samples for the automatic pass at rest
AUTO_DELAY = 0.7           # seconds of rest before that pass starts
HARD_LIMIT = 2_000_000     # grid samples allowed at most (memory, time)
REFINE_BUDGET = 600_000    # vertices the adaptive refinement may add
# most triangles of the pass at rest and of Build at full detail (a value
# to tune): above it Refine, then Detail, are lowered BEFORE building
TRI_CAP = 800_000
# "suspend" blocks the update callbacks while many properties are set
_state = {"suspend": False, "last": 0.0, "name": "", "timer": False}


def suspend(flag):
    _state["suspend"] = bool(flag)


def _params(props):
    return dict(
        kind=props.kind, kind_b=props.kind_b, mix=props.mix,
        cells=tuple(props.cells), res=props.res, cell_size=props.cell_size,
        mode=props.mode, thickness=props.thickness, level=props.level,
        invert=props.invert,
        twist=props.twist, taper=props.taper, bend=props.bend,
        warp=props.warp, warp_freq=props.warp_freq, warp_seed=props.warp_seed,
        genome_amount=props.genome_amount, genome_seed=props.genome_seed,
        genome_terms=props.genome_terms, genome_freq=props.genome_freq,
        uniform=props.uniform, smooth=props.smooth, clip=props.clip, edge=props.edge,
    )


def cap_label(cap):
    if cap >= 1_000_000:
        return "%gM" % round(cap / 1e6, 2)
    return "%gk" % round(cap / 1e3)


def _apply_cap(props, p, refine, use_cap):
    """Estimate the triangles before building and, above TRI_CAP, lower
    Refine and then Detail. Returns the Refine to build with and writes the
    panel note."""
    props.cap_note = ""
    if not use_cap:
        return refine
    res0 = p["res"]
    res, ref, est, capped = estimate.plan(p, refine, TRI_CAP)
    if capped:
        p["res"] = res
        # Edge rounding is given in grid steps: keep the same radius
        p["edge"] = p["edge"] * res / float(res0)
        props.cap_note = "Capped to %s triangles: Detail %d, Refine %d" % (
            cap_label(TRI_CAP), res, ref)
    return ref


def fill_mesh(me, verts, tris):
    me.clear_geometry()
    nv, nf = len(verts), len(tris)
    if nv == 0 or nf == 0:
        return
    me.vertices.add(nv)
    me.vertices.foreach_set("co", verts.astype(np.float32).ravel())
    me.loops.add(nf * 3)
    me.loops.foreach_set("vertex_index", tris.astype(np.int32).ravel())
    me.polygons.add(nf)
    me.polygons.foreach_set("loop_start", np.arange(nf, dtype=np.int32) * 3)
    try:                                  # not writable in recent versions
        me.polygons.foreach_set("loop_total", np.full(nf, 3, dtype=np.int32))
    except Exception:
        pass
    try:
        me.polygons.foreach_set("use_smooth", np.ones(nf, dtype=bool))
    except Exception:
        pass
    me.update(calc_edges=True)


def rebuild(obj, force=False, auto=False):
    props = obj.tpms_lab
    if not props.is_tpms:
        return
    if not (props.live or force):
        return
    p = _params(props)
    live = not (force or auto)
    reduced = False
    iters = 4
    if not force:
        budget = AUTO_BUDGET
        if live:
            budget, iters, max_smooth = LIVE_QUALITY.get(
                props.live_quality, LIVE_QUALITY["NORMAL"])
            if p["smooth"] > max_smooth:     # keep live editing snappy
                p["smooth"] = max_smooth
                reduced = True
            if iters < 4:
                reduced = True
        r = fields.auto_res(p, budget)
        if r != p["res"]:
            p["res"] = r
            reduced = True
        # the refinement waits for the pass at rest
        if live and props.refine > 1:
            reduced = True
    limited = False
    if fields.estimate_samples(p) > HARD_LIMIT:
        p["res"] = fields.auto_res(p, HARD_LIMIT)
        limited = True
    props.reduced = reduced
    props.limited = limited
    if live:
        refine = 1
        props.cap_note = ""
    else:
        # the pass at rest is always capped; Build at full detail and
        # Freeze can be told to ignore the cap
        refine = _apply_cap(props, p, int(props.refine),
                            use_cap=not (force and props.ignore_cap))
    # live: lighter rounded edges; the fold guard is always on
    verts, tris = mesher.generate(p, refine=refine, budget=REFINE_BUDGET,
                                  iters=iters, preview=live)
    fill_mesh(obj.data, verts, tris)
    props.tris = int(len(tris))
    return live and reduced


def _auto_pass():
    """Runs once the user stops editing: rebuilds at higher detail."""
    wait = AUTO_DELAY - (time.time() - _state["last"])
    if wait > 0:
        return wait
    obj = bpy.data.objects.get(_state["name"])
    _state["timer"] = False
    if obj is not None and obj.type == 'MESH' and obj.tpms_lab.is_tpms \
            and obj.tpms_lab.reduced:
        try:
            rebuild(obj, auto=True)
            for area in bpy.context.screen.areas if bpy.context.screen else ():
                area.tag_redraw()
        except Exception:
            pass
    return None


def stop_timer():
    """Remove the pending automatic pass (called when the add-on is unregistered)."""
    try:
        if bpy.app.timers.is_registered(_auto_pass):
            bpy.app.timers.unregister(_auto_pass)
    except Exception:
        pass
    _state["timer"] = False


def _on_change(self, context):
    if _state["suspend"]:
        return
    obj = self.id_data
    if obj is not None and obj.type == 'MESH':
        if rebuild(obj):
            _state["name"] = obj.name
            _state["last"] = time.time()
            if not _state["timer"]:
                _state["timer"] = True
                bpy.app.timers.register(_auto_pass, first_interval=AUTO_DELAY)


class TPMSLabProps(PropertyGroup):
    is_tpms: BoolProperty(default=False)
    live: BoolProperty(
        name="Live update", default=True,
        description="Rebuild the mesh while changing parameters",
        update=_on_change)
    live_quality: EnumProperty(
        name="Live quality",
        items=[("FAST", "Fast", "Coarse preview while you edit: about "
                "35,000 grid samples, quick projection, no smoothing"),
               ("NORMAL", "Normal", "Balanced preview (about 220,000 samples)"),
               ("HIGH", "High", "Finer preview (about 550,000 samples): "
                "slower with many cells")],
        default="FAST",
        description="Detail of the mesh while you change parameters. The "
                    "full quality comes back by itself when you stop")
    reduced: BoolProperty(default=False)
    cap_note: StringProperty(default="")
    ignore_cap: BoolProperty(
        name="Ignore triangle cap", default=False,
        description="Let Build at full detail and Freeze make meshes above "
                    "the triangle cap (slow and heavy). The automatic pass "
                    "when you stop editing stays capped")
    limited: BoolProperty(default=False)
    tris: IntProperty(default=0)

    kind: EnumProperty(name="Surface", items=fields.field_items(),
                       default="GYROID", update=_on_change)
    kind_b: EnumProperty(name="Mix with", items=fields.field_items(),
                         default="SCHWARZ_D", update=_on_change)
    mix: FloatProperty(name="Mix", min=0.0, max=1.0, default=0.0,
                       update=_on_change,
                       description="Blend between the two surface fields")

    cells: IntVectorProperty(name="Cells", size=3, min=1, max=12,
                             default=(2, 2, 2), update=_on_change)
    cell_size: FloatProperty(name="Cell size", min=0.01, max=100.0,
                             default=1.0, subtype='DISTANCE', update=_on_change)
    res: IntProperty(name="Detail", min=6, max=64, default=16,
                     update=_on_change,
                     description="Samples per cell: higher means finer triangles")
    refine: IntProperty(
        name="Refine", min=1, max=3, default=2, update=_on_change,
        description="Adaptive detail: where the shape bends faster than the "
                    "grid can follow, its cubes are split into 2 or 3 per "
                    "side (1 = off). Applied when you stop editing and by "
                    "Build at full detail")

    mode: EnumProperty(
        name="Mode",
        items=[("SHEET", "Sheet", "Thin wall following the surface"),
               ("SOLID", "Solid", "Solid on one side of the surface")],
        default="SHEET", update=_on_change)
    thickness: FloatProperty(name="Thickness", min=0.02, max=1.5, default=0.35,
                             update=_on_change,
                             description="Wall thickness in field units; "
                                         "thin walls need no extra Detail")
    level: FloatProperty(name="Level", min=-1.0, max=1.0, default=0.0,
                         update=_on_change,
                         description="Iso-level: shifts the surface")
    invert: BoolProperty(name="Invert", default=False, update=_on_change)

    twist: FloatProperty(name="Twist", subtype='ANGLE', min=-6.2832,
                         max=6.2832, default=0.0, update=_on_change)
    taper: FloatProperty(name="Taper", min=-0.8, max=0.8, default=0.0,
                         update=_on_change)
    bend: FloatProperty(name="Bend", min=-1.0, max=1.0, default=0.0,
                        update=_on_change)
    warp: FloatProperty(name="Warp", min=0.0, max=1.0, default=0.0,
                        update=_on_change,
                        description="Smooth random distortion of space")
    warp_freq: FloatProperty(name="Warp frequency", min=0.3, max=6.0,
                             default=1.5, update=_on_change)
    warp_seed: IntProperty(name="Warp seed", min=0, max=99999, default=1,
                           update=_on_change)

    genome_amount: FloatProperty(
        name="Genome", min=0.0, max=1.0, default=0.0, update=_on_change,
        description="Amount of random harmonics mixed into the field")
    genome_seed: IntProperty(name="Genome seed", min=0, max=999999,
                             default=1, update=_on_change)
    genome_terms: IntProperty(name="Terms", min=1, max=12, default=4,
                              update=_on_change)
    genome_freq: IntProperty(
        name="Complexity", min=1, max=3, default=1, update=_on_change,
        description="Highest harmonic: 1 gives smooth large forms, 3 finer detail")
    uniform: BoolProperty(
        name="Uniform wall", default=False, update=_on_change,
        description="Keep the wall the same thickness everywhere, also "
                    "where the space is stretched (strong Warp, Genome)")
    smooth: IntProperty(
        name="Smoothing", min=0, max=20, default=2, update=_on_change,
        description="Passes that even out the triangles without changing "
                    "the shape")

    edge: FloatProperty(
        name="Edge rounding", min=0.5, max=4.0, default=2.0, update=_on_change,
        description="Radius of the rounded cut edges, in mesh steps: low "
                    "values give sharper edges, high values softer ones. A "
                    "thin wall is never rounded beyond a half-round rim")
    clip: EnumProperty(
        name="Shape",
        items=[("BOX", "Box", ""), ("SPHERE", "Sphere", ""),
               ("CYLINDER", "Cylinder", "")],
        default="BOX", update=_on_change)
