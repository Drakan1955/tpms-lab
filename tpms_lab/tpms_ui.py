"""TPMS Lab - sidebar panel and Add menu (Blender side)."""
import re

import bpy
from bpy.types import Panel

_iface = bpy.app.translations.pgettext_iface
_CAP = re.compile(r"Capped to (\S+) triangles: Detail (\d+), Refine (\d+)")


def _count(n):
    s = f"{n:,}"
    if str(bpy.app.translations.locale).startswith("it"):
        s = s.replace(",", ".")
    return s


class TPMSLAB_PT_main(Panel):
    bl_label = "TPMS Lab"
    bl_idname = "TPMSLAB_PT_main"
    bl_space_type = 'VIEW_3D'
    bl_region_type = 'UI'
    bl_category = "TPMS Lab"

    def draw(self, context):
        lay = self.layout
        obj = context.active_object
        if obj is None or obj.type != 'MESH' or not obj.tpms_lab.is_tpms:
            lay.operator("mesh.tpms_lab_add", icon='MESH_ICOSPHERE')
            return
        p = obj.tpms_lab

        row = lay.row(align=True)
        row.operator("tpms_lab.variant", icon='FILE_REFRESH')
        row.operator("tpms_lab.surprise", icon='LIGHT_SUN')

        box = lay.box()
        box.label(text="Surface")
        box.prop(p, "kind", text="")
        box.prop(p, "mode", expand=True)
        box.prop(p, "thickness" if p.mode == 'SHEET' else "level")
        if p.mode == 'SHEET':
            box.prop(p, "level")
        else:
            box.prop(p, "invert")
        sub = box.column(align=True)
        sub.prop(p, "kind_b", text="Mix with")
        sub.prop(p, "mix", slider=True)

        box = lay.box()
        box.label(text="Cells and size")
        box.prop(p, "cells", text="")
        box.prop(p, "cell_size")
        box.prop(p, "clip")
        box.prop(p, "edge")
        row = box.row(align=True)
        row.prop(p, "res")
        row.prop(p, "refine")
        if p.mode == 'SHEET':
            box.prop(p, "uniform")
        box.prop(p, "ignore_cap")
        if p.cap_note:
            # two lines, so the note is readable in a narrow sidebar
            m = _CAP.match(p.cap_note)
            if m:
                head = _iface("Capped to %s triangles") % m.group(1)
                tail = _iface("Detail %d, Refine %d") % (int(m.group(2)),
                                                          int(m.group(3)))
            else:
                head, _, tail = p.cap_note.partition(": ")
            col = box.column(align=True)
            col.label(text=head, icon='INFO')
            if tail:
                col.label(text=tail, icon='BLANK1')
        if p.limited:
            box.label(text="Detail lowered to protect memory", icon='ERROR')
        elif p.reduced:
            box.label(text="Reduced while editing; refined when you stop",
                      icon='INFO')

        box = lay.box()
        box.label(text="Deform space")
        col = box.column(align=True)
        col.prop(p, "twist")
        col.prop(p, "taper")
        col.prop(p, "bend")
        col = box.column(align=True)
        col.prop(p, "warp", slider=True)
        col.prop(p, "warp_freq")
        col.prop(p, "warp_seed")

        box = lay.box()
        box.label(text="Genome (random harmonics)")
        box.prop(p, "genome_amount", slider=True)
        row = box.row(align=True)
        row.prop(p, "genome_seed")
        row.prop(p, "genome_terms")
        box.prop(p, "genome_freq")

        box = lay.box()
        box.prop(p, "smooth")
        row = box.row(align=True)
        row.prop(p, "live")
        sub = row.row(align=True)
        sub.active = p.live
        sub.prop(p, "live_quality", text="")
        box.label(text=_iface("%s triangles") % _count(p.tris))
        row = box.row(align=True)
        row.operator("tpms_lab.rebuild", icon='MOD_REMESH')
        row.operator("tpms_lab.freeze", icon='SNAP_ON')


def menu_add(self, context):
    self.layout.operator("mesh.tpms_lab_add", text="TPMS Lab",
                         icon='MESH_ICOSPHERE')


CLASSES = (TPMSLAB_PT_main,)
