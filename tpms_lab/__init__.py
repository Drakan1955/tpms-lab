bl_info = {
    "name": "TPMS Lab",
    "author": "Drakan",
    "version": (1, 0, 0),
    "blender": (4, 2, 0),
    "location": "View3D > Sidebar (N) > TPMS Lab  |  Add > Mesh > TPMS Lab",
    "description": "Triply periodic minimal surfaces (gyroid, Schwarz P/D, Neovius, I-WP, "
                   "Fischer-Koch S) with mixing, space deformation and random harmonic "
                   "genomes for endless new forms",
    "category": "Add Mesh",
}

import bpy
from bpy.props import PointerProperty

from . import tpms_i18n, tpms_ops, tpms_props, tpms_ui


def register():
    tpms_i18n.register()
    bpy.utils.register_class(tpms_props.TPMSLabProps)
    for c in tpms_ops.CLASSES + tpms_ui.CLASSES:
        bpy.utils.register_class(c)
    bpy.types.Object.tpms_lab = PointerProperty(type=tpms_props.TPMSLabProps)
    bpy.types.VIEW3D_MT_mesh_add.append(tpms_ui.menu_add)


def unregister():
    tpms_props.stop_timer()
    bpy.types.VIEW3D_MT_mesh_add.remove(tpms_ui.menu_add)
    del bpy.types.Object.tpms_lab
    for c in reversed(tpms_ops.CLASSES + tpms_ui.CLASSES):
        bpy.utils.unregister_class(c)
    bpy.utils.unregister_class(tpms_props.TPMSLabProps)
    tpms_i18n.unregister()
