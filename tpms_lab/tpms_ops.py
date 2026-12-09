"""TPMS Lab - operators (Blender side)."""
import random

import bpy
from bpy.types import Operator

from . import tpms_fields as fields
from . import tpms_props as props_mod


def _material(name="TPMS Lab"):
    mat = bpy.data.materials.get(name)
    if mat is None:
        mat = bpy.data.materials.new(name)
        mat.diffuse_color = (0.85, 0.55, 0.25, 1.0)
        mat.use_nodes = True
        bsdf = mat.node_tree.nodes.get("Principled BSDF")
        if bsdf is not None:
            bsdf.inputs["Base Color"].default_value = (0.85, 0.55, 0.25, 1.0)
            bsdf.inputs["Roughness"].default_value = 0.35
    return mat


class TPMSLAB_OT_add(Operator):
    bl_idname = "mesh.tpms_lab_add"
    bl_label = "TPMS Lab"
    bl_description = "Add a triply periodic minimal surface"
    bl_options = {'REGISTER', 'UNDO'}

    def execute(self, context):
        me = bpy.data.meshes.new("TPMS Lab")
        obj = bpy.data.objects.new("TPMS Lab", me)
        context.collection.objects.link(obj)
        obj.location = context.scene.cursor.location
        obj.data.materials.append(_material())
        obj.tpms_lab.is_tpms = True
        props_mod.rebuild(obj, force=True)
        for o in context.selected_objects:
            o.select_set(False)
        obj.select_set(True)
        context.view_layer.objects.active = obj
        return {'FINISHED'}


class _ActiveTPMS:
    @classmethod
    def poll(cls, context):
        o = context.active_object
        return o is not None and o.type == 'MESH' and o.tpms_lab.is_tpms


class TPMSLAB_OT_variant(_ActiveTPMS, Operator):
    bl_idname = "tpms_lab.variant"
    bl_label = "Variant"
    bl_description = "New random genome (keeps the current surface type)"
    bl_options = {'REGISTER', 'UNDO'}

    def execute(self, context):
        obj = context.active_object
        p = obj.tpms_lab
        props_mod.suspend(True)
        try:
            p.genome_seed = random.randint(0, 999999)
            if p.genome_amount < 0.15:
                p.genome_amount = 0.5
        finally:
            props_mod.suspend(False)
        props_mod.rebuild(obj)
        return {'FINISHED'}


class TPMSLAB_OT_surprise(_ActiveTPMS, Operator):
    bl_idname = "tpms_lab.surprise"
    bl_label = "Surprise"
    bl_description = "Random surface, mix, deformation and genome"
    bl_options = {'REGISTER', 'UNDO'}

    def execute(self, context):
        obj = context.active_object
        p = obj.tpms_lab
        kinds = list(fields.FIELDS.keys())
        props_mod.suspend(True)
        try:
            p.kind = random.choice(kinds)
            p.kind_b = random.choice(kinds)
            p.mix = random.choice([0.0, random.uniform(0.2, 0.8)])
            p.genome_seed = random.randint(0, 999999)
            p.genome_amount = random.uniform(0.2, 0.7)
            p.genome_terms = random.randint(2, 6)
            p.genome_freq = random.choice([1, 1, 2])
            p.twist = random.choice([0.0, random.uniform(-1.6, 1.6)])
            p.taper = random.choice([0.0, random.uniform(-0.5, 0.5)])
            p.warp = random.choice([0.0, random.uniform(0.05, 0.35)])
            p.warp_seed = random.randint(0, 99999)
            p.thickness = random.uniform(0.12, 0.6)   # thin walls are fine now
        finally:
            props_mod.suspend(False)
        props_mod.rebuild(obj)
        return {'FINISHED'}


class TPMSLAB_OT_rebuild(_ActiveTPMS, Operator):
    bl_idname = "tpms_lab.rebuild"
    bl_label = "Build at full detail"
    bl_description = "Rebuild now at the chosen detail, ignoring the live limit"
    bl_options = {'REGISTER', 'UNDO'}

    def execute(self, context):
        obj = context.active_object
        props_mod.rebuild(obj, force=True)
        obj.tpms_lab.reduced = False
        return {'FINISHED'}


class TPMSLAB_OT_freeze(_ActiveTPMS, Operator):
    bl_idname = "tpms_lab.freeze"
    bl_label = "Freeze"
    bl_description = "Keep the mesh as it is and remove the live parameters"
    bl_options = {'REGISTER', 'UNDO'}

    def execute(self, context):
        obj = context.active_object
        props_mod.rebuild(obj, force=True)
        obj.tpms_lab.is_tpms = False
        return {'FINISHED'}


CLASSES = (TPMSLAB_OT_add, TPMSLAB_OT_variant, TPMSLAB_OT_surprise,
           TPMSLAB_OT_rebuild, TPMSLAB_OT_freeze)
