# SPDX-License-Identifier: GPL-3.0-or-later
"""Fast model preparation operators: 1-click import, cm scaling, NumPy-accelerated decimate, cleanup, move."""

from __future__ import annotations

import os
import time

import bpy
from bpy.props import EnumProperty, StringProperty
from bpy_extras.io_utils import ImportHelper
from mathutils import Vector

from . import utils_mesh as um
from .i18n import tr


class KITCUT_OT_set_language(bpy.types.Operator):
    bl_idname = "kitcut.set_language"
    bl_label = "Set Language"
    bl_options = {"INTERNAL"}

    lang: EnumProperty(items=[("VI", "Tiếng Việt", ""), ("EN", "English", "")], default="VI")

    def execute(self, context: bpy.types.Context) -> set[str]:
        context.scene.kitcut.language = self.lang
        for area in context.screen.areas if context.screen else []:
            area.tag_redraw()
        return {"FINISHED"}


class KITCUT_OT_set_tab(bpy.types.Operator):
    bl_idname = "kitcut.set_tab"
    bl_label = "Switch Tab"
    bl_options = {"INTERNAL"}

    tab: EnumProperty(
        items=[("CUT", "Cut", ""), ("JOINT", "Joint", ""), ("REGION", "Region", ""), ("EXPORT", "Export", "")],
        default="CUT",
    )

    def execute(self, context: bpy.types.Context) -> set[str]:
        context.scene.kitcut.active_tab = self.tab
        if self.tab == "EXPORT":
            from . import ops_export
            # Instant O(1) scan on tab switch — NEVER blocks the UI!
            ops_export.scan_export_items(context.scene, check_manifold=False)
        return {"FINISHED"}


class KITCUT_OT_open_model(bpy.types.Operator, ImportHelper):
    bl_idname = "kitcut.open_model"
    bl_label = "Open 3D Model"
    bl_description = "Import STL, OBJ, GLB, GLTF, or FBX model in one click"
    bl_options = {"REGISTER", "UNDO"}

    filter_glob: StringProperty(default="*.stl;*.obj;*.glb;*.gltf;*.fbx", options={"HIDDEN"})

    def execute(self, context: bpy.types.Context) -> set[str]:
        filepath = bpy.path.abspath(self.filepath)
        if not os.path.isfile(filepath):
            self.report({"ERROR"}, f"File not found: {filepath}")
            return {"CANCELLED"}

        ext = os.path.splitext(filepath)[1].lower()
        um.ensure_object_mode(context)
        before_names = set(bpy.data.objects.keys())

        try:
            if ext == ".stl":
                if hasattr(bpy.ops.wm, "stl_import"):
                    bpy.ops.wm.stl_import(filepath=filepath)
                else:
                    bpy.ops.import_mesh.stl(filepath=filepath)
            elif ext == ".obj":
                if hasattr(bpy.ops.wm, "obj_import"):
                    bpy.ops.wm.obj_import(filepath=filepath)
                else:
                    bpy.ops.import_scene.obj(filepath=filepath)
            elif ext in (".glb", ".gltf"):
                bpy.ops.import_scene.gltf(filepath=filepath)
            elif ext == ".fbx":
                if hasattr(bpy.ops.wm, "fbx_import"):
                    bpy.ops.wm.fbx_import(filepath=filepath)
                else:
                    bpy.ops.import_scene.fbx(filepath=filepath)
            else:
                self.report({"ERROR"}, tr("msg_import_unsupported", context, ext=ext))
                return {"CANCELLED"}
        except Exception as exc:
            self.report({"ERROR"}, f"Import failed: {exc}")
            return {"CANCELLED"}

        new_objs = [bpy.data.objects[n] for n in bpy.data.objects.keys() if n not in before_names]
        new_meshes = [o for o in new_objs if o.type == "MESH"]
        if not new_meshes:
            self.report({"WARNING"}, tr("msg_import_ok", context, n=len(new_objs), name=os.path.basename(filepath)))
            return {"FINISHED"}

        context.view_layer.update()

        if ext == ".stl":
            max_span = max(max(o.dimensions.x, o.dimensions.y, o.dimensions.z) for o in new_meshes)
            if max_span > 5.0:
                for o in new_meshes:
                    o.scale = (o.scale.x * 0.001, o.scale.y * 0.001, o.scale.z * 0.001)
                    um.apply_scale_preserving_location(context, o)

        all_mins, all_maxs = [], []
        for o in new_meshes:
            min_v, max_v = um.world_bbox_minmax(o)
            all_mins.append(min_v)
            all_maxs.append(max_v)

        g_min = Vector((min(v.x for v in all_mins), min(v.y for v in all_mins), min(v.z for v in all_mins)))
        g_max = Vector((max(v.x for v in all_maxs), max(v.y for v in all_maxs), max(v.z for v in all_maxs)))
        offset = Vector((-(g_min.x + g_max.x) * 0.5, -(g_min.y + g_max.y) * 0.5, -g_min.z))
        for o in new_objs:
            if o.parent is None:
                o.location += offset
        context.view_layer.update()

        main_mesh = max(new_meshes, key=lambda o: len(o.data.polygons))
        um.select_only(context, new_meshes, active=main_mesh)

        for area in context.screen.areas if context.screen else []:
            if area.type == "VIEW_3D":
                for region in area.regions:
                    if region.type == "WINDOW":
                        try:
                            with context.temp_override(area=area, region=region):
                                bpy.ops.view3d.view_selected()
                        except Exception:
                            pass
                        break
                break

        self.report({"INFO"}, tr("msg_import_ok", context, n=len(new_meshes), name=os.path.basename(filepath)))
        return {"FINISHED"}


class KITCUT_OT_decimate(bpy.types.Operator):
    bl_idname = "kitcut.decimate"
    bl_label = "Decimate Mesh"
    bl_description = "Fast detail-preserving decimation for heavy/AI models"
    bl_options = {"REGISTER", "UNDO"}

    @classmethod
    def poll(cls, context: bpy.types.Context) -> bool:
        obj = context.active_object
        return obj is not None and obj.type == "MESH" and not um.is_helper_or_backup(obj)

    def execute(self, context: bpy.types.Context) -> set[str]:
        t0 = time.perf_counter()
        obj = context.active_object
        um.ensure_object_mode(context)
        um.apply_scale_preserving_location(context, obj)

        before_faces = len(obj.data.polygons)
        if before_faces < 16:
            self.report({"INFO"}, tr("msg_decimate_done", context, before=before_faces, after=before_faces, sec=0.0))
            return {"FINISHED"}

        reduce_pct = max(5.0, min(95.0, context.scene.kitcut.decimate_percent))
        # Fast NumPy triangle count (< 1ms on 300k faces!)
        before_tris = um.count_triangles_fast(obj.data)
        target_faces = max(8.0, before_faces * (1.0 - (reduce_pct / 100.0)))
        keep_ratio = max(0.02, min(0.98, target_faces / max(before_tris, 1)))

        mod = obj.modifiers.new(name="KitCut_Decimate", type="DECIMATE")
        mod.decimate_type = "COLLAPSE"
        mod.ratio = keep_ratio
        if hasattr(mod, "use_collapse_triangulate"):
            mod.use_collapse_triangulate = True

        depsgraph = context.evaluated_depsgraph_get()
        depsgraph.update()
        eval_obj = obj.evaluated_get(depsgraph)
        new_mesh = bpy.data.meshes.new_from_object(
            eval_obj, preserve_all_data_layers=True, depsgraph=depsgraph
        )
        obj.modifiers.remove(mod)

        old_mesh = obj.data
        obj.data = new_mesh
        if old_mesh.users == 0:
            bpy.data.meshes.remove(old_mesh)
        obj.data.update()
        context.view_layer.update()

        after_faces = len(obj.data.polygons)
        self.report(
            {"INFO"},
            tr("msg_decimate_done", context, before=before_faces, after=after_faces, sec=time.perf_counter() - t0),
        )
        return {"FINISHED"}


class KITCUT_OT_clean_mesh(bpy.types.Operator):
    bl_idname = "kitcut.clean_mesh"
    bl_label = "Clean Mesh"
    bl_description = "Merge duplicate vertices, fix normals, remove loose geometry, and fill small holes"
    bl_options = {"REGISTER", "UNDO"}

    @classmethod
    def poll(cls, context: bpy.types.Context) -> bool:
        obj = context.active_object
        return obj is not None and obj.type == "MESH" and not um.is_helper_or_backup(obj)

    def execute(self, context: bpy.types.Context) -> set[str]:
        obj = context.active_object
        um.ensure_object_mode(context)
        um.apply_scale_preserving_location(context, obj)
        merged = um.clean_mesh_data(obj, merge_dist=1e-4, fill_small_holes=True, max_hole_sides=24)
        self.report({"INFO"}, tr("msg_clean_done", context, verts=merged))
        return {"FINISHED"}


class KITCUT_OT_drop_to_floor(bpy.types.Operator):
    bl_idname = "kitcut.drop_to_floor"
    bl_label = "Drop to Floor Z=0"
    bl_description = "Move selected mesh(es) so their bottom rests on Z = 0"
    bl_options = {"REGISTER", "UNDO"}

    @classmethod
    def poll(cls, context: bpy.types.Context) -> bool:
        obj = context.active_object
        return obj is not None and obj.type == "MESH" and not um.is_helper_or_backup(obj)

    def execute(self, context: bpy.types.Context) -> set[str]:
        targets = [o for o in context.selected_objects if o.type == "MESH" and not um.is_helper_or_backup(o)]
        if not targets and context.active_object:
            targets = [context.active_object]
        for obj in targets:
            min_v, _ = um.world_bbox_minmax(obj)
            obj.location.z -= min_v.z
        context.view_layer.update()
        return {"FINISHED"}


class KITCUT_OT_start_move(bpy.types.Operator):
    bl_idname = "kitcut.start_move"
    bl_label = "Move Model"
    bl_description = "Interactively move the selected model in 3D Viewport"
    bl_options = {"REGISTER", "UNDO"}

    @classmethod
    def poll(cls, context: bpy.types.Context) -> bool:
        return context.active_object is not None

    def invoke(self, context: bpy.types.Context, event: bpy.types.Event) -> set[str]:
        try:
            return bpy.ops.transform.translate("INVOKE_DEFAULT")
        except Exception:
            return {"CANCELLED"}


CLASSES = (
    KITCUT_OT_set_language,
    KITCUT_OT_set_tab,
    KITCUT_OT_open_model,
    KITCUT_OT_decimate,
    KITCUT_OT_clean_mesh,
    KITCUT_OT_drop_to_floor,
    KITCUT_OT_start_move,
)


def register() -> None:
    for cls in CLASSES:
        bpy.utils.register_class(cls)


def unregister() -> None:
    for cls in reversed(CLASSES):
        bpy.utils.unregister_class(cls)
