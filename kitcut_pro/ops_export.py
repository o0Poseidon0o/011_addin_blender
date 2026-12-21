# SPDX-License-Identifier: GPL-3.0-or-later
"""Tab 4 — Fast Batch STL export with non-blocking part scan, NumPy watertight check, and quick repair."""

from __future__ import annotations

import os

import bpy
from bpy.props import BoolProperty, IntProperty

from . import utils_mesh as um
from .i18n import tr


def scan_export_items(scene: bpy.types.Scene, check_manifold: bool = False) -> int:
    """Refresh scene.kitcut.export_items. Fast O(1) when check_manifold=False; fast NumPy when True."""
    kc = scene.kitcut
    prev_map: dict[int, tuple[str, bool, int]] = {}
    for item in kc.export_items:
        if item.obj is not None:
            prev_map[item.obj.as_pointer()] = (item.export_name, item.selected, item.non_manifold_count)

    kc.export_items.clear()
    meshes = [
        o for o in scene.objects
        if o.type == "MESH" and not um.is_helper_or_backup(o) and not o.hide_viewport
    ]
    meshes.sort(key=lambda o: o.name.lower())

    for obj in meshes:
        item = kc.export_items.add()
        item.obj = obj
        prev = prev_map.get(obj.as_pointer())
        if prev is not None:
            item.export_name, item.selected, prev_nm = prev
        else:
            item.export_name = um.sanitize_filename(obj.name)
            item.selected = True
            prev_nm = -1

        if check_manifold:
            stats = um.analyze_mesh(obj, scene)
            item.face_count = stats["faces"]
            item.non_manifold_count = stats["non_manifold"]
            item.height_cm = stats["height_cm"]
            item.size_warning = stats["size_warning"]
        else:
            stats = um.analyze_mesh_quick(obj, scene)
            item.face_count = stats["faces"]
            item.non_manifold_count = prev_nm
            item.height_cm = stats["height_cm"]
            item.size_warning = stats["size_warning"]

    if kc.export_active_index >= len(kc.export_items):
        kc.export_active_index = max(0, len(kc.export_items) - 1)
    return len(kc.export_items)


class KITCUT_OT_scan_export_parts(bpy.types.Operator):
    bl_idname = "kitcut.scan_export_parts"
    bl_label = "Scan Parts List"
    bl_description = "Scan all visible mesh parts in the scene"
    bl_options = {"REGISTER"}

    check_manifold: BoolProperty(default=True)

    def execute(self, context: bpy.types.Context) -> set[str]:
        count = scan_export_items(context.scene, check_manifold=self.check_manifold)
        self.report({"INFO"}, f"Scanned {count} mesh part(s).")
        return {"FINISHED"}


class KITCUT_OT_export_select_toggle(bpy.types.Operator):
    bl_idname = "kitcut.export_select_toggle"
    bl_label = "Toggle Export Selection"
    bl_options = {"INTERNAL"}

    select_all: BoolProperty(default=True)

    def execute(self, context: bpy.types.Context) -> set[str]:
        for item in context.scene.kitcut.export_items:
            item.selected = self.select_all
        return {"FINISHED"}


class KITCUT_OT_focus_export_part(bpy.types.Operator):
    bl_idname = "kitcut.focus_export_part"
    bl_label = "Select Part"
    bl_description = "Select this mesh in the 3D Viewport"
    bl_options = {"INTERNAL"}

    index: IntProperty(default=0)

    def execute(self, context: bpy.types.Context) -> set[str]:
        items = context.scene.kitcut.export_items
        if 0 <= self.index < len(items):
            obj = items[self.index].obj
            if obj is not None and obj.name in bpy.data.objects:
                um.select_only(context, [obj], active=obj)
                context.scene.kitcut.export_active_index = self.index
        return {"FINISHED"}


class KITCUT_OT_quick_repair_part(bpy.types.Operator):
    bl_idname = "kitcut.quick_repair_part"
    bl_label = "Quick Repair Mesh"
    bl_description = "Merge duplicate vertices, fill small boundary holes, and recalculate normals on the selected export part"
    bl_options = {"REGISTER", "UNDO"}

    @classmethod
    def poll(cls, context: bpy.types.Context) -> bool:
        kc = context.scene.kitcut
        return 0 <= kc.export_active_index < len(kc.export_items)

    def execute(self, context: bpy.types.Context) -> set[str]:
        kc = context.scene.kitcut
        item = kc.export_items[kc.export_active_index]
        obj = item.obj
        if obj is None or obj.name not in bpy.data.objects:
            return {"CANCELLED"}
        um.ensure_object_mode(context)
        um.apply_scale_preserving_location(context, obj)
        merged = um.clean_mesh_data(obj, merge_dist=1e-4, fill_small_holes=True, max_hole_sides=64)
        stats = um.analyze_mesh(obj, context.scene)
        item.face_count = stats["faces"]
        item.non_manifold_count = stats["non_manifold"]
        item.height_cm = stats["height_cm"]
        item.size_warning = stats["size_warning"]
        self.report({"INFO"}, tr("msg_clean_done", context, verts=merged))
        return {"FINISHED"}


class KITCUT_OT_batch_export_stl(bpy.types.Operator):
    bl_idname = "kitcut.batch_export_stl"
    bl_label = "Export All Parts to STL"
    bl_description = "Export every checked part to an individual STL file in the chosen folder"
    bl_options = {"REGISTER"}

    def execute(self, context: bpy.types.Context) -> set[str]:
        scene = context.scene
        kc = scene.kitcut

        if len(kc.export_items) == 0:
            scan_export_items(scene, check_manifold=False)

        raw_dir = kc.export_dir.strip()
        if not raw_dir:
            self.report({"ERROR"}, tr("msg_export_no_folder", context))
            return {"CANCELLED"}

        out_dir = bpy.path.abspath(raw_dir)
        if raw_dir.startswith("//") and not bpy.data.filepath:
            out_dir = os.path.join(os.path.expanduser("~"), "Desktop", "KitCut_STL")

        try:
            os.makedirs(out_dir, exist_ok=True)
        except Exception as exc:
            self.report({"ERROR"}, f"Cannot create output folder: {exc}")
            return {"CANCELLED"}

        checked = [it for it in kc.export_items if it.selected and it.obj is not None and it.obj.name in bpy.data.objects]
        if not checked:
            self.report({"WARNING"}, tr("msg_export_none_checked", context))
            return {"CANCELLED"}

        um.ensure_object_mode(context)
        prev_selected = list(context.selected_objects)
        prev_active = context.active_object

        unit_scale = um.get_unit_scale(scene)
        if kc.export_unit_mode == "MM":
            export_scale = 1000.0 * unit_scale
        elif kc.export_unit_mode == "CM":
            export_scale = 100.0 * unit_scale
        else:
            export_scale = 1.0

        exported_count = 0
        warning_count = 0
        used_filenames: set[str] = set()

        for item in checked:
            obj = item.obj
            stats = um.analyze_mesh(obj, scene)
            item.face_count = stats["faces"]
            item.non_manifold_count = stats["non_manifold"]
            item.height_cm = stats["height_cm"]
            item.size_warning = stats["size_warning"]
            if stats["non_manifold"] > 0 or stats["size_warning"]:
                warning_count += 1

            base = um.sanitize_filename(item.export_name or obj.name)
            candidate = base
            suffix = 2
            while candidate.lower() in used_filenames:
                candidate = f"{base}_{suffix}"
                suffix += 1
            used_filenames.add(candidate.lower())

            filepath = os.path.join(out_dir, f"{candidate}.stl")

            orig_loc = obj.location.copy()
            if kc.export_drop_to_floor:
                min_v, _ = um.world_bbox_minmax(obj)
                obj.location.z -= min_v.z
                context.view_layer.update()

            um.select_only(context, [obj], active=obj)

            try:
                if hasattr(bpy.ops.wm, "stl_export"):
                    bpy.ops.wm.stl_export(
                        filepath=filepath,
                        export_selected_objects=True,
                        global_scale=export_scale,
                        use_scene_unit=False,
                        apply_modifiers=True,
                        ascii_format=False,
                    )
                else:
                    bpy.ops.export_mesh.stl(
                        filepath=filepath,
                        use_selection=True,
                        global_scale=export_scale,
                        use_mesh_modifiers=True,
                        ascii=False,
                    )
                exported_count += 1
            except Exception as exc:
                self.report({"ERROR"}, f"Failed exporting '{obj.name}': {exc}")
            finally:
                if kc.export_drop_to_floor:
                    obj.location = orig_loc
                    context.view_layer.update()

        um.select_only(context, prev_selected, active=prev_active)

        if warning_count > 0:
            self.report({"WARNING"}, tr("msg_export_warn", context, count=exported_count, warns=warning_count))
        else:
            self.report({"INFO"}, tr("msg_export_done", context, count=exported_count, folder=out_dir))
        return {"FINISHED"}


CLASSES = (
    KITCUT_OT_scan_export_parts,
    KITCUT_OT_export_select_toggle,
    KITCUT_OT_focus_export_part,
    KITCUT_OT_quick_repair_part,
    KITCUT_OT_batch_export_stl,
)


def register() -> None:
    for cls in CLASSES:
        bpy.utils.register_class(cls)


def unregister() -> None:
    for cls in reversed(CLASSES):
        bpy.utils.unregister_class(cls)
