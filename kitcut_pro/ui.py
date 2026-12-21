# SPDX-License-Identifier: GPL-3.0-or-later
"""N-Panel bilingual UI modeled directly after KitCut's 2-step cutting & 4-tab workflow."""

from __future__ import annotations

import bpy

from . import ops_cut_engine as eng, ops_joints, utils_mesh as um
from .i18n import tr


class KITCUT_UL_export_parts(bpy.types.UIList):
    def draw_item(
        self,
        context: bpy.types.Context,
        layout: bpy.types.UILayout,
        data,
        item,
        icon,
        active_data,
        active_propname,
        index,
    ) -> None:
        if self.layout_type in {"DEFAULT", "COMPACT"}:
            row = layout.row(align=True)
            row.prop(item, "selected", text="")
            row.prop(item, "export_name", text="", emboss=False)

            if item.non_manifold_count < 0:
                status_icon = "QUESTION"
            elif item.non_manifold_count > 0 or item.size_warning:
                status_icon = "ERROR"
            else:
                status_icon = "CHECKMARK"
            row.label(text=um.format_face_count(item.face_count), icon=status_icon)

            op = row.operator("kitcut.focus_export_part", text="", icon="RESTRICT_SELECT_OFF", emboss=False)
            op.index = index
        elif self.layout_type == "GRID":
            layout.alignment = "CENTER"
            layout.prop(item, "selected", text=item.export_name)


class KITCUT_PT_main_panel(bpy.types.Panel):
    bl_label = "KitCut Pro v2.4"
    bl_idname = "KITCUT_PT_main_panel"
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_category = "KitCut"

    def draw(self, context: bpy.types.Context) -> None:
        layout = self.layout
        scene = context.scene
        kc = scene.kitcut

        # 1. Language Switcher
        lang_row = layout.row(align=True)
        op_vi = lang_row.operator("kitcut.set_language", text="Tiếng Việt", depress=(kc.language == "VI"))
        op_vi.lang = "VI"
        op_en = lang_row.operator("kitcut.set_language", text="English", depress=(kc.language == "EN"))
        op_en.lang = "EN"

        # 2. Fixed Model Prep Header
        prep_box = layout.box()
        row = prep_box.row()
        row.scale_y = 1.35
        row.operator("kitcut.open_model", text=tr("open_model", context), icon="IMPORT")

        active_obj = context.active_object
        valid_mesh = active_obj if (active_obj and active_obj.type == "MESH" and not um.is_helper_or_backup(active_obj)) else None

        if valid_mesh is not None:
            col = prep_box.column(align=True)
            col.prop(kc, "dim_height_cm", text=tr("dim_height", context))
            col.prop(kc, "dim_width_cm", text=tr("dim_width", context))
            col.prop(kc, "dim_depth_cm", text=tr("dim_depth", context))
            prep_box.prop(kc, "dim_sync", text=tr("dim_sync", context))

            if valid_mesh.get("kitcut_cut_id"):
                prep_box.label(text=tr("dim_cut_warn", context), icon="INFO")

            move_row = prep_box.row(align=True)
            move_row.operator("kitcut.start_move", text=tr("move_model", context), icon="OBJECT_ORIGIN")
            move_row.operator("kitcut.drop_to_floor", text=tr("place_on_floor", context), icon="SORT_ASC")

            prep_box.label(text=valid_mesh.name, icon="OUTLINER_OB_MESH")

            face_count = len(valid_mesh.data.polygons)
            f_str = um.format_face_count(face_count)
            if face_count < 50_000:
                badge_txt, badge_icon = tr("mesh_faces_light", context, count=f_str), "CHECKMARK"
            elif face_count < 200_000:
                badge_txt, badge_icon = tr("mesh_faces_medium", context, count=f_str), "INFO"
            else:
                badge_txt, badge_icon = tr("mesh_faces_heavy", context, count=f_str), "ERROR"
            prep_box.label(text=badge_txt, icon=badge_icon)

            dec_row = prep_box.row(align=True)
            dec_row.prop(kc, "decimate_percent", text=tr("decimate_ratio", context), slider=True)
            dec_row.operator("kitcut.decimate", text=tr("decimate_btn", context), icon="MOD_DECIM")

            prep_box.operator("kitcut.clean_mesh", text=tr("clean_mesh_btn", context), icon="BRUSH_DATA")
        else:
            prep_box.label(text=tr("no_mesh_selected", context), icon="INFO")

        # 3. 4-Tab Bar
        tab_row = layout.row(align=True)
        tab_row.scale_y = 1.2
        for tab_id, label_key, icon_name in (
            ("CUT", "tab_cut", "SCULPTMODE_HLT"),
            ("JOINT", "tab_joint", "MOD_BUILD"),
            ("REGION", "tab_region", "CURVE_BEZCIRCLE"),
            ("EXPORT", "tab_export", "EXPORT"),
        ):
            op = tab_row.operator("kitcut.set_tab", text=tr(label_key, context), icon=icon_name, depress=(kc.active_tab == tab_id))
            op.tab = tab_id

        # 4. Active Tab Content
        if kc.active_tab == "CUT":
            self._draw_cut_tab(context, layout, kc)
        elif kc.active_tab == "JOINT":
            self._draw_joint_tab(context, layout, kc)
        elif kc.active_tab == "REGION":
            self._draw_region_tab(context, layout)
        elif kc.active_tab == "EXPORT":
            self._draw_export_tab(context, layout, kc)

    # ------------------------------------------------------------------
    # Tab 1: Cut & Split (Step A + Step B, matching KitCut!)
    # ------------------------------------------------------------------
    def _draw_cut_tab(self, context: bpy.types.Context, layout: bpy.types.UILayout, kc) -> None:
        curve_exists = bpy.data.objects.get(um.CUT_CURVE_NAME) is not None
        plane_exists = bpy.data.objects.get(um.CUT_PLANE_NAME) is not None

        # Step A: Create & Refine Cut Curve
        box_a = layout.box()
        box_a.label(text=tr("cut_step_a", context), icon="GREASEPENCIL")

        row_main = box_a.row(align=True)
        row_main.scale_y = 1.3
        op_pts = row_main.operator("kitcut.draw_cut_points", text=tr("cut_draw_points", context), icon="CURVE_DATA")
        op_pts.edit_existing = False
        row_main.operator("kitcut.loop_wrap", text=tr("cut_loop_wrap", context), icon="MESH_TORUS")

        row_scan = box_a.row(align=True)
        row_scan.scale_y = 1.25
        row_scan.operator("kitcut.groove_scan", text=tr("cut_groove_scan", context), icon="AUTO")
        row_scan.operator("kitcut.create_cut_plane", text=tr("cut_create_plane", context), icon="MESH_PLANE")

        # Dedicated Paint-Separate row for complex weapons / multi-contact parts (e.g. Trident!)
        paint_row = box_a.row(align=True)
        paint_row.scale_y = 1.3
        paint_row.operator("kitcut.paint_separate_part", text=tr("cut_paint_separate", context), icon="BRUSH_DATA")
        paint_row.prop(kc, "paint_brush_mm", text=tr("cut_brush_mm", context))

        if plane_exists:
            orient_row = box_a.row(align=True)
            orient_row.label(text=tr("cut_plane_axis", context))
            for axis in ("Z", "X", "Y"):
                op = orient_row.operator("kitcut.orient_cut_plane", text=axis)
                op.axis = axis

        # Edit & Groove polish controls
        edit_row = box_a.row(align=True)
        edit_row.enabled = curve_exists
        op_edit = edit_row.operator("kitcut.draw_cut_points", text=tr("cut_edit_curve", context), icon="EDITMODE_HLT")
        op_edit.edit_existing = True

        groove_row = box_a.row(align=True)
        groove_row.prop(kc, "cut_groove_snap", text=tr("cut_groove_snap", context), toggle=True)
        groove_row.prop(kc, "cut_groove_radius_mm", text=tr("cut_groove_radius", context))

        scan_row = box_a.row(align=True)
        scan_row.label(text=tr("cut_scan_size", context))
        for sid, lkey in (("SMALL", "scan_small"), ("MEDIUM", "scan_medium"), ("LARGE", "scan_large")):
            scan_row.prop_enum(kc, "cut_scan_scale", sid, text=tr(lkey, context))

        polish_row = box_a.row(align=True)
        polish_row.enabled = curve_exists
        polish_row.operator("kitcut.snap_curve_groove", text=tr("cut_snap_groove_btn", context), icon="SNAP_ON")
        polish_row.operator("kitcut.smooth_cut_curve", text=tr("cut_smooth_curve_btn", context), icon="SMOOTHCURVE")

        # Step B: Split Mesh
        box_b = layout.box()
        box_b.label(text=tr("cut_step_b", context), icon="MOD_EXPLODE")

        # Show prominent alert if the active mesh has pending open slits (genus > 0 statue!)
        pending_n = eng.count_pending_slits_on_object(context.active_object)
        if pending_n > 0:
            alert_box = box_b.box()
            alert_box.alert = True
            alert_box.label(text=tr("cut_pending_slit_warn", context, n=pending_n), icon="ERROR")

        if curve_exists or plane_exists:
            box_b.label(text=tr("cut_status_ready", context), icon="CHECKMARK")
            util_row = box_b.row(align=True)
            if curve_exists:
                util_row.operator("kitcut.preview_cut_surface", text=tr("cut_preview_surface", context), icon="HIDE_OFF")
            util_row.operator("kitcut.clear_cut_guides", text=tr("cut_clear_guides", context), icon="TRASH")
        else:
            box_b.label(text=tr("cut_status_none", context), icon="INFO")

        box_b.prop(kc, "cut_smooth_seam", text=tr("cut_preserve_seam", context))

        exec_row = box_b.row()
        exec_row.scale_y = 1.45
        exec_row.operator("kitcut.execute_cut", text=tr("cut_execute", context), icon="SCULPTMODE_HLT")

        undo_row = box_b.row(align=True)
        undo_row.operator("kitcut.weld_pieces", text=tr("cut_weld_back", context), icon="AUTOMERGE_ON")
        undo_row.operator("kitcut.restore_original", text=tr("cut_restore_orig", context), icon="LOOP_BACK")

    # ------------------------------------------------------------------
    # Tab 2: Joints
    # ------------------------------------------------------------------
    def _draw_joint_tab(self, context: bpy.types.Context, layout: bpy.types.UILayout, kc) -> None:
        parts_box = layout.box()
        header = parts_box.row()
        header.label(text=tr("joint_parts_box", context), icon="LINKED")
        header.operator("kitcut.pick_selected_parts", text=tr("joint_pick_selected", context), icon="EYEDROPPER")

        parts_box.prop(kc, "part_a", text=tr("joint_part_a", context))
        parts_box.prop(kc, "part_b", text=tr("joint_part_b", context))

        parts_box.operator("kitcut.swap_parts", text=tr("joint_swap", context), icon="ARROW_LEFTRIGHT")

        exp_row = parts_box.row(align=True)
        exp_row.prop(kc, "explode_mm", text=tr("joint_explode_dist", context))
        exp_row.operator(
            "kitcut.toggle_explode",
            text=tr("joint_explode_toggle", context),
            icon="ARROW_LEFTRIGHT",
            depress=kc.is_exploded,
        )

        mode_row = layout.row(align=True)
        for mid, lkey in (("PIN", "joint_mode_pin"), ("SOCKET", "joint_mode_socket"), ("MAGNET", "joint_mode_magnet")):
            mode_row.prop_enum(kc, "joint_mode", mid, text=tr(lkey, context))

        joint_box = layout.box()
        if kc.joint_mode == "PIN":
            joint_box.label(text=tr("joint_pin_style", context), icon="MESH_CYLINDER")
            style_grid = joint_box.grid_flow(row_major=True, columns=2, even_columns=True, align=True)
            for sid, lkey in (
                ("CYLINDER", "pin_cylinder"),
                ("SQUARE", "pin_square"),
                ("HEX", "pin_hex"),
                ("DOVETAIL", "pin_dovetail"),
            ):
                style_grid.prop_enum(kc, "pin_style", sid, text=tr(lkey, context))

            param_col = joint_box.column(align=True)
            r1 = param_col.row(align=True)
            r1.prop(kc, "pin_size_mm", text=tr("joint_pin_size", context))
            r1.prop(kc, "pin_length_mm", text=tr("joint_pin_length", context))

            r2 = param_col.row(align=True)
            r2.prop(kc, "pin_taper_pct", text=tr("joint_pin_taper", context), slider=True)
            r2.prop(kc, "pin_clearance_mm", text=tr("joint_clearance", context))

            r3 = param_col.row(align=True)
            r3.prop(kc, "pin_count", text=tr("joint_pin_count", context))
            if kc.pin_count > 1:
                r3.prop(kc, "pin_spacing_mm", text=tr("joint_pin_spacing", context))

            # Wall breakthrough alert banner (turns red if socket pokes out of arm/limb!)
            if kc.pin_breakthrough_warning:
                warn_box = joint_box.box()
                warn_box.alert = True
                warn_box.label(text=tr("joint_breakthrough_alert", context), icon="ERROR")

            # Auto-Fit + Preview buttons
            fit_row = joint_box.row(align=True)
            fit_row.scale_y = 1.25
            fit_row.operator("kitcut.autofit_pin", text=tr("joint_autofit_btn", context), icon="PIVOT_MEDIAN")

            prev_row = joint_box.row(align=True)
            prev_row.scale_y = 1.2
            prev_row.operator("kitcut.preview_pin_joint", text=tr("joint_preview_btn", context), icon="HIDE_OFF")
            if ops_joints.get_active_pin_previews():
                prev_row.operator("kitcut.clear_pin_preview", text="", icon="TRASH")

            joint_box.prop(kc, "pin_auto_safe", text=tr("joint_auto_safe", context))
            joint_box.prop(kc, "joint_replace_existing", text=tr("joint_replace_existing", context))

            cast_row = joint_box.row()
            cast_row.scale_y = 1.45
            cast_row.operator("kitcut.cast_pin_joint", text=tr("joint_cast_btn", context), icon="MOD_BOOLEAN")

            if ops_joints.has_pre_joint_snapshot(kc.part_a, kc.part_b):
                joint_box.operator("kitcut.undo_last_joint", text=tr("joint_undo_btn", context), icon="LOOP_BACK")

            tip_col = joint_box.column()
            tip_col.scale_y = 0.85
            tip_col.label(text=tr("joint_tip_tolerance", context), icon="INFO")
        elif kc.joint_mode == "SOCKET":
            joint_box.label(text=tr("recess_tip", context), icon="INFO")
            joint_box.prop(kc, "recess_scale_pct", text=tr("recess_scale", context), slider=True)
            r_row = joint_box.row(align=True)
            r_row.prop(kc, "recess_depth_mm", text=tr("recess_depth", context))
            r_row.prop(kc, "recess_clearance_mm", text=tr("recess_clearance", context))

            joint_box.prop(kc, "pin_auto_safe", text=tr("joint_auto_safe", context))
            joint_box.prop(kc, "joint_replace_existing", text=tr("joint_replace_existing", context))

            rp_row = joint_box.row(align=True)
            rp_row.scale_y = 1.2
            rp_row.operator("kitcut.preview_recessed_joint", text=tr("recess_preview_btn", context), icon="HIDE_OFF")
            if bpy.data.objects.get(ops_joints.RECESS_PREVIEW_NAME) is not None:
                rp_row.operator("kitcut.clear_pin_preview", text="", icon="TRASH")

            rc_row = joint_box.row()
            rc_row.scale_y = 1.45
            rc_row.operator("kitcut.cast_recessed_joint", text=tr("recess_cast_btn", context), icon="MOD_BOOLEAN")

            if ops_joints.has_pre_joint_snapshot(kc.part_a, kc.part_b):
                joint_box.operator("kitcut.undo_last_joint", text=tr("joint_undo_btn", context), icon="LOOP_BACK")
        else:
            joint_box.label(text=tr("joint_p2_notice", context), icon="TIME")

    # ------------------------------------------------------------------
    # Tab 3: Region Cut (Phase 2)
    # ------------------------------------------------------------------
    def _draw_region_tab(self, context: bpy.types.Context, layout: bpy.types.UILayout) -> None:
        box = layout.box()
        box.label(text=tr("region_p2_title", context), icon="TIME")
        col = box.column(align=True)
        col.label(text=tr("region_p2_desc1", context))
        col.label(text=tr("region_p2_desc2", context))

    # ------------------------------------------------------------------
    # Tab 4: Batch STL Export
    # ------------------------------------------------------------------
    def _draw_export_tab(self, context: bpy.types.Context, layout: bpy.types.UILayout, kc) -> None:
        box = layout.box()

        top_row = box.row(align=True)
        op_scan = top_row.operator("kitcut.scan_export_parts", text=tr("export_scan_btn", context), icon="FILE_REFRESH")
        op_scan.check_manifold = False
        op_chk = top_row.operator("kitcut.scan_export_parts", text=tr("export_check_btn", context), icon="CHECKMARK")
        op_chk.check_manifold = True

        sel_row = box.row(align=True)
        op_all = sel_row.operator("kitcut.export_select_toggle", text=tr("export_select_all", context))
        op_all.select_all = True
        op_none = sel_row.operator("kitcut.export_select_toggle", text=tr("export_select_none", context))
        op_none.select_all = False

        if len(kc.export_items) == 0:
            box.label(text=tr("export_no_parts", context), icon="INFO")
        else:
            box.template_list(
                "KITCUT_UL_export_parts", "", kc, "export_items", kc, "export_active_index", rows=5
            )

            if 0 <= kc.export_active_index < len(kc.export_items):
                item = kc.export_items[kc.export_active_index]
                diag_box = box.box()
                if item.non_manifold_count < 0:
                    diag_box.label(text=tr("export_status_unchecked", context), icon="QUESTION")
                elif item.non_manifold_count > 0:
                    diag_box.label(text=tr("export_status_nonmanifold", context, n=item.non_manifold_count), icon="ERROR")
                    diag_box.operator("kitcut.quick_repair_part", text=tr("export_repair_btn", context), icon="TOOL_SETTINGS")
                else:
                    diag_box.label(text=tr("export_status_ok", context), icon="CHECKMARK")

                if item.size_warning:
                    diag_box.label(text=tr("export_status_size_warn", context, h=item.height_cm), icon="ERROR")

        cfg_box = layout.box()
        cfg_box.prop(kc, "export_dir", text=tr("export_folder", context))
        cfg_box.label(text=tr("export_unit_scale", context))
        unit_row = cfg_box.row(align=True)
        for uid, lkey in (("MM", "export_unit_mm"), ("CM", "export_unit_cm"), ("BU", "export_unit_bu")):
            unit_row.prop_enum(kc, "export_unit_mode", uid, text=tr(lkey, context))
        cfg_box.prop(kc, "export_drop_to_floor", text=tr("export_drop_floor", context))

        exp_row = cfg_box.row()
        exp_row.scale_y = 1.45
        exp_row.operator("kitcut.batch_export_stl", text=tr("export_all_btn", context), icon="EXPORT")


CLASSES = (
    KITCUT_UL_export_parts,
    KITCUT_PT_main_panel,
)


def register() -> None:
    for cls in CLASSES:
        bpy.utils.register_class(cls)


def unregister() -> None:
    for cls in reversed(CLASSES):
        bpy.utils.unregister_class(cls)
