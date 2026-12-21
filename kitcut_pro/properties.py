# SPDX-License-Identifier: GPL-3.0-or-later
"""Scene properties, export list items, and live cm dimension callbacks for KitCut Pro v2.0."""

from __future__ import annotations

import bpy
from bpy.props import (
    BoolProperty,
    CollectionProperty,
    EnumProperty,
    FloatProperty,
    IntProperty,
    PointerProperty,
    StringProperty,
)

from . import utils_mesh as um


def _get_target_mesh(context: bpy.types.Context | None = None) -> bpy.types.Object | None:
    ctx = context or bpy.context
    obj = getattr(ctx, "active_object", None)
    if obj is not None and obj.type == "MESH" and not um.is_helper_or_backup(obj):
        return obj
    return None


def _get_dim_cm(axis_idx: int) -> float:
    obj = _get_target_mesh()
    if obj is None:
        return 0.0
    return um.bu_to_cm(obj.dimensions[axis_idx], bpy.context.scene)


def _set_dim_cm(self, value: float, axis_idx: int) -> None:
    obj = _get_target_mesh()
    if obj is None or value <= 1e-4:
        return
    scene = bpy.context.scene
    cur_bu = obj.dimensions[axis_idx]
    target_bu = um.cm_to_bu(value, scene)
    if cur_bu <= 1e-8:
        return
    factor = target_bu / cur_bu
    if self.dim_sync:
        obj.scale = (
            obj.scale[0] * factor,
            obj.scale[1] * factor,
            obj.scale[2] * factor,
        )
    else:
        new_scale = list(obj.scale)
        new_scale[axis_idx] *= factor
        obj.scale = tuple(new_scale)
    if bpy.context.view_layer is not None:
        bpy.context.view_layer.update()


def _get_dim_z(self) -> float:
    return _get_dim_cm(2)


def _set_dim_z(self, value: float) -> None:
    _set_dim_cm(self, value, 2)


def _get_dim_x(self) -> float:
    return _get_dim_cm(0)


def _set_dim_x(self, value: float) -> None:
    _set_dim_cm(self, value, 0)


def _get_dim_y(self) -> float:
    return _get_dim_cm(1)


def _set_dim_y(self, value: float) -> None:
    _set_dim_cm(self, value, 1)


def _on_pin_param_update(self, context: bpy.types.Context) -> None:
    from . import ops_joints
    ops_joints.refresh_pin_previews_if_present(context)


def _on_explode_dist_update(self, context: bpy.types.Context) -> None:
    from . import ops_joints
    ops_joints.update_explode_if_active(context)


def _mesh_poll(self, obj: bpy.types.Object) -> bool:
    return obj.type == "MESH" and not um.is_helper_or_backup(obj)


class KITCUT_ExportItem(bpy.types.PropertyGroup):
    obj: PointerProperty(name="Object", type=bpy.types.Object)
    export_name: StringProperty(name="File Name", default="part")
    selected: BoolProperty(name="Export", default=True)
    face_count: IntProperty(name="Faces", default=0)
    non_manifold_count: IntProperty(name="Non-Manifold", default=-1)  # -1 = unchecked
    height_cm: FloatProperty(name="Height (cm)", default=0.0)
    size_warning: BoolProperty(name="Size Warning", default=False)


class KITCUT_SceneProps(bpy.types.PropertyGroup):
    language: EnumProperty(
        name="Language",
        items=[
            ("VI", "Tiếng Việt", "Giao diện Tiếng Việt"),
            ("EN", "English", "English interface"),
        ],
        default="VI",
    )

    active_tab: EnumProperty(
        name="Tab",
        items=[
            ("CUT", "1. Cut", "Cut and split mesh"),
            ("JOINT", "2. Joint", "Generate male/female joints"),
            ("REGION", "3. Region", "Surface region cut (Phase 2)"),
            ("EXPORT", "4. Export", "Batch STL export"),
        ],
        default="CUT",
    )

    # Header: dimensions in cm + decimate
    dim_height_cm: FloatProperty(
        name="Height (cm)", min=0.1, max=5000.0, precision=2, step=10,
        get=_get_dim_z, set=_set_dim_z,
    )
    dim_width_cm: FloatProperty(
        name="Width (cm)", min=0.1, max=5000.0, precision=2, step=10,
        get=_get_dim_x, set=_set_dim_x,
    )
    dim_depth_cm: FloatProperty(
        name="Depth (cm)", min=0.1, max=5000.0, precision=2, step=10,
        get=_get_dim_y, set=_set_dim_y,
    )
    dim_sync: BoolProperty(name="Uniform Lock", default=True)

    decimate_percent: FloatProperty(
        name="Reduce (%)",
        description="Percentage of faces to remove",
        min=5.0, max=95.0, default=50.0, precision=0, subtype="PERCENTAGE",
    )

    # Tab 1: Cut & Split settings (Chấm Điểm / Rê Quấn Vòng / Quét Rãnh)
    cut_groove_snap: BoolProperty(
        name="Groove Snap",
        description="Automatically hug concave grooves/valleys when drawing cut points",
        default=True,
    )
    cut_groove_radius_mm: FloatProperty(
        name="Groove Range (mm)",
        description="Search radius (mm) for groove attraction & groove scanning",
        min=1.0, max=40.0, default=4.0, precision=1, step=50,
    )
    cut_scan_scale: EnumProperty(
        name="Scan Region Size",
        description="Target part size when hovering in Scan / Pick Groove",
        items=[
            ("SMALL", "Small", "Small detail (hand, ear, hoof, weapon head)"),
            ("MEDIUM", "Medium", "Medium part (bracer, boot, head, forearm)"),
            ("LARGE", "Large", "Large limb or torso"),
        ],
        default="MEDIUM",
    )
    cut_smooth_seam: BoolProperty(
        name="Smooth Cut Seam",
        description="Smooth the cut rim identically on both halves so they mate cleanly without zigzag",
        default=True,
    )
    paint_brush_mm: FloatProperty(
        name="Brush Size (mm)",
        description="Brush radius (mm) for Paint Separate Part",
        min=2.0, max=80.0, default=12.0, precision=1, step=50,
    )
    paint_wrap_through: BoolProperty(
        name="Wrap Backface",
        description="Automatically paint through thin parts (weapons, staffs, fingers) to avoid missing backside faces",
        default=True,
    )
    cut_target_name: StringProperty(name="Cut Target", default="")

    # Tab 2: Joints settings
    part_a: PointerProperty(name="Part A (Pin)", type=bpy.types.Object, poll=_mesh_poll)
    part_b: PointerProperty(name="Part B (Socket)", type=bpy.types.Object, poll=_mesh_poll)
    explode_mm: FloatProperty(
        name="Split (mm)", min=0.0, max=200.0, default=10.0, precision=2, step=50,
        update=_on_explode_dist_update,
    )
    is_exploded: BoolProperty(name="Is Exploded", default=False)

    joint_mode: EnumProperty(
        name="Joint Mode",
        items=[
            ("PIN", "Pin & Socket", "Male-female interlocking pin"),
            ("SOCKET", "Recessed", "Recessed socket (Phase 2)"),
            ("MAGNET", "Magnet", "Magnet holes (Phase 2)"),
        ],
        default="PIN",
    )

    pin_style: EnumProperty(
        name="Pin Style",
        items=[
            ("CYLINDER", "Tapered Cylinder", "Round dowel pin with chamfered tip"),
            ("SQUARE", "Anti-Spin Square", "Chamfered square pin that prevents rotation"),
            ("HEX", "Hexagonal", "6-sided self-aligning mechanical pin"),
            ("DOVETAIL", "Trapezoid / Keyed", "Keyed trapezoid pin for foolproof alignment"),
        ],
        default="SQUARE",
        update=_on_pin_param_update,
    )
    pin_size_mm: FloatProperty(
        name="Pin Width (mm)", min=1.0, max=150.0, default=8.0, precision=2, step=50,
        update=_on_pin_param_update,
    )
    pin_length_mm: FloatProperty(
        name="Pin Length (mm)", min=1.0, max=150.0, default=8.0, precision=2, step=50,
        update=_on_pin_param_update,
    )
    pin_taper_pct: FloatProperty(
        name="Tip Taper (%)", min=0.0, max=40.0, default=10.0, precision=1, subtype="PERCENTAGE",
        update=_on_pin_param_update,
    )
    pin_clearance_mm: FloatProperty(
        name="Clearance (mm)", min=0.0, max=2.0, default=0.25, precision=2, step=5,
        update=_on_pin_param_update,
    )
    pin_count: IntProperty(
        name="Pin Count", min=1, max=4, default=1,
        update=_on_pin_param_update,
    )
    pin_spacing_mm: FloatProperty(
        name="Pin Spacing (mm)", min=2.0, max=200.0, default=16.0, precision=2, step=50,
        update=_on_pin_param_update,
    )
    joint_replace_existing: BoolProperty(
        name="Replace Previous Joint",
        description="Cleanly restore pre-joint faces before re-casting on the same pair (prevents double-cast gaps)",
        default=True,
    )
    pin_auto_safe: BoolProperty(
        name="Auto Anti-Breakthrough",
        description="Automatically tilt along slanted limbs and fit safely inside >= 1.8 mm wall thickness when casting so pins never punch out the outer skin",
        default=True,
    )
    pin_breakthrough_warning: BoolProperty(
        name="Breakthrough Warning",
        default=False,
    )

    # Recessed Socket ("Hốc Lõm Giấu Viền") parameters
    recess_scale_pct: FloatProperty(
        name="Socket Size (%)",
        description="Shrink factor of the recessed plug inside the cut seam to hide the seam line",
        min=35.0, max=96.0, default=82.0, precision=1, subtype="PERCENTAGE",
    )
    recess_depth_mm: FloatProperty(
        name="Socket Depth (mm)",
        min=0.5, max=30.0, default=3.0, precision=2, step=25,
    )
    recess_clearance_mm: FloatProperty(
        name="Socket Clearance (mm)",
        min=0.0, max=2.0, default=0.25, precision=2, step=5,
    )

    # Tab 4: Export settings
    export_items: CollectionProperty(type=KITCUT_ExportItem)
    export_active_index: IntProperty(name="Active Export Item", default=0)
    export_dir: StringProperty(name="Output Folder", subtype="DIR_PATH", default="//stl_export/")
    export_unit_mode: EnumProperty(
        name="STL Units",
        items=[
            ("MM", "mm (3D Print Std)", "Export in millimeters (standard for slicers)"),
            ("CM", "cm", "Export in centimeters"),
            ("BU", "1:1 Blender", "Export raw Blender units"),
        ],
        default="MM",
    )
    export_drop_to_floor: BoolProperty(name="Drop to Z=0", default=False)


CLASSES = (
    KITCUT_ExportItem,
    KITCUT_SceneProps,
)


def register() -> None:
    for cls in CLASSES:
        bpy.utils.register_class(cls)
    bpy.types.Scene.kitcut = PointerProperty(type=KITCUT_SceneProps)


def unregister() -> None:
    if hasattr(bpy.types.Scene, "kitcut"):
        del bpy.types.Scene.kitcut
    for cls in reversed(CLASSES):
        bpy.utils.unregister_class(cls)
