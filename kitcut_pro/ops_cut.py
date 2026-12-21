# SPDX-License-Identifier: GPL-3.0-or-later
"""Tab 1 — Interactive Cut Tools (Points + Groove Snap, 60 FPS Loop Wrap, Watershed Groove Scan) with Crisp Thick GPU Visuals."""

from __future__ import annotations

import math
import time
import uuid

import bmesh
import blf
import bpy
import gpu
from bpy.props import BoolProperty, EnumProperty
from bpy_extras import view3d_utils
from gpu_extras.batch import batch_for_shader
from mathutils import Matrix, Vector

from . import ops_cut_engine as eng
from . import utils_mesh as um
from .i18n import tr

# Module-level cache of exact Watershed faces selected by Groove Scan (avoids giant IDProperty arrays!)
_SCANNED_REGION_CACHE: dict[str, set[int]] = {}


def _get_view3d_window(context: bpy.types.Context, event: bpy.types.Event | None = None):
    """Always resolve the true 3D Viewport WINDOW region & RegionView3D even when invoked from the N-Panel sidebar!"""
    area = context.area
    if area is None or area.type != "VIEW_3D":
        if context.screen:
            area = next((a for a in context.screen.areas if a.type == "VIEW_3D"), None)
    if area is None:
        return None, None, None

    win_region = next((r for r in area.regions if r.type == "WINDOW"), None)
    rv3d = area.spaces.active.region_3d if area.spaces and area.spaces.active else None
    if win_region is None or rv3d is None:
        return None, None, None

    if event is not None:
        mx = event.mouse_x - win_region.x
        my = event.mouse_y - win_region.y
        return win_region, rv3d, (mx, my)
    return win_region, rv3d, None


def _is_mouse_over_ui_panel(context: bpy.types.Context, event: bpy.types.Event) -> bool:
    """Return True if cursor is over the N-Panel sidebar, toolbar, or header (so panel buttons stay clickable!)."""
    area = context.area
    if area is None:
        return False
    mx, my = event.mouse_x, event.mouse_y
    for r in area.regions:
        if r.type in {"UI", "TOOLS", "HEADER", "TOOL_HEADER"} and r.width > 1 and r.height > 1:
            if r.x <= mx <= r.x + r.width and r.y <= my <= r.y + r.height:
                return True
    return False


def _draw_2d_button_pill(
    shader,
    x: float,
    y: float,
    w: float,
    h: float,
    label: str,
    bg_rgba: tuple[float, float, float, float],
    border_rgba: tuple[float, float, float, float],
    text_rgba: tuple[float, float, float, float] = (1.0, 1.0, 1.0, 1.0),
) -> tuple[float, float, float, float]:
    """Draw a crisp clickable 2D button pill in POST_PIXEL and return its (x, y, x+w, y+h) hit box."""
    # Border rect
    b = 2.0
    outer = [
        (x - b, y - b), (x + w + b, y - b), (x + w + b, y + h + b),
        (x - b, y - b), (x + w + b, y + h + b), (x - b, y + h + b),
    ]
    shader.bind()
    shader.uniform_float("color", border_rgba)
    batch_for_shader(shader, "TRIS", {"pos": outer}).draw(shader)

    # Fill rect
    inner = [
        (x, y), (x + w, y), (x + w, y + h),
        (x, y), (x + w, y + h), (x, y + h),
    ]
    shader.bind()
    shader.uniform_float("color", bg_rgba)
    batch_for_shader(shader, "TRIS", {"pos": inner}).draw(shader)

    font_id = 0
    blf.size(font_id, 14)
    tw, th = blf.dimensions(font_id, label)
    tx = x + (w - tw) * 0.5
    ty = y + (h - th) * 0.5 + 1.0
    blf.position(font_id, tx, ty, 0)
    blf.color(font_id, *text_rgba)
    blf.draw(font_id, label)
    return (x, y, x + w, y + h)


def _pt_in_rect(px: float, py: float, rect: tuple[float, float, float, float] | None) -> bool:
    if rect is None:
        return False
    return rect[0] <= px <= rect[2] and rect[1] <= py <= rect[3]


# ---------------------------------------------------------------------------
# Crisp Blender 4.2 - 5.3 GPU Drawing Helpers (Thick Polylines + 2D Squares)
# ---------------------------------------------------------------------------

def _get_uniform_shader():
    for name in ("UNIFORM_COLOR", "3D_UNIFORM_COLOR"):
        try:
            return gpu.shader.from_builtin(name)
        except Exception:
            continue
    return None


def _get_polyline_shader():
    try:
        return gpu.shader.from_builtin("POLYLINE_UNIFORM_COLOR")
    except Exception:
        return None


def _draw_thick_polyline_3d(
    coords: list[tuple[float, float, float]],
    rgba: tuple[float, float, float, float],
    width: float = 4.0,
    outline: bool = True,
) -> None:
    """Draw a genuinely thick, anti-aliased 3D line on Blender 4.x/5.3 OpenGL & Vulkan."""
    if len(coords) < 2:
        return
    poly_shader = _get_polyline_shader()
    if poly_shader is not None:
        vp = gpu.state.viewport_get()
        vp_size = (float(vp[2]), float(vp[3]))
        batch = batch_for_shader(poly_shader, "LINE_STRIP", {"pos": coords})
        if outline:
            poly_shader.bind()
            poly_shader.uniform_float("viewportSize", vp_size)
            poly_shader.uniform_float("lineWidth", width + 2.6)
            poly_shader.uniform_float("color", (0.05, 0.05, 0.07, 0.85))
            batch.draw(poly_shader)
        poly_shader.bind()
        poly_shader.uniform_float("viewportSize", vp_size)
        poly_shader.uniform_float("lineWidth", width)
        poly_shader.uniform_float("color", rgba)
        batch.draw(poly_shader)
        return

    # Fallback if POLYLINE_UNIFORM_COLOR unavailable
    shader = _get_uniform_shader()
    if shader is not None:
        gpu.state.line_width_set(width)
        shader.bind()
        shader.uniform_float("color", rgba)
        batch_for_shader(shader, "LINE_STRIP", {"pos": coords}).draw(shader)
        gpu.state.line_width_set(1.0)


def _draw_2d_square(
    shader,
    cx: float,
    cy: float,
    half_size: float,
    fill_rgba: tuple[float, float, float, float],
    border_rgba: tuple[float, float, float, float] = (0.05, 0.06, 0.08, 0.95),
    border_px: float = 2.0,
) -> None:
    """Draw a crisp screen-space filled square with border in POST_PIXEL (works on 100% of GPUs)."""
    o = half_size + border_px
    outer_tris = [
        (cx - o, cy - o), (cx + o, cy - o), (cx + o, cy + o),
        (cx - o, cy - o), (cx + o, cy + o), (cx - o, cy + o),
    ]
    shader.bind()
    shader.uniform_float("color", border_rgba)
    batch_for_shader(shader, "TRIS", {"pos": outer_tris}).draw(shader)

    h = half_size
    inner_tris = [
        (cx - h, cy - h), (cx + h, cy - h), (cx + h, cy + h),
        (cx - h, cy - h), (cx + h, cy + h), (cx - h, cy + h),
    ]
    shader.bind()
    shader.uniform_float("color", fill_rgba)
    batch_for_shader(shader, "TRIS", {"pos": inner_tris}).draw(shader)


def _draw_2d_circle(
    shader,
    cx: float,
    cy: float,
    radius_px: float,
    rgba: tuple[float, float, float, float],
    segs: int = 36,
) -> None:
    """Draw a crisp 2D brush ring cursor in POST_PIXEL."""
    pts = [
        (cx + radius_px * math.cos(2.0 * math.pi * i / segs), cy + radius_px * math.sin(2.0 * math.pi * i / segs))
        for i in range(segs + 1)
    ]
    poly = _get_polyline_shader()
    if poly is not None:
        vp = gpu.state.viewport_get()
        poly.bind()
        poly.uniform_float("viewportSize", (float(vp[2]), float(vp[3])))
        poly.uniform_float("lineWidth", 2.2)
        poly.uniform_float("color", rgba)
        batch_for_shader(poly, "LINE_STRIP", {"pos": pts}).draw(poly)
    else:
        shader.bind()
        shader.uniform_float("color", rgba)
        batch_for_shader(shader, "LINE_STRIP", {"pos": pts}).draw(shader)


def _draw_2d_cursor_label(x: float, y: float, text: str, rgba: tuple[float, float, float, float]) -> None:
    font_id = 0
    blf.size(font_id, 14)
    # Subtle dark drop shadow for readability on bright grey statues
    blf.position(font_id, x + 19, y - 9, 0)
    blf.color(font_id, 0.0, 0.0, 0.0, 0.85)
    blf.draw(font_id, text)
    blf.position(font_id, x + 18, y - 8, 0)
    blf.color(font_id, *rgba)
    blf.draw(font_id, text)


# ---------------------------------------------------------------------------
# Curve Object & Helper Utilities
# ---------------------------------------------------------------------------

def _extract_curve_world_points(curve_obj: bpy.types.Object) -> list[Vector]:
    if curve_obj is None or curve_obj.type != "CURVE" or not curve_obj.data.splines:
        return []
    spline = curve_obj.data.splines[0]
    mw = curve_obj.matrix_world
    pts: list[Vector] = []
    if spline.type == "BEZIER":
        for pt in spline.bezier_points:
            pts.append(mw @ pt.co)
    else:
        for pt in spline.points:
            pts.append(mw @ Vector((pt.co.x, pt.co.y, pt.co.z)))
    return pts


def _extract_ctrl_points(curve_obj: bpy.types.Object) -> list[Vector]:
    raw = curve_obj.get("kitcut_ctrl_pts")
    if raw is not None and len(raw) >= 9:
        pts = [Vector((raw[i], raw[i + 1], raw[i + 2])) for i in range(0, len(raw) - 2, 3)]
        if len(pts) >= 3:
            return pts
    all_pts = _extract_curve_world_points(curve_obj)
    if len(all_pts) <= 24:
        return all_pts
    step = len(all_pts) / 20.0
    return [all_pts[int(i * step) % len(all_pts)] for i in range(20)]


def create_curve_object_from_points(
    scene: bpy.types.Scene,
    points_world: list[Vector],
    target_obj: bpy.types.Object | None = None,
    ctrl_points_world: list[Vector] | None = None,
    cut_mode: str = "SURFACE_CURVE",
    plane_co_world: Vector | None = None,
    plane_no_world: Vector | None = None,
) -> bpy.types.Object:
    old = bpy.data.objects.get(um.CUT_CURVE_NAME)
    if old is not None:
        um.remove_object_and_data(old)
    old_surf = bpy.data.objects.get(um.CUT_SURFACE_NAME)
    if old_surf is not None:
        um.remove_object_and_data(old_surf)

    curve_data = bpy.data.curves.new(name=um.CUT_CURVE_NAME, type="CURVE")
    curve_data.dimensions = "3D"
    curve_data.bevel_depth = 0.0008
    curve_data.bevel_resolution = 2

    spline = curve_data.splines.new(type="POLY")
    spline.points.add(len(points_world) - 1)
    for i, pt in enumerate(points_world):
        spline.points[i].co = (pt.x, pt.y, pt.z, 1.0)
    spline.use_cyclic_u = True

    curve_obj = bpy.data.objects.new(um.CUT_CURVE_NAME, curve_data)
    curve_obj["kitcut_is_helper"] = True
    curve_obj["kitcut_is_cut_guide"] = True
    curve_obj["kitcut_cut_mode"] = cut_mode
    if target_obj is not None:
        curve_obj["kitcut_target_name"] = target_obj.name
    if ctrl_points_world:
        flat: list[float] = []
        for p in ctrl_points_world:
            flat.extend((float(p.x), float(p.y), float(p.z)))
        curve_obj["kitcut_ctrl_pts"] = flat
    if plane_co_world is not None and plane_no_world is not None:
        curve_obj["kitcut_plane_co"] = [float(plane_co_world.x), float(plane_co_world.y), float(plane_co_world.z)]
        n = plane_no_world.normalized()
        curve_obj["kitcut_plane_no"] = [float(n.x), float(n.y), float(n.z)]

    mat = um.get_or_create_preview_material("KitCut_CurveMat", (1.0, 0.72, 0.05, 1.0))
    curve_data.materials.append(mat)

    col = um.get_or_create_collection(scene, um.HELPER_COLLECTION_NAME, hide_viewport=False, hide_render=True)
    col.objects.link(curve_obj)
    curve_obj.show_in_front = True
    return curve_obj


def has_active_cut_guide() -> bool:
    return (
        bpy.data.objects.get(um.CUT_CURVE_NAME) is not None
        or bpy.data.objects.get(um.CUT_PLANE_NAME) is not None
    )


def clear_cut_guides() -> None:
    _SCANNED_REGION_CACHE.clear()
    for name in (um.CUT_PLANE_NAME, um.CUT_CURVE_NAME, um.CUT_SURFACE_NAME):
        obj = bpy.data.objects.get(name)
        if obj is not None:
            um.remove_object_and_data(obj)


def _resolve_cut_target(context: bpy.types.Context) -> bpy.types.Object | None:
    obj = context.active_object
    if obj is not None and obj.type == "MESH" and not um.is_helper_or_backup(obj):
        return obj
    for guide_name in (um.CUT_CURVE_NAME, um.CUT_PLANE_NAME):
        guide = bpy.data.objects.get(guide_name)
        if guide is not None and guide.get("kitcut_target_name"):
            cand = bpy.data.objects.get(guide["kitcut_target_name"])
            if cand is not None and cand.type == "MESH" and not um.is_helper_or_backup(cand):
                return cand
    tname = context.scene.kitcut.cut_target_name
    if tname:
        cand = bpy.data.objects.get(tname)
        if cand is not None and cand.type == "MESH" and not um.is_helper_or_backup(cand):
            return cand
    return None


def _build_full_path_world(
    graph: eng.MeshSurfaceGraph,
    ctrl_verts: list[int],
    closed: bool,
    groove_strength: float,
) -> list[Vector]:
    if not ctrl_verts:
        return []
    if len(ctrl_verts) == 1:
        return [graph.to_world(graph.bm.verts[ctrl_verts[0]].co)]

    n = len(ctrl_verts)
    seg_count = n if closed else (n - 1)
    out_verts: list[int] = []
    for i in range(seg_count):
        va = ctrl_verts[i]
        vb = ctrl_verts[(i + 1) % n]
        seg = graph.find_surface_path(va, vb, groove_strength=groove_strength, max_expansions=40000)
        if not seg:
            seg = [va, vb]
        if not out_verts:
            out_verts.extend(seg)
        else:
            out_verts.extend(seg[1:])
    return [graph.to_world(graph.bm.verts[vi].co) for vi in out_verts]


# ---------------------------------------------------------------------------
# Tool 1: Chấm Điểm + Hít Rãnh + Kéo Chỉnh Nút Vuông 2D Sắc Nét
# ---------------------------------------------------------------------------

class KITCUT_OT_draw_cut_points(bpy.types.Operator):
    bl_idname = "kitcut.draw_cut_points"
    bl_label = "Draw / Edit Cut Points"
    bl_description = "Click points around the surface (auto groove-snapping). Click first point to close, drag green squares to refine, Enter to confirm"
    bl_options = {"REGISTER", "UNDO"}

    edit_existing: BoolProperty(default=False, options={"SKIP_SAVE"})

    _handle_3d = None
    _handle_2d = None
    _graph: eng.MeshSurfaceGraph | None = None
    _target_name: str = ""
    _ctrl_verts: list[int]
    _ctrl_world: list[Vector]
    _path_world: list[Vector]
    _hover_path_world: list[Vector]
    _hover_pt_world: Vector | None = None
    _hover_vert_idx: int = -1
    _closed: bool = False
    _drag_idx: int = -1
    _hover_node_idx: int = -1
    _last_mouse: tuple[int, int] = (-999, -999)
    _last_hover_astar_time: float = 0.0

    @classmethod
    def poll(cls, context: bpy.types.Context) -> bool:
        return _resolve_cut_target(context) is not None

    def _groove_strength(self, context: bpy.types.Context) -> float:
        return 0.72 if context.scene.kitcut.cut_groove_snap else 0.0

    def _groove_radius_local(self, context: bpy.types.Context) -> float:
        rad_bu = um.mm_to_bu(context.scene.kitcut.cut_groove_radius_mm, context.scene)
        sx = self._graph.world_matrix.to_scale().length / math.sqrt(3.0) if self._graph else 1.0
        return rad_bu / max(sx, 1e-5)

    def _raycast_snapped(self, context: bpy.types.Context, mouse_xy: tuple[int, int]) -> tuple[Vector, int] | None:
        region, rv3d, _ = _get_view3d_window(context)
        if region is None or rv3d is None or self._graph is None:
            return None
        orig = view3d_utils.region_2d_to_origin_3d(region, rv3d, mouse_xy)
        direction = view3d_utils.region_2d_to_vector_3d(region, rv3d, mouse_xy)
        hit = self._graph.raycast_world(orig, direction)
        if hit is None:
            return None
        hit_local, _no, _fi = hit
        if context.scene.kitcut.cut_groove_snap:
            co_l, vi = self._graph.snap_point_to_groove(
                hit_local, self._groove_radius_local(context), min_concavity=0.25
            )
        else:
            vi = self._graph.nearest_vert_index(hit_local)
            co_l = self._graph.bm.verts[vi].co.copy()
        return self._graph.to_world(co_l), vi

    def _find_hovered_node(self, context: bpy.types.Context, mouse_xy: tuple[int, int], px_thresh: float = 15.0) -> int:
        region, rv3d, _ = _get_view3d_window(context)
        if region is None or rv3d is None:
            return -1
        mx, my = mouse_xy
        best_i = -1
        best_d2 = px_thresh * px_thresh
        for i, pw in enumerate(self._ctrl_world):
            p2d = view3d_utils.location_3d_to_region_2d(region, rv3d, pw)
            if p2d is None:
                continue
            d2 = (p2d.x - mx) ** 2 + (p2d.y - my) ** 2
            if d2 < best_d2:
                best_d2 = d2
                best_i = i
        return best_i

    def _find_insert_segment(self, context: bpy.types.Context, mouse_xy: tuple[int, int], px_thresh: float = 15.0) -> int:
        region, rv3d, _ = _get_view3d_window(context)
        if region is None or rv3d is None or len(self._ctrl_world) < 2:
            return -1
        m2 = Vector((mouse_xy[0], mouse_xy[1]))
        n = len(self._ctrl_world)
        best_seg = -1
        best_dist = px_thresh
        for i in range(n):
            a2 = view3d_utils.location_3d_to_region_2d(region, rv3d, self._ctrl_world[i])
            b2 = view3d_utils.location_3d_to_region_2d(region, rv3d, self._ctrl_world[(i + 1) % n])
            if a2 is None or b2 is None:
                continue
            ab = b2 - a2
            ab_len2 = ab.length_squared
            if ab_len2 < 1e-4:
                continue
            t = max(0.0, min(1.0, (m2 - a2).dot(ab) / ab_len2))
            d = (m2 - (a2 + ab * t)).length
            if d < best_dist:
                best_dist = d
                best_seg = i
        return best_seg

    def _rebuild_full_path(self, context: bpy.types.Context) -> None:
        if self._graph is None:
            return
        self._ctrl_world = [self._graph.to_world(self._graph.bm.verts[vi].co) for vi in self._ctrl_verts]
        self._path_world = _build_full_path_world(
            self._graph, self._ctrl_verts, closed=self._closed, groove_strength=self._groove_strength(context)
        )

    def _draw_3d(self) -> None:
        gpu.state.blend_set("ALPHA")
        gpu.state.depth_test_set("NONE")

        if len(self._path_world) >= 2:
            coords = [(p.x, p.y, p.z) for p in self._path_world]
            color = (1.0, 0.80, 0.05, 1.0) if self._closed else (0.25, 0.96, 0.30, 1.0)
            _draw_thick_polyline_3d(coords, color, width=4.0, outline=True)

        if not self._closed and len(self._hover_path_world) >= 2:
            hcoords = [(p.x, p.y, p.z) for p in self._hover_path_world]
            _draw_thick_polyline_3d(hcoords, (0.15, 0.92, 1.0, 0.92), width=3.0, outline=True)

        gpu.state.depth_test_set("LESS_EQUAL")
        gpu.state.blend_set("NONE")

    def _draw_2d(self) -> None:
        region = bpy.context.region
        rv3d = bpy.context.region_data
        if region is None or rv3d is None:
            return
        shader = _get_uniform_shader()
        if shader is None:
            return

        gpu.state.blend_set("ALPHA")
        hi = self._drag_idx if self._drag_idx >= 0 else self._hover_node_idx

        for i, pw in enumerate(self._ctrl_world):
            p2d = view3d_utils.location_3d_to_region_2d(region, rv3d, pw)
            if p2d is None:
                continue
            if not self._closed and i == 0 and len(self._ctrl_world) >= 3:
                is_close_hover = (self._hover_node_idx == 0)
                col = (0.10, 0.95, 1.0, 1.0) if is_close_hover else (1.0, 0.88, 0.08, 1.0)
                _draw_2d_square(shader, p2d.x, p2d.y, 7.0 if is_close_hover else 5.5, col)
            elif self._closed and i == hi:
                _draw_2d_square(shader, p2d.x, p2d.y, 6.5, (1.0, 0.45, 0.05, 1.0))
            else:
                _draw_2d_square(shader, p2d.x, p2d.y, 4.5, (0.15, 0.95, 0.25, 1.0))

        # Live snapped cursor dot
        if not self._closed and self._hover_pt_world is not None:
            h2d = view3d_utils.location_3d_to_region_2d(region, rv3d, self._hover_pt_world)
            if h2d is not None:
                _draw_2d_square(shader, h2d.x, h2d.y, 4.5, (0.15, 0.92, 1.0, 1.0))

        # Hint label when hovering Point #0 to close loop
        if not self._closed and len(self._ctrl_world) >= 3 and self._hover_node_idx == 0:
            vi_lang = bpy.context.scene.kitcut.language == "VI"
            _draw_2d_cursor_label(
                self._last_mouse[0], self._last_mouse[1],
                "Click để khép vòng" if vi_lang else "Click to close loop",
                (0.15, 0.95, 1.0, 1.0),
            )

        gpu.state.blend_set("NONE")

    def _update_header(self, context: bpy.types.Context) -> None:
        if not context.area:
            return
        kc = context.scene.kitcut
        snap_tag = "ON" if kc.cut_groove_snap else "OFF"
        if kc.language == "VI":
            if self._closed:
                text = (
                    f"[Chỉnh Đường Cắt: {len(self._ctrl_verts)} nút | Hít rãnh (R): {snap_tag}] "
                    "Kéo nút xanh: Chỉnh | Click dây: Thêm nút | Click Phải nút: Xóa | Enter: Xác nhận | Esc: Hủy"
                )
            else:
                text = (
                    f"[Chấm Điểm: {len(self._ctrl_verts)} điểm | Hít rãnh (R): {snap_tag}] "
                    "Click Trái: Thêm điểm (click điểm đầu để khép) | Click Phải: Bỏ | Giữa chuột: Xoay | Enter: Xong | Esc: Hủy"
                )
        else:
            if self._closed:
                text = (
                    f"[Edit Cut Loop: {len(self._ctrl_verts)} nodes | Groove Snap (R): {snap_tag}] "
                    "Drag green square: Move | Click line: Insert | RMB node: Delete | Enter: Confirm | Esc: Cancel"
                )
            else:
                text = (
                    f"[Draw Points: {len(self._ctrl_verts)} pts | Groove Snap (R): {snap_tag}] "
                    "LMB: Add point (click start to close) | RMB: Undo | MMB: Orbit | Enter: Finish | Esc: Cancel"
                )
        context.area.header_text_set(text)

    def _cleanup(self, context: bpy.types.Context) -> None:
        if self._handle_3d is not None:
            bpy.types.SpaceView3D.draw_handler_remove(self._handle_3d, "WINDOW")
            self._handle_3d = None
        if self._handle_2d is not None:
            bpy.types.SpaceView3D.draw_handler_remove(self._handle_2d, "WINDOW")
            self._handle_2d = None
        if self._graph is not None:
            self._graph.free()
            self._graph = None
        if context.area:
            context.area.header_text_set(None)
            context.area.tag_redraw()

    def invoke(self, context: bpy.types.Context, event: bpy.types.Event) -> set[str]:
        if context.area is None or context.area.type != "VIEW_3D":
            self.report({"WARNING"}, "Run inside a 3D Viewport.")
            return {"CANCELLED"}

        target = _resolve_cut_target(context)
        if target is None:
            self.report({"ERROR"}, tr("msg_select_mesh", context))
            return {"CANCELLED"}

        um.ensure_object_mode(context)
        um.apply_scale_preserving_location(context, target)

        self._target_name = target.name
        if context.window:
            context.window.cursor_set("WAIT")
        try:
            self._graph = eng.MeshSurfaceGraph(target)
            if context.scene.kitcut.cut_groove_snap:
                self._graph.ensure_concavity()
        finally:
            if context.window:
                context.window.cursor_set("DEFAULT")

        self._ctrl_verts = []
        self._ctrl_world = []
        self._path_world = []
        self._hover_path_world = []
        self._hover_pt_world = None
        self._hover_vert_idx = -1
        self._closed = False
        self._drag_idx = -1
        self._hover_node_idx = -1
        _win, _rv3d, win_mxy = _get_view3d_window(context, event)
        self._last_mouse = win_mxy if win_mxy is not None else (0, 0)
        self._last_hover_astar_time = 0.0

        if self.edit_existing:
            existing = bpy.data.objects.get(um.CUT_CURVE_NAME)
            if existing is not None:
                loaded_pts = _extract_ctrl_points(existing)
                for p in loaded_pts:
                    vi = self._graph.nearest_vert_index(self._graph.to_local(p))
                    if not self._ctrl_verts or self._ctrl_verts[-1] != vi:
                        self._ctrl_verts.append(vi)
                if len(self._ctrl_verts) >= 3:
                    self._closed = True
                    self._rebuild_full_path(context)
                existing.hide_viewport = True

        old_plane = bpy.data.objects.get(um.CUT_PLANE_NAME)
        if old_plane is not None:
            um.remove_object_and_data(old_plane)

        context.scene.kitcut.cut_target_name = target.name
        self._handle_3d = bpy.types.SpaceView3D.draw_handler_add(self._draw_3d, (), "WINDOW", "POST_VIEW")
        self._handle_2d = bpy.types.SpaceView3D.draw_handler_add(self._draw_2d, (), "WINDOW", "POST_PIXEL")
        context.window_manager.modal_handler_add(self)
        self._update_header(context)
        context.area.tag_redraw()
        return {"RUNNING_MODAL"}

    def _confirm_and_save(self, context: bpy.types.Context) -> set[str]:
        if len(self._ctrl_verts) < 3:
            self._cleanup(context)
            self.report({"WARNING"}, "Need at least 3 points to form a closed cut loop.")
            return {"CANCELLED"}

        self._closed = True
        self._rebuild_full_path(context)
        target = bpy.data.objects.get(self._target_name)
        pts_save = self._path_world if len(self._path_world) >= 3 else self._ctrl_world
        ctrl_save = list(self._ctrl_world)
        self._cleanup(context)

        _SCANNED_REGION_CACHE.clear()
        create_curve_object_from_points(
            context.scene, pts_save, target_obj=target, ctrl_points_world=ctrl_save, cut_mode="SURFACE_CURVE"
        )
        if target is not None:
            um.select_only(context, [target], active=target)
        return {"FINISHED"}

    def modal(self, context: bpy.types.Context, event: bpy.types.Event) -> set[str]:
        if event.type in {"MIDDLEMOUSE", "WHEELUPMOUSE", "WHEELDOWNMOUSE", "TRACKPADPAN", "TRACKPADZOOM"}:
            return {"PASS_THROUGH"}
        if event.alt and event.type in {"LEFTMOUSE", "RIGHTMOUSE", "MOUSEMOVE"}:
            return {"PASS_THROUGH"}

        _win, _rv3d, win_mxy = _get_view3d_window(context, event)
        if win_mxy is None:
            return {"PASS_THROUGH"}

        if event.type == "R" and event.value == "PRESS":
            kc = context.scene.kitcut
            kc.cut_groove_snap = not kc.cut_groove_snap
            if kc.cut_groove_snap and self._graph is not None:
                self._graph.ensure_concavity()
            self._update_header(context)
            if context.area:
                context.area.tag_redraw()
            return {"RUNNING_MODAL"}

        if event.type == "MOUSEMOVE":
            mxy = win_mxy
            if abs(mxy[0] - self._last_mouse[0]) + abs(mxy[1] - self._last_mouse[1]) < 3 and self._drag_idx < 0:
                return {"RUNNING_MODAL"}
            self._last_mouse = mxy

            if self._closed:
                if self._drag_idx >= 0:
                    hit = self._raycast_snapped(context, mxy)
                    if hit is not None:
                        _pw, vi = hit
                        if vi != self._ctrl_verts[self._drag_idx]:
                            self._ctrl_verts[self._drag_idx] = vi
                            self._rebuild_full_path(context)
                else:
                    self._hover_node_idx = self._find_hovered_node(context, mxy, px_thresh=14.0)
            else:
                self._hover_node_idx = self._find_hovered_node(context, mxy, px_thresh=16.0) if len(self._ctrl_verts) >= 3 else -1
                hit = self._raycast_snapped(context, mxy)
                if hit is not None:
                    self._hover_pt_world, self._hover_vert_idx = hit
                    if self._ctrl_verts:
                        now = time.perf_counter()
                        if now - self._last_hover_astar_time >= 0.04:
                            self._last_hover_astar_time = now
                            target_vi = self._ctrl_verts[0] if self._hover_node_idx == 0 else self._hover_vert_idx
                            seg = self._graph.find_surface_path(
                                self._ctrl_verts[-1], target_vi,
                                groove_strength=self._groove_strength(context),
                                max_expansions=6000,
                            )
                            if seg and seg[-1] == target_vi:
                                self._hover_path_world = [self._graph.to_world(self._graph.bm.verts[vi].co) for vi in seg]
                            else:
                                self._hover_path_world = [self._ctrl_world[-1], self._hover_pt_world]
                else:
                    self._hover_pt_world = None
                    self._hover_path_world = []

            if context.area:
                context.area.tag_redraw()
            return {"RUNNING_MODAL"}

        if event.type == "LEFTMOUSE" and event.value == "PRESS":
            if _is_mouse_over_ui_panel(context, event):
                return {"PASS_THROUGH"}
            mxy = win_mxy
            if self._closed:
                node_i = self._find_hovered_node(context, mxy, px_thresh=15.0)
                if node_i >= 0:
                    self._drag_idx = node_i
                    return {"RUNNING_MODAL"}
                seg_i = self._find_insert_segment(context, mxy, px_thresh=16.0)
                if seg_i >= 0:
                    hit = self._raycast_snapped(context, mxy)
                    if hit is not None:
                        _pw, vi = hit
                        insert_pos = seg_i + 1
                        self._ctrl_verts.insert(insert_pos, vi)
                        self._drag_idx = insert_pos
                        self._rebuild_full_path(context)
                        self._update_header(context)
                        if context.area:
                            context.area.tag_redraw()
                        return {"RUNNING_MODAL"}
                return {"PASS_THROUGH"}
            else:
                if len(self._ctrl_verts) >= 3 and self._find_hovered_node(context, mxy, px_thresh=16.0) == 0:
                    self._closed = True
                    self._hover_path_world = []
                    self._rebuild_full_path(context)
                    self._update_header(context)
                    if context.area:
                        context.area.tag_redraw()
                    return {"RUNNING_MODAL"}

                hit = self._raycast_snapped(context, mxy)
                if hit is not None:
                    _pw, vi = hit
                    if not self._ctrl_verts or self._ctrl_verts[-1] != vi:
                        self._ctrl_verts.append(vi)
                        self._rebuild_full_path(context)
                        self._update_header(context)
                        if context.area:
                            context.area.tag_redraw()
                    return {"RUNNING_MODAL"}
                return {"PASS_THROUGH"}

        if event.type == "LEFTMOUSE" and event.value == "RELEASE":
            if self._drag_idx >= 0:
                self._drag_idx = -1
                if context.area:
                    context.area.tag_redraw()
                return {"RUNNING_MODAL"}

        if event.type in {"RIGHTMOUSE", "BACK_SPACE", "DEL", "X"} and event.value == "PRESS":
            mxy = win_mxy
            if self._closed:
                node_i = self._find_hovered_node(context, mxy, px_thresh=15.0)
                if node_i >= 0 and len(self._ctrl_verts) > 3:
                    self._ctrl_verts.pop(node_i)
                    self._rebuild_full_path(context)
                    self._update_header(context)
                    if context.area:
                        context.area.tag_redraw()
                return {"RUNNING_MODAL"}
            else:
                if self._ctrl_verts:
                    self._ctrl_verts.pop()
                    self._rebuild_full_path(context)
                    self._update_header(context)
                    if context.area:
                        context.area.tag_redraw()
                return {"RUNNING_MODAL"}

        if event.type in {"RET", "NUMPAD_ENTER", "SPACE"} and event.value == "PRESS":
            return self._confirm_and_save(context)

        if event.type == "ESC" and event.value == "PRESS":
            existing = bpy.data.objects.get(um.CUT_CURVE_NAME)
            if existing is not None:
                existing.hide_viewport = False
            self._cleanup(context)
            return {"CANCELLED"}

        return {"RUNNING_MODAL"}


# ---------------------------------------------------------------------------
# Tool 2: Rê Quấn Vòng (60 FPS Glowing Thick White Ring!)
# ---------------------------------------------------------------------------

class KITCUT_OT_loop_wrap(bpy.types.Operator):
    bl_idname = "kitcut.loop_wrap"
    bl_label = "Interactive Loop Wrap"
    bl_description = "Move mouse to wrap a glowing cut ring around neck/arms/legs/waist/weapons. Tab: switch mode, Q/E: tilt, W/S: yaw, LMB: lock"
    bl_options = {"REGISTER", "UNDO"}

    _handle_3d = None
    _graph: eng.MeshSurfaceGraph | None = None
    _target_name: str = ""
    _ring_world: list[Vector]
    _mode_idx: int = 0
    _tilt_deg: float = 0.0
    _yaw_deg: float = 0.0
    _last_hit_local: Vector | None = None
    _last_face_idx: int = -1
    _last_plane_no_world: Vector = Vector((0.0, 0.0, 1.0))
    _last_plane_co_world: Vector = Vector((0.0, 0.0, 0.0))

    @classmethod
    def poll(cls, context: bpy.types.Context) -> bool:
        return _resolve_cut_target(context) is not None

    def _compute_plane_normal_world(self, context: bpy.types.Context) -> Vector:
        if self._mode_idx == 0:
            base = Vector((0.0, 0.0, 1.0))
            tilt_axis = Vector((1.0, 0.0, 0.0))
        elif self._mode_idx == 1:
            base = Vector((1.0, 0.0, 0.0))
            tilt_axis = Vector((0.0, 1.0, 0.0))
        elif self._mode_idx == 2:
            base = Vector((0.0, 1.0, 0.0))
            tilt_axis = Vector((1.0, 0.0, 0.0))
        else:
            _win, rv3d, _ = _get_view3d_window(context)
            if rv3d is not None:
                view_rot = rv3d.view_matrix.inverted().to_3x3()
                base = (view_rot @ Vector((0.0, 1.0, 0.0))).normalized()
                tilt_axis = (view_rot @ Vector((0.0, 0.0, 1.0))).normalized()
            else:
                base = Vector((0.0, 0.0, 1.0))
                tilt_axis = Vector((1.0, 0.0, 0.0))

        rot_tilt = Matrix.Rotation(math.radians(self._tilt_deg), 3, tilt_axis)
        rot_yaw = Matrix.Rotation(math.radians(self._yaw_deg), 3, Vector((0.0, 0.0, 1.0)))
        return (rot_yaw @ (rot_tilt @ base)).normalized()

    def _retrace_ring(self, context: bpy.types.Context) -> None:
        if self._graph is None or self._last_hit_local is None or self._last_face_idx < 0:
            self._ring_world = []
            return
        no_w = self._compute_plane_normal_world(context)
        no_l = (self._graph.world_matrix.to_3x3().transposed() @ no_w).normalized()
        pts_w, _faces = self._graph.trace_local_plane_loop(self._last_face_idx, self._last_hit_local, no_l)
        self._ring_world = pts_w
        self._last_plane_no_world = no_w
        self._last_plane_co_world = self._graph.to_world(self._last_hit_local)

    def _draw_3d(self) -> None:
        if len(self._ring_world) < 3:
            return
        coords = [(p.x, p.y, p.z) for p in self._ring_world]
        coords.append(coords[0])
        gpu.state.blend_set("ALPHA")
        gpu.state.depth_test_set("NONE")
        _draw_thick_polyline_3d(coords, (1.0, 1.0, 1.0, 1.0), width=4.5, outline=True)
        gpu.state.depth_test_set("LESS_EQUAL")
        gpu.state.blend_set("NONE")

    def _update_header(self, context: bpy.types.Context) -> None:
        if not context.area:
            return
        vi = context.scene.kitcut.language == "VI"
        modes_vi = ("Ngang (Z)", "Dọc (X)", "Dọc (Y)", "Theo Góc Nhìn")
        modes_en = ("Horizontal (Z)", "Vertical (X)", "Vertical (Y)", "View-Aligned")
        m_name = modes_vi[self._mode_idx] if vi else modes_en[self._mode_idx]
        if vi:
            text = (
                f"[Rê Quấn Vòng: {m_name} | Nghiêng {self._tilt_deg:+.0f}° | Xoay {self._yaw_deg:+.0f}°] "
                "Click Trái: Chốt vòng | Tab: Đổi Ngang/Dọc | Q/E: Nghiêng | W/S: Xoay góc | Esc: Hủy"
            )
        else:
            text = (
                f"[Loop Wrap: {m_name} | Tilt {self._tilt_deg:+.0f}° | Yaw {self._yaw_deg:+.0f}°] "
                "LMB: Lock Ring | Tab: Switch Mode | Q/E: Tilt | W/S: Yaw | Esc: Cancel"
            )
        context.area.header_text_set(text)

    def _cleanup(self, context: bpy.types.Context) -> None:
        if self._handle_3d is not None:
            bpy.types.SpaceView3D.draw_handler_remove(self._handle_3d, "WINDOW")
            self._handle_3d = None
        if self._graph is not None:
            self._graph.free()
            self._graph = None
        if context.area:
            context.area.header_text_set(None)
            context.area.tag_redraw()

    def invoke(self, context: bpy.types.Context, event: bpy.types.Event) -> set[str]:
        if context.area is None or context.area.type != "VIEW_3D":
            self.report({"WARNING"}, "Run inside a 3D Viewport.")
            return {"CANCELLED"}

        target = _resolve_cut_target(context)
        if target is None:
            self.report({"ERROR"}, tr("msg_select_mesh", context))
            return {"CANCELLED"}

        um.ensure_object_mode(context)
        um.apply_scale_preserving_location(context, target)

        self._target_name = target.name
        self._graph = eng.MeshSurfaceGraph(target)
        self._ring_world = []
        self._mode_idx = 0
        self._tilt_deg = 0.0
        self._yaw_deg = 0.0
        self._last_hit_local = None
        self._last_face_idx = -1

        old_plane = bpy.data.objects.get(um.CUT_PLANE_NAME)
        if old_plane is not None:
            um.remove_object_and_data(old_plane)

        context.scene.kitcut.cut_target_name = target.name
        self._handle_3d = bpy.types.SpaceView3D.draw_handler_add(self._draw_3d, (), "WINDOW", "POST_VIEW")
        context.window_manager.modal_handler_add(self)
        self._update_header(context)
        context.area.tag_redraw()
        return {"RUNNING_MODAL"}

    def modal(self, context: bpy.types.Context, event: bpy.types.Event) -> set[str]:
        if event.type in {"MIDDLEMOUSE", "WHEELUPMOUSE", "WHEELDOWNMOUSE", "TRACKPADPAN", "TRACKPADZOOM"}:
            return {"PASS_THROUGH"}
        if event.alt and event.type in {"LEFTMOUSE", "RIGHTMOUSE", "MOUSEMOVE"}:
            return {"PASS_THROUGH"}

        if event.type == "MOUSEMOVE":
            region, rv3d, mxy = _get_view3d_window(context, event)
            if region is not None and rv3d is not None and mxy is not None and self._graph is not None:
                orig = view3d_utils.region_2d_to_origin_3d(region, rv3d, mxy)
                direction = view3d_utils.region_2d_to_vector_3d(region, rv3d, mxy)
                hit = self._graph.raycast_world(orig, direction)
                if hit is not None:
                    self._last_hit_local, _no, self._last_face_idx = hit
                    self._retrace_ring(context)
                else:
                    self._ring_world = []
                if context.area:
                    context.area.tag_redraw()
            return {"RUNNING_MODAL"}

        if event.type == "TAB" and event.value == "PRESS":
            self._mode_idx = (self._mode_idx + 1) % 4
            self._tilt_deg = 0.0
            self._retrace_ring(context)
            self._update_header(context)
            if context.area:
                context.area.tag_redraw()
            return {"RUNNING_MODAL"}

        if event.type in {"Q", "E", "W", "S"} and event.value == "PRESS":
            step = 1.0 if event.shift else 5.0
            if event.type == "Q":
                self._tilt_deg -= step
            elif event.type == "E":
                self._tilt_deg += step
            elif event.type == "W":
                self._yaw_deg += step * 2.0
            elif event.type == "S":
                self._yaw_deg -= step * 2.0
            self._retrace_ring(context)
            self._update_header(context)
            if context.area:
                context.area.tag_redraw()
            return {"RUNNING_MODAL"}

        if event.type == "LEFTMOUSE" and event.value == "PRESS":
            if _is_mouse_over_ui_panel(context, event):
                return {"PASS_THROUGH"}
            if len(self._ring_world) >= 4:
                target = bpy.data.objects.get(self._target_name)
                pts_save = list(self._ring_world)
                p_co = self._last_plane_co_world.copy()
                p_no = self._last_plane_no_world.copy()
                step_f = max(1.0, len(pts_save) / 18.0)
                ctrl_save = [pts_save[int(i * step_f) % len(pts_save)] for i in range(min(18, len(pts_save)))]
                self._cleanup(context)

                _SCANNED_REGION_CACHE.clear()
                create_curve_object_from_points(
                    context.scene, pts_save, target_obj=target, ctrl_points_world=ctrl_save,
                    cut_mode="PLANAR_LOOP", plane_co_world=p_co, plane_no_world=p_no,
                )
                if target is not None:
                    um.select_only(context, [target], active=target)
                return {"FINISHED"}
            return {"RUNNING_MODAL"}

        if event.type in {"ESC", "RIGHTMOUSE"} and event.value == "PRESS":
            self._cleanup(context)
            return {"CANCELLED"}

        return {"RUNNING_MODAL"}


# ---------------------------------------------------------------------------
# Tool 3: Quét / Chọn Rãnh (Watershed Concave-Barrier Region Growing!)
# ---------------------------------------------------------------------------

_SCAN_SCALES = ("SMALL", "MEDIUM", "LARGE")


class KITCUT_OT_groove_scan(bpy.types.Operator):
    bl_idname = "kitcut.groove_scan"
    bl_label = "Scan / Pick Groove"
    bl_description = "Hover over a part (bracer, boot, trident head, hand, crown) to auto-detect its encircling groove via Watershed. [ / ] or Shift+Scroll to change region size"
    bl_options = {"REGISTER", "UNDO"}

    _handle_3d = None
    _handle_2d = None
    _timer = None
    _graph: eng.MeshSurfaceGraph | None = None
    _target_name: str = ""
    _ctrl_world: list[Vector]
    _ring_world: list[Vector]
    _preview_tris: list[tuple[Vector, Vector, Vector]]
    _region_faces: set[int]
    _mouse_xy: tuple[int, int] = (0, 0)
    _pending_hit: tuple[int, Vector] | None = None
    _last_hit_cache: tuple[int, Vector] | None = None
    _last_move_time: float = 0.0
    _scanning: bool = False

    @classmethod
    def poll(cls, context: bpy.types.Context) -> bool:
        return _resolve_cut_target(context) is not None

    def _scan_params(self, context: bpy.types.Context) -> tuple[float, int]:
        scale_mode = context.scene.kitcut.cut_scan_scale
        base_mm = context.scene.kitcut.cut_groove_radius_mm
        if scale_mode == "SMALL":
            mult, max_f = 1.6, 3500
        elif scale_mode == "LARGE":
            mult, max_f = 5.0, 22000
        else:
            mult, max_f = 3.0, 10000

        rad_bu = um.mm_to_bu(base_mm * mult, context.scene)
        sx = self._graph.world_matrix.to_scale().length / math.sqrt(3.0) if self._graph else 1.0
        return max(rad_bu / max(sx, 1e-5), 0.005), max_f

    def _draw_3d(self) -> None:
        gpu.state.blend_set("ALPHA")

        # Soft orange highlight over the entire detected part (just like KitCut's chon-ranh.mp4!)
        if self._preview_tris:
            shader = _get_uniform_shader()
            if shader is not None:
                tri_coords = []
                for a, b, c in self._preview_tris:
                    tri_coords.append((a.x, a.y, a.z))
                    tri_coords.append((b.x, b.y, b.z))
                    tri_coords.append((c.x, c.y, c.z))
                gpu.state.depth_test_set("LESS_EQUAL")
                shader.bind()
                shader.uniform_float("color", (1.0, 0.48, 0.14, 0.42))
                batch_for_shader(shader, "TRIS", {"pos": tri_coords}).draw(shader)

        # Thick gold groove ring hugging the exact encircling boundary!
        if len(self._ring_world) >= 3:
            coords = [(p.x, p.y, p.z) for p in self._ring_world]
            coords.append(coords[0])
            gpu.state.depth_test_set("NONE")
            _draw_thick_polyline_3d(coords, (1.0, 0.86, 0.05, 1.0), width=4.5, outline=True)

        gpu.state.depth_test_set("LESS_EQUAL")
        gpu.state.blend_set("NONE")

    def _draw_2d(self) -> None:
        mx, my = self._mouse_xy
        vi = bpy.context.scene.kitcut.language == "VI"
        if len(self._ring_world) >= 3:
            label = "Click: Chọn | Enter: Tách luôn" if vi else "Click: Lock | Enter: Split now"
            _draw_2d_cursor_label(mx, my, label, (1.0, 0.92, 0.12, 1.0))
        elif self._scanning:
            label = "Đang tìm viền..." if vi else "Scanning groove..."
            _draw_2d_cursor_label(mx, my, label, (0.90, 0.94, 1.0, 0.95))

        # Bottom-center clear HUD bar in 3D Viewport
        shader = _get_uniform_shader()
        win_r = bpy.context.region
        if shader is not None and win_r is not None:
            gpu.state.blend_set("ALPHA")
            bar_w = 560.0
            bar_h = 34.0
            bx = (win_r.width - bar_w) * 0.5
            by = 22.0
            if len(self._ring_world) >= 3:
                txt = (
                    "Click Trái: Chọn vùng  •  Enter / Shift+Click: TÁCH NGAY  •  [ / ]: Đổi cỡ  •  Esc: Hủy"
                    if vi else
                    "LMB: Lock Region  •  Enter / Shift+Click: SPLIT NOW  •  [ / ]: Size  •  Esc: Cancel"
                )
                bg = (0.10, 0.45, 0.20, 0.90)
                bd = (0.30, 0.95, 0.45, 0.95)
            else:
                txt = (
                    "Rê chuột lên bộ phận cần tách & dừng nhẹ  •  [ / ]: Đổi cỡ Nhỏ/Vừa/Lớn  •  Esc: Hủy"
                    if vi else
                    "Hover over part & pause briefly  •  [ / ]: Small/Med/Large  •  Esc: Cancel"
                )
                bg = (0.10, 0.12, 0.16, 0.85)
                bd = (0.45, 0.55, 0.70, 0.85)
            _draw_2d_button_pill(shader, bx, by, bar_w, bar_h, txt, bg, bd)
            gpu.state.blend_set("NONE")

    def _update_header(self, context: bpy.types.Context) -> None:
        if not context.area:
            return
        kc = context.scene.kitcut
        sc_vi = {"SMALL": "Nhỏ", "MEDIUM": "Vừa", "LARGE": "Lớn"}
        sc_en = {"SMALL": "Small", "MEDIUM": "Medium", "LARGE": "Large"}
        if kc.language == "VI":
            status = "Đã bắt rãnh! Click Trái để chốt" if self._ring_world else "Rê chuột lên bộ phận cần tách & dừng nhẹ"
            text = (
                f"[Quét Chọn Rãnh | Cỡ vùng: {sc_vi[kc.cut_scan_scale]}] {status} | "
                "[ / ] hoặc Shift+Cuộn: Đổi cỡ vùng | Giữa chuột: Xoay | Esc: Hủy"
            )
        else:
            status = "Groove locked! LMB to accept" if self._ring_world else "Hover over target part & pause briefly"
            text = (
                f"[Groove Scan | Region: {sc_en[kc.cut_scan_scale]}] {status} | "
                "[ / ] or Shift+Wheel: Region Size | MMB: Orbit | Esc: Cancel"
            )
        context.area.header_text_set(text)

    def _cleanup(self, context: bpy.types.Context) -> None:
        if self._timer is not None:
            context.window_manager.event_timer_remove(self._timer)
            self._timer = None
        if self._handle_3d is not None:
            bpy.types.SpaceView3D.draw_handler_remove(self._handle_3d, "WINDOW")
            self._handle_3d = None
        if self._handle_2d is not None:
            bpy.types.SpaceView3D.draw_handler_remove(self._handle_2d, "WINDOW")
            self._handle_2d = None
        if self._graph is not None:
            self._graph.free()
            self._graph = None
        if context.area:
            context.area.header_text_set(None)
            context.area.tag_redraw()

    def invoke(self, context: bpy.types.Context, event: bpy.types.Event) -> set[str]:
        if context.area is None or context.area.type != "VIEW_3D":
            self.report({"WARNING"}, "Run inside a 3D Viewport.")
            return {"CANCELLED"}

        target = _resolve_cut_target(context)
        if target is None:
            self.report({"ERROR"}, tr("msg_select_mesh", context))
            return {"CANCELLED"}

        um.ensure_object_mode(context)
        um.apply_scale_preserving_location(context, target)

        self._target_name = target.name
        if context.window:
            context.window.cursor_set("WAIT")
        try:
            self._graph = eng.MeshSurfaceGraph(target)
            self._graph.ensure_concavity()
        finally:
            if context.window:
                context.window.cursor_set("DEFAULT")

        self._ctrl_world = []
        self._ring_world = []
        self._preview_tris = []
        self._region_faces = set()
        self._pending_hit = None
        self._last_hit_cache = None
        self._last_move_time = time.perf_counter()
        self._scanning = False
        _win, _rv3d, win_mxy = _get_view3d_window(context, event)
        self._mouse_xy = win_mxy if win_mxy is not None else (0, 0)

        old_plane = bpy.data.objects.get(um.CUT_PLANE_NAME)
        if old_plane is not None:
            um.remove_object_and_data(old_plane)

        context.scene.kitcut.cut_target_name = target.name
        self._handle_3d = bpy.types.SpaceView3D.draw_handler_add(self._draw_3d, (), "WINDOW", "POST_VIEW")
        self._handle_2d = bpy.types.SpaceView3D.draw_handler_add(self._draw_2d, (), "WINDOW", "POST_PIXEL")
        self._timer = context.window_manager.event_timer_add(0.06, window=context.window)
        context.window_manager.modal_handler_add(self)
        self._update_header(context)
        context.area.tag_redraw()
        return {"RUNNING_MODAL"}

    def _cycle_scan_scale(self, context: bpy.types.Context, delta: int) -> None:
        kc = context.scene.kitcut
        idx = _SCAN_SCALES.index(kc.cut_scan_scale)
        kc.cut_scan_scale = _SCAN_SCALES[max(0, min(len(_SCAN_SCALES) - 1, idx + delta))]
        if self._last_hit_cache is not None:
            self._pending_hit = self._last_hit_cache
            self._last_move_time = 0.0
        self._update_header(context)

    def modal(self, context: bpy.types.Context, event: bpy.types.Event) -> set[str]:
        if event.type in {"MIDDLEMOUSE", "WHEELUPMOUSE", "WHEELDOWNMOUSE", "TRACKPADPAN", "TRACKPADZOOM"}:
            if event.shift and event.type in {"WHEELUPMOUSE", "WHEELDOWNMOUSE"}:
                self._cycle_scan_scale(context, 1 if event.type == "WHEELUPMOUSE" else -1)
                return {"RUNNING_MODAL"}
            return {"PASS_THROUGH"}
        if event.alt and event.type in {"LEFTMOUSE", "RIGHTMOUSE", "MOUSEMOVE"}:
            return {"PASS_THROUGH"}

        if event.type in {"LEFT_BRACKET", "RIGHT_BRACKET"} and event.value == "PRESS":
            self._cycle_scan_scale(context, -1 if event.type == "LEFT_BRACKET" else 1)
            return {"RUNNING_MODAL"}

        if event.type == "MOUSEMOVE":
            region, rv3d, mxy = _get_view3d_window(context, event)
            if region is not None and rv3d is not None and mxy is not None and self._graph is not None:
                self._mouse_xy = mxy
                if _is_mouse_over_ui_panel(context, event):
                    return {"PASS_THROUGH"}
                orig = view3d_utils.region_2d_to_origin_3d(region, rv3d, self._mouse_xy)
                direction = view3d_utils.region_2d_to_vector_3d(region, rv3d, self._mouse_xy)
                hit = self._graph.raycast_world(orig, direction)
                if hit is not None:
                    hit_local, _no, fi = hit
                    self._pending_hit = (fi, hit_local)
                    self._last_hit_cache = (fi, hit_local)
                    self._last_move_time = time.perf_counter()
                    self._scanning = True
                else:
                    self._pending_hit = None
                    self._scanning = False
                    self._ring_world = []
                    self._preview_tris = []
                    self._region_faces = set()
                if context.area:
                    context.area.tag_redraw()
            return {"RUNNING_MODAL"}

        if event.type == "TIMER" and self._pending_hit is not None:
            if time.perf_counter() - self._last_move_time >= 0.09:
                fi, hit_local = self._pending_hit
                self._pending_hit = None
                rad_l, max_f = self._scan_params(context)
                ctrl_w, ring_w, tris_w, reg_faces = self._graph.detect_groove_ring(
                    fi, hit_local, search_radius_local=rad_l, max_region_faces=max_f
                )
                self._ctrl_world = ctrl_w
                self._ring_world = ring_w
                self._preview_tris = tris_w
                self._region_faces = reg_faces
                self._scanning = False
                self._update_header(context)
                if context.area:
                    context.area.tag_redraw()
            return {"RUNNING_MODAL"}

        if (event.type == "LEFTMOUSE" and event.value == "PRESS") or (
            event.type in {"RET", "NUMPAD_ENTER", "SPACE"} and event.value == "PRESS"
        ):
            if event.type == "LEFTMOUSE" and _is_mouse_over_ui_panel(context, event):
                return {"PASS_THROUGH"}
            # Flush pending hover scan immediately if user clicked/pressed Enter before 90ms debounce!
            if self._pending_hit is not None and self._graph is not None:
                fi, hit_local = self._pending_hit
                self._pending_hit = None
                rad_l, max_f = self._scan_params(context)
                ctrl_w, ring_w, tris_w, reg_faces = self._graph.detect_groove_ring(
                    fi, hit_local, search_radius_local=rad_l, max_region_faces=max_f
                )
                self._ctrl_world = ctrl_w
                self._ring_world = ring_w
                self._preview_tris = tris_w
                self._region_faces = reg_faces
                self._scanning = False
            if len(self._ring_world) >= 4 or len(self._region_faces) >= 4:
                split_now = (event.type in {"RET", "NUMPAD_ENTER", "SPACE"}) or bool(event.shift)
                target = bpy.data.objects.get(self._target_name)
                pts_save = list(self._ring_world)
                ctrl_save = list(self._ctrl_world)
                faces_save = set(self._region_faces)
                self._cleanup(context)

                _SCANNED_REGION_CACHE.clear()
                if target is not None and len(faces_save) >= 4:
                    _SCANNED_REGION_CACHE[target.name] = faces_save

                if len(pts_save) >= 3:
                    create_curve_object_from_points(
                        context.scene, pts_save, target_obj=target, ctrl_points_world=ctrl_save,
                        cut_mode="GROOVE_REGION" if len(faces_save) >= 4 else "SURFACE_CURVE",
                    )
                if target is not None:
                    um.select_only(context, [target], active=target)

                if split_now:
                    bpy.ops.kitcut.execute_cut()
                else:
                    self.report({"INFO"}, tr("msg_groove_locked", context, n=len(faces_save)))
                return {"FINISHED"}
            return {"RUNNING_MODAL"}

        if event.type in {"ESC", "RIGHTMOUSE"} and event.value == "PRESS":
            self._cleanup(context)
            return {"CANCELLED"}

        return {"RUNNING_MODAL"}


# ---------------------------------------------------------------------------
# Tool 4: Tô Chọn Tách Bộ Phận (Interactive Paint Separate — e.g. Poseidon's Trident!)
# ---------------------------------------------------------------------------

class KITCUT_OT_paint_separate_part(bpy.types.Operator):
    bl_idname = "kitcut.paint_separate_part"
    bl_label = "Paint Separate Part"
    bl_description = "Brush-paint any part (like a trident, weapon, arm, crown) and press Enter to cleanly separate it into its own watertight piece — even if attached at multiple points!"
    bl_options = {"REGISTER", "UNDO"}

    _handle_3d = None
    _handle_2d = None
    _graph: eng.MeshSurfaceGraph | None = None
    _target_name: str = ""
    _painted: set[int]
    _tri_coords: list[tuple[float, float, float]]
    _seam_segs: list[tuple[float, float, float]]
    _painting: bool = False
    _erasing: bool = False
    _mouse_xy: tuple[int, int] = (0, 0)
    _last_paint_xy: tuple[int, int] | None = None
    _brush_px: float = 36.0
    _last_rebuild: float = 0.0
    _btn_split_rect: tuple[float, float, float, float] | None = None
    _btn_clean_rect: tuple[float, float, float, float] | None = None
    _btn_wrap_rect: tuple[float, float, float, float] | None = None
    _btn_clear_rect: tuple[float, float, float, float] | None = None
    _btn_cancel_rect: tuple[float, float, float, float] | None = None

    @classmethod
    def poll(cls, context: bpy.types.Context) -> bool:
        return _resolve_cut_target(context) is not None

    def _brush_radius_local(self, context: bpy.types.Context) -> float:
        rad_bu = um.mm_to_bu(context.scene.kitcut.paint_brush_mm, context.scene)
        sx = self._graph.world_matrix.to_scale().length / math.sqrt(3.0) if self._graph else 1.0
        return max(rad_bu / max(sx, 1e-5), 0.002)

    def _estimate_brush_px(self, context: bpy.types.Context, hit_world: Vector) -> float:
        region, rv3d, _ = _get_view3d_window(context)
        if region is None or rv3d is None:
            return 34.0
        rad_bu = um.mm_to_bu(context.scene.kitcut.paint_brush_mm, context.scene)
        right_vec = rv3d.view_matrix.inverted().to_3x3() @ Vector((1.0, 0.0, 0.0))
        p0 = view3d_utils.location_3d_to_region_2d(region, rv3d, hit_world)
        p1 = view3d_utils.location_3d_to_region_2d(region, rv3d, hit_world + right_vec.normalized() * rad_bu)
        if p0 is not None and p1 is not None:
            return max(10.0, min(180.0, (p1 - p0).length))
        return 34.0

    def _rebuild_tri_preview(self) -> None:
        if self._graph is None or not self._painted:
            self._tri_coords = []
            self._seam_segs = []
            return
        bm = self._graph.bm
        mw = self._graph.world_matrix
        # Cap drawn triangles at ~12k via even stride so viewport stays 60 FPS on 200k meshes!
        n_sel = len(self._painted)
        stride = max(1, n_sel // 10000)
        coords: list[tuple[float, float, float]] = []
        for idx, fi in enumerate(self._painted):
            if stride > 1 and (idx % stride != 0):
                continue
            vs = bm.faces[fi].verts
            nv = len(vs)
            if nv < 3:
                continue
            p0 = mw @ vs[0].co
            for k in range(1, nv - 1):
                pk = mw @ vs[k].co
                pk1 = mw @ vs[k + 1].co
                coords.append((p0.x, p0.y, p0.z))
                coords.append((pk.x, pk.y, pk.z))
                coords.append((pk1.x, pk1.y, pk1.z))
        self._tri_coords = coords
        self._seam_segs = self._graph.get_selection_boundary_segments_world(self._painted, max_segments=3500)

    def _apply_brush_at(self, context: bpy.types.Context, mouse_xy: tuple[int, int], erase: bool, force_rebuild: bool = False) -> bool:
        region, rv3d, _ = _get_view3d_window(context)
        if region is None or rv3d is None or self._graph is None:
            return False
        orig = view3d_utils.region_2d_to_origin_3d(region, rv3d, mouse_xy)
        direction = view3d_utils.region_2d_to_vector_3d(region, rv3d, mouse_xy)
        hit = self._graph.raycast_world(orig, direction)
        if hit is None:
            return False
        hit_local, _no, fi = hit
        self._brush_px = self._estimate_brush_px(context, self._graph.to_world(hit_local))
        ray_dir_local = (self._graph.inv_world.to_3x3() @ direction).normalized()
        # Use backface wrap when PAINTING thin parts (if enabled); keep ERASE surface-only for precision around fingers!
        use_wrap = (not erase) and bool(context.scene.kitcut.paint_wrap_through)
        faces = self._graph.get_faces_in_brush(
            fi, hit_local, self._brush_radius_local(context),
            ray_dir_local=ray_dir_local, wrap_through=use_wrap,
        )
        if not faces:
            return False
        before = len(self._painted)
        if erase:
            self._painted.difference_update(faces)
        else:
            self._painted.update(faces)
        if len(self._painted) != before:
            now = time.perf_counter()
            if force_rebuild or (now - self._last_rebuild >= 0.035):
                self._last_rebuild = now
                self._rebuild_tri_preview()
            return True
        return False

    def _apply_brush_stroke(self, context: bpy.types.Context, p_from: tuple[int, int], p_to: tuple[int, int], erase: bool) -> bool:
        """Interpolate brush stamps along fast drags so strokes never leave Swiss-cheese gaps!"""
        dx = p_to[0] - p_from[0]
        dy = p_to[1] - p_from[1]
        dist_px = math.hypot(dx, dy)
        step_px = max(6.0, self._brush_px * 0.35)
        n_steps = max(1, min(14, int(dist_px / step_px)))
        changed = False
        for k in range(1, n_steps + 1):
            t = k / float(n_steps)
            sx = int(p_from[0] + dx * t)
            sy = int(p_from[1] + dy * t)
            if self._apply_brush_at(context, (sx, sy), erase=erase, force_rebuild=False):
                changed = True
        if changed:
            now = time.perf_counter()
            if now - self._last_rebuild >= 0.035:
                self._last_rebuild = now
                self._rebuild_tri_preview()
        return changed

    def _draw_3d(self) -> None:
        if not self._tri_coords and not self._seam_segs:
            return
        gpu.state.blend_set("ALPHA")
        if self._tri_coords:
            shader = _get_uniform_shader()
            if shader is not None:
                gpu.state.depth_test_set("LESS_EQUAL")
                shader.bind()
                shader.uniform_float("color", (1.0, 0.45, 0.08, 0.50))
                batch_for_shader(shader, "TRIS", {"pos": self._tri_coords}).draw(shader)
        # Crisp bright yellow seam outline around the exact cut boundary (immediately reveals any hole!)
        if len(self._seam_segs) >= 2:
            poly = _get_polyline_shader()
            if poly is not None:
                vp = gpu.state.viewport_get()
                gpu.state.depth_test_set("LESS_EQUAL")
                poly.bind()
                poly.uniform_float("viewportSize", (float(vp[2]), float(vp[3])))
                poly.uniform_float("lineWidth", 2.6)
                poly.uniform_float("color", (1.0, 0.92, 0.08, 0.98))
                batch_for_shader(poly, "LINES", {"pos": self._seam_segs}).draw(poly)
            else:
                shader = _get_uniform_shader()
                if shader is not None:
                    shader.bind()
                    shader.uniform_float("color", (1.0, 0.92, 0.08, 0.98))
                    batch_for_shader(shader, "LINES", {"pos": self._seam_segs}).draw(shader)
        gpu.state.blend_set("NONE")

    def _draw_2d(self) -> None:
        shader = _get_uniform_shader()
        if shader is None:
            return
        mx, my = self._mouse_xy
        gpu.state.blend_set("ALPHA")

        # Draw clickable on-screen action buttons at bottom-center of 3D Viewport!
        win_r = bpy.context.region
        if win_r is not None:
            kc = bpy.context.scene.kitcut
            vi = kc.language == "VI"
            n_p = len(self._painted)
            w_split = 205.0
            w_clean = 118.0
            w_wrap = 138.0
            w_clear = 92.0
            w_cancel = 92.0
            gap = 9.0
            total_w = w_split + w_clean + w_wrap + w_clear + w_cancel + gap * 4.0
            sx = (win_r.width - total_w) * 0.5
            sy = 24.0
            bh = 36.0

            split_lbl = (f"TÁCH NGAY ({n_p:,})" if vi else f"SEPARATE ({n_p:,})") if n_p >= 4 else ("Tô chọn trước" if vi else "Paint first")
            split_bg = (0.10, 0.58, 0.22, 0.94) if n_p >= 4 else (0.25, 0.28, 0.32, 0.85)
            split_bd = (0.30, 0.98, 0.45, 1.0) if n_p >= 4 else (0.50, 0.55, 0.60, 0.85)
            self._btn_split_rect = _draw_2d_button_pill(shader, sx, sy, w_split, bh, split_lbl, split_bg, split_bd)

            x2 = sx + w_split + gap
            self._btn_clean_rect = _draw_2d_button_pill(
                shader, x2, sy, w_clean, bh,
                "Lấp Lỗ (B)" if vi else "Fill Holes (B)",
                (0.14, 0.40, 0.68, 0.92), (0.42, 0.78, 1.0, 0.95),
            )

            x3 = x2 + w_clean + gap
            wrap_on = bool(kc.paint_wrap_through)
            wrap_lbl = ("Xuyên: BẬT (X)" if wrap_on else "Xuyên: TẮT (X)") if vi else ("Wrap: ON (X)" if wrap_on else "Wrap: OFF (X)")
            wrap_bg = (0.62, 0.38, 0.08, 0.92) if wrap_on else (0.22, 0.25, 0.30, 0.90)
            wrap_bd = (1.0, 0.75, 0.20, 0.95) if wrap_on else (0.52, 0.58, 0.66, 0.85)
            self._btn_wrap_rect = _draw_2d_button_pill(shader, x3, sy, w_wrap, bh, wrap_lbl, wrap_bg, wrap_bd)

            x4 = x3 + w_wrap + gap
            self._btn_clear_rect = _draw_2d_button_pill(
                shader, x4, sy, w_clear, bh,
                "Xóa (C)" if vi else "Clear (C)",
                (0.22, 0.26, 0.34, 0.90), (0.55, 0.65, 0.80, 0.90),
            )

            x5 = x4 + w_clear + gap
            self._btn_cancel_rect = _draw_2d_button_pill(
                shader, x5, sy, w_cancel, bh,
                "Hủy (Esc)" if vi else "Cancel (Esc)",
                (0.58, 0.14, 0.14, 0.92), (0.98, 0.38, 0.38, 0.95),
            )

            hint = (
                "Kéo Trái: Tô  •  Ctrl+Kéo: Tẩy mặt trước  •  F: Lan theo rãnh  •  [ / ]: Cỡ cọ  •  B: Lấp lỗ mặt sau  •  Enter: Tách"
                if vi else
                "LMB Drag: Paint  •  Ctrl+Drag: Surface Erase  •  F: Groove Fill  •  [ / ]: Size  •  B: Fill Holes  •  Enter: Separate"
            )
            _draw_2d_button_pill(
                shader, sx, sy + bh + 8.0, total_w, 24.0, hint,
                (0.08, 0.10, 0.14, 0.78), (0.35, 0.42, 0.52, 0.70), (0.92, 0.95, 1.0, 0.95),
            )

        over_hud = (
            _pt_in_rect(mx, my, self._btn_split_rect)
            or _pt_in_rect(mx, my, self._btn_clean_rect)
            or _pt_in_rect(mx, my, self._btn_wrap_rect)
            or _pt_in_rect(mx, my, self._btn_clear_rect)
            or _pt_in_rect(mx, my, self._btn_cancel_rect)
        )
        if not over_hud:
            col = (0.15, 0.85, 1.0, 0.95) if self._erasing else (1.0, 0.55, 0.10, 0.95)
            _draw_2d_circle(shader, mx, my, self._brush_px, col)
        gpu.state.blend_set("NONE")

    def _update_header(self, context: bpy.types.Context) -> None:
        if not context.area:
            return
        kc = context.scene.kitcut
        if kc.language == "VI":
            text = (
                f"[Tô Chọn Tách Phần: {len(self._painted):,} mặt | Cọ: {kc.paint_brush_mm:.0f}mm] "
                "Kéo Trái: Tô | Ctrl+Kéo: Tẩy | F: Lan theo rãnh | [ / ]: Cỡ cọ | G/H: Nở/Thu | C: Xóa | Enter: TÁCH NGAY | Esc: Hủy"
            )
        else:
            text = (
                f"[Paint Separate: {len(self._painted):,} faces | Brush: {kc.paint_brush_mm:.0f}mm] "
                "LMB Drag: Paint | Ctrl+Drag: Erase | F: Groove Fill | [ / ]: Size | G/H: Grow/Shrink | C: Clear | Enter: SEPARATE | Esc: Cancel"
            )
        context.area.header_text_set(text)

    def _cleanup(self, context: bpy.types.Context) -> None:
        if self._handle_3d is not None:
            bpy.types.SpaceView3D.draw_handler_remove(self._handle_3d, "WINDOW")
            self._handle_3d = None
        if self._handle_2d is not None:
            bpy.types.SpaceView3D.draw_handler_remove(self._handle_2d, "WINDOW")
            self._handle_2d = None
        if self._graph is not None:
            self._graph.free()
            self._graph = None
        if context.area:
            context.area.header_text_set(None)
            context.area.tag_redraw()

    def invoke(self, context: bpy.types.Context, event: bpy.types.Event) -> set[str]:
        if context.area is None or context.area.type != "VIEW_3D":
            self.report({"WARNING"}, "Run inside a 3D Viewport.")
            return {"CANCELLED"}

        target = _resolve_cut_target(context)
        if target is None:
            self.report({"ERROR"}, tr("msg_select_mesh", context))
            return {"CANCELLED"}

        um.ensure_object_mode(context)
        um.apply_scale_preserving_location(context, target)

        self._target_name = target.name
        if context.window:
            context.window.cursor_set("WAIT")
        try:
            self._graph = eng.MeshSurfaceGraph(target)
        finally:
            if context.window:
                context.window.cursor_set("DEFAULT")

        self._painted = set()
        self._tri_coords = []
        self._seam_segs = []
        self._painting = False
        self._erasing = False
        _win, _rv3d, win_mxy = _get_view3d_window(context, event)
        self._mouse_xy = win_mxy if win_mxy is not None else (0, 0)
        self._last_paint_xy = None
        self._brush_px = 36.0
        self._last_rebuild = 0.0
        self._btn_split_rect = None
        self._btn_clean_rect = None
        self._btn_wrap_rect = None
        self._btn_clear_rect = None
        self._btn_cancel_rect = None

        clear_cut_guides()
        context.scene.kitcut.cut_target_name = target.name
        self._handle_3d = bpy.types.SpaceView3D.draw_handler_add(self._draw_3d, (), "WINDOW", "POST_VIEW")
        self._handle_2d = bpy.types.SpaceView3D.draw_handler_add(self._draw_2d, (), "WINDOW", "POST_PIXEL")
        context.window_manager.modal_handler_add(self)
        self._update_header(context)
        context.area.tag_redraw()
        return {"RUNNING_MODAL"}

    def _finish_separate(self, context: bpy.types.Context) -> set[str]:
        t0 = time.perf_counter()
        painted_copy = set(self._painted)
        target = bpy.data.objects.get(self._target_name)
        self._cleanup(context)

        if target is None or len(painted_copy) < 4:
            self.report({"WARNING"}, tr("msg_paint_empty", context))
            return {"CANCELLED"}

        scene = context.scene
        kc = scene.kitcut
        result = eng.split_mesh_by_face_selection(
            target, painted_copy, smooth_boundary=kc.cut_smooth_seam, snap_to_groove=kc.cut_groove_snap
        )
        elapsed = time.perf_counter() - t0

        if result.get("status") != "SPLIT":
            self.report({"ERROR"}, tr("msg_cut_failed", context))
            return {"CANCELLED"}

        base_name = target.name
        part_a = bpy.data.objects.new(f"{base_name}_Part", result["mesh_a"])
        part_b = bpy.data.objects.new(f"{base_name}_Body", result["mesh_b"])
        part_a.matrix_world = target.matrix_world.copy()
        part_b.matrix_world = target.matrix_world.copy()
        um.link_to_same_collection(part_a, target, scene)
        um.link_to_same_collection(part_b, target, scene)

        for mat in target.data.materials:
            part_a.data.materials.append(mat)
            part_b.data.materials.append(mat)

        cut_id, backup_name = _ensure_pristine_backup(scene, target)
        # Hide/remove working mesh since original pristine backup is safely stored!
        um.remove_object_and_data(target)

        cut_center = result["cut_center"]
        cut_normal = result["cut_normal"]
        cut_radius = result["cut_radius"]
        um.save_cut_metadata(part_a, cut_id, backup_name, cut_center, cut_normal, cut_radius, side="A")
        um.save_cut_metadata(part_b, cut_id, backup_name, cut_center, cut_normal, cut_radius, side="B")

        kc.part_a = part_a
        kc.part_b = part_b
        kc.is_exploded = False
        suggested_pin_mm = round(max(3.0, min(24.0, um.bu_to_mm(cut_radius * 0.50, scene))), 1)
        kc.pin_size_mm = suggested_pin_mm
        kc.pin_length_mm = suggested_pin_mm

        um.select_only(context, [part_a, part_b], active=part_a)
        context.view_layer.update()
        self.report({"INFO"}, tr("msg_cut_done", context, a=part_a.name, b=part_b.name, sec=elapsed))
        return {"FINISHED"}

    def modal(self, context: bpy.types.Context, event: bpy.types.Event) -> set[str]:
        self._erasing = bool(event.ctrl)

        if event.type in {"MIDDLEMOUSE", "WHEELUPMOUSE", "WHEELDOWNMOUSE", "TRACKPADPAN", "TRACKPADZOOM"}:
            if event.shift and event.type in {"WHEELUPMOUSE", "WHEELDOWNMOUSE"}:
                kc = context.scene.kitcut
                delta = 2.0 if event.type == "WHEELUPMOUSE" else -2.0
                kc.paint_brush_mm = max(2.0, min(80.0, kc.paint_brush_mm + delta))
                self._update_header(context)
                if context.area:
                    context.area.tag_redraw()
                return {"RUNNING_MODAL"}
            return {"PASS_THROUGH"}
        if event.alt and event.type in {"LEFTMOUSE", "RIGHTMOUSE", "MOUSEMOVE"}:
            return {"PASS_THROUGH"}

        if event.type in {"LEFT_BRACKET", "RIGHT_BRACKET"} and event.value == "PRESS":
            kc = context.scene.kitcut
            kc.paint_brush_mm = max(2.0, min(80.0, kc.paint_brush_mm + (-2.5 if event.type == "LEFT_BRACKET" else 2.5)))
            self._update_header(context)
            if context.area:
                context.area.tag_redraw()
            return {"RUNNING_MODAL"}

        if event.type == "F" and event.value == "PRESS":
            region, rv3d, _ = _get_view3d_window(context)
            if region is not None and rv3d is not None and self._graph is not None:
                orig = view3d_utils.region_2d_to_origin_3d(region, rv3d, self._mouse_xy)
                direction = view3d_utils.region_2d_to_vector_3d(region, rv3d, self._mouse_xy)
                hit = self._graph.raycast_world(orig, direction)
                if hit is not None:
                    hit_local, _no, fi = hit
                    if context.window:
                        context.window.cursor_set("WAIT")
                    try:
                        fill_faces = self._graph.grow_groove_region_faces(
                            fi, hit_local, search_radius_local=self._brush_radius_local(context) * 2.5, max_region_faces=18000
                        )
                    finally:
                        if context.window:
                            context.window.cursor_set("DEFAULT")
                    if event.ctrl:
                        self._painted.difference_update(fill_faces)
                    else:
                        self._painted.update(fill_faces)
                    self._rebuild_tri_preview()
                    self._update_header(context)
                    if context.area:
                        context.area.tag_redraw()
            return {"RUNNING_MODAL"}

        if event.type in {"G", "H"} and event.value == "PRESS" and self._graph is not None:
            self._painted = self._graph.expand_or_shrink_faces(self._painted, grow=(event.type == "G"))
            self._rebuild_tri_preview()
            self._update_header(context)
            if context.area:
                context.area.tag_redraw()
            return {"RUNNING_MODAL"}

        if event.type == "B" and event.value == "PRESS" and self._graph is not None and self._painted:
            self._painted = self._graph.clean_painted_holes(self._painted)
            self._rebuild_tri_preview()
            self._update_header(context)
            if context.area:
                context.area.tag_redraw()
            return {"RUNNING_MODAL"}

        if event.type == "X" and event.value == "PRESS":
            kc = context.scene.kitcut
            kc.paint_wrap_through = not kc.paint_wrap_through
            self._update_header(context)
            if context.area:
                context.area.tag_redraw()
            return {"RUNNING_MODAL"}

        if event.type == "C" and event.value == "PRESS":
            self._painted.clear()
            self._tri_coords = []
            self._seam_segs = []
            self._update_header(context)
            if context.area:
                context.area.tag_redraw()
            return {"RUNNING_MODAL"}

        if event.type == "MOUSEMOVE":
            region, rv3d, win_mxy = _get_view3d_window(context, event)
            if win_mxy is None:
                return {"RUNNING_MODAL"}
            prev_xy = self._last_paint_xy if self._last_paint_xy is not None else win_mxy
            self._mouse_xy = win_mxy
            if self._painting:
                if self._apply_brush_stroke(context, prev_xy, win_mxy, erase=event.ctrl):
                    self._update_header(context)
                self._last_paint_xy = win_mxy
            else:
                if region is not None and rv3d is not None and self._graph is not None:
                    orig = view3d_utils.region_2d_to_origin_3d(region, rv3d, self._mouse_xy)
                    direction = view3d_utils.region_2d_to_vector_3d(region, rv3d, self._mouse_xy)
                    hit = self._graph.raycast_world(orig, direction)
                    if hit is not None:
                        self._brush_px = self._estimate_brush_px(context, self._graph.to_world(hit[0]))
            if context.area:
                context.area.tag_redraw()
            return {"RUNNING_MODAL"}

        if event.type == "LEFTMOUSE" and event.value == "PRESS":
            _region, _rv3d, win_mxy = _get_view3d_window(context, event)
            if win_mxy is None:
                return {"PASS_THROUGH"}
            self._mouse_xy = win_mxy

            # Check clickable 3D Viewport HUD buttons FIRST!
            if _pt_in_rect(win_mxy[0], win_mxy[1], self._btn_split_rect):
                if len(self._painted) >= 4:
                    return self._finish_separate(context)
                return {"RUNNING_MODAL"}
            if _pt_in_rect(win_mxy[0], win_mxy[1], self._btn_clean_rect):
                if self._graph is not None and self._painted:
                    self._painted = self._graph.clean_painted_holes(self._painted)
                    self._rebuild_tri_preview()
                    self._update_header(context)
                    if context.area:
                        context.area.tag_redraw()
                return {"RUNNING_MODAL"}
            if _pt_in_rect(win_mxy[0], win_mxy[1], self._btn_wrap_rect):
                kc = context.scene.kitcut
                kc.paint_wrap_through = not kc.paint_wrap_through
                self._update_header(context)
                if context.area:
                    context.area.tag_redraw()
                return {"RUNNING_MODAL"}
            if _pt_in_rect(win_mxy[0], win_mxy[1], self._btn_clear_rect):
                self._painted.clear()
                self._tri_coords = []
                self._seam_segs = []
                self._update_header(context)
                if context.area:
                    context.area.tag_redraw()
                return {"RUNNING_MODAL"}
            if _pt_in_rect(win_mxy[0], win_mxy[1], self._btn_cancel_rect):
                self._cleanup(context)
                return {"CANCELLED"}

            if _is_mouse_over_ui_panel(context, event):
                return {"PASS_THROUGH"}

            self._painting = True
            self._last_paint_xy = win_mxy
            if self._apply_brush_at(context, self._mouse_xy, erase=event.ctrl, force_rebuild=True):
                self._update_header(context)
            if context.area:
                context.area.tag_redraw()
            return {"RUNNING_MODAL"}

        if event.type == "LEFTMOUSE" and event.value == "RELEASE":
            if self._painting:
                self._painting = False
                self._last_paint_xy = None
                self._rebuild_tri_preview()
                if context.area:
                    context.area.tag_redraw()
            return {"RUNNING_MODAL"}

        if event.type in {"RET", "NUMPAD_ENTER", "SPACE"} and event.value == "PRESS":
            return self._finish_separate(context)

        # ONLY Esc cancels (accidental Right-Click never destroys your painted selection!)
        if event.type == "ESC" and event.value == "PRESS":
            self._cleanup(context)
            return {"CANCELLED"}

        return {"RUNNING_MODAL"}


# ---------------------------------------------------------------------------
# Curve Polish Buttons: Hít Rãnh Lõm & Làm Mượt Tròn
# ---------------------------------------------------------------------------

class KITCUT_OT_snap_curve_groove(bpy.types.Operator):
    bl_idname = "kitcut.snap_curve_groove"
    bl_label = "Snap Curve to Groove"
    bl_description = "Pull the existing cut curve deeper into nearby concave grooves"
    bl_options = {"REGISTER", "UNDO"}

    @classmethod
    def poll(cls, context: bpy.types.Context) -> bool:
        return bpy.data.objects.get(um.CUT_CURVE_NAME) is not None and _resolve_cut_target(context) is not None

    def execute(self, context: bpy.types.Context) -> set[str]:
        curve_obj = bpy.data.objects.get(um.CUT_CURVE_NAME)
        target = _resolve_cut_target(context)
        if curve_obj is None or target is None:
            return {"CANCELLED"}

        ctrl_pts = _extract_ctrl_points(curve_obj)
        if len(ctrl_pts) < 3:
            return {"CANCELLED"}

        graph = eng.MeshSurfaceGraph(target)
        graph.ensure_concavity()
        rad_bu = um.mm_to_bu(context.scene.kitcut.cut_groove_radius_mm * 1.6, context.scene)
        sx = graph.world_matrix.to_scale().length / math.sqrt(3.0)
        rad_l = rad_bu / max(sx, 1e-5)

        snapped_verts: list[int] = []
        for p in ctrl_pts:
            _co, vi = graph.snap_point_to_groove(graph.to_local(p), rad_l, min_concavity=0.18)
            if not snapped_verts or snapped_verts[-1] != vi:
                snapped_verts.append(vi)

        if len(snapped_verts) >= 3:
            new_ctrl_w = [graph.to_world(graph.bm.verts[vi].co) for vi in snapped_verts]
            new_path_w = _build_full_path_world(graph, snapped_verts, closed=True, groove_strength=0.85)
            graph.free()
            _SCANNED_REGION_CACHE.clear()
            create_curve_object_from_points(
                context.scene, new_path_w, target_obj=target, ctrl_points_world=new_ctrl_w, cut_mode="SURFACE_CURVE"
            )
            self.report({"INFO"}, tr("msg_snap_done", context))
            return {"FINISHED"}

        graph.free()
        return {"CANCELLED"}


class KITCUT_OT_smooth_cut_curve(bpy.types.Operator):
    bl_idname = "kitcut.smooth_cut_curve"
    bl_label = "Smooth Cut Curve"
    bl_description = "Smooth the cut curve and project it cleanly back onto the mesh surface"
    bl_options = {"REGISTER", "UNDO"}

    @classmethod
    def poll(cls, context: bpy.types.Context) -> bool:
        return bpy.data.objects.get(um.CUT_CURVE_NAME) is not None and _resolve_cut_target(context) is not None

    def execute(self, context: bpy.types.Context) -> set[str]:
        curve_obj = bpy.data.objects.get(um.CUT_CURVE_NAME)
        target = _resolve_cut_target(context)
        if curve_obj is None or target is None:
            return {"CANCELLED"}

        pts = _extract_curve_world_points(curve_obj)
        if len(pts) < 4:
            return {"CANCELLED"}

        graph = eng.MeshSurfaceGraph(target)
        cur = [graph.to_local(p) for p in pts]
        n = len(cur)
        for _ in range(3):
            nxt = []
            for i in range(n):
                p_avg = cur[i] * 0.5 + (cur[(i - 1) % n] + cur[(i + 1) % n]) * 0.25
                loc, _no, _fi, _d = graph.bvh.find_nearest(p_avg)
                nxt.append(loc.copy() if loc is not None else p_avg)
            cur = nxt

        smooth_w = [graph.to_world(p) for p in cur]
        step_f = max(1.0, len(smooth_w) / 18.0)
        ctrl_w = [smooth_w[int(i * step_f) % len(smooth_w)] for i in range(min(18, len(smooth_w)))]
        graph.free()

        _SCANNED_REGION_CACHE.clear()
        create_curve_object_from_points(
            context.scene, smooth_w, target_obj=target, ctrl_points_world=ctrl_w, cut_mode="SURFACE_CURVE"
        )
        self.report({"INFO"}, tr("msg_smooth_done", context))
        return {"FINISHED"}


# ---------------------------------------------------------------------------
# Flat Cut Plane & Preview Surface
# ---------------------------------------------------------------------------

class KITCUT_OT_create_cut_plane(bpy.types.Operator):
    bl_idname = "kitcut.create_cut_plane"
    bl_label = "Create Flat Cut Plane"
    bl_description = "Spawn a flat preview cut plane to position with G / R / S (slices the entire cross-section at once)"
    bl_options = {"REGISTER", "UNDO"}

    @classmethod
    def poll(cls, context: bpy.types.Context) -> bool:
        obj = context.active_object
        return obj is not None and obj.type == "MESH" and not um.is_helper_or_backup(obj)

    def execute(self, context: bpy.types.Context) -> set[str]:
        target = context.active_object
        um.ensure_object_mode(context)
        um.apply_scale_preserving_location(context, target)
        clear_cut_guides()

        center, size = um.world_bbox_center_and_size(target)
        plane_size = max(size.x, size.y, size.z, 0.02) * 1.45

        bm = bmesh.new()
        bmesh.ops.create_grid(bm, x_segments=1, y_segments=1, size=plane_size * 0.5)
        mesh = bpy.data.meshes.new(um.CUT_PLANE_NAME)
        bm.to_mesh(mesh)
        bm.free()

        plane_obj = bpy.data.objects.new(um.CUT_PLANE_NAME, mesh)
        plane_obj.location = center
        plane_obj["kitcut_is_helper"] = True
        plane_obj["kitcut_is_cut_guide"] = True
        plane_obj["kitcut_target_name"] = target.name
        plane_obj.show_wire = True
        plane_obj.show_all_edges = True

        mat = um.get_or_create_preview_material("KitCut_CutPlaneMat", (0.05, 0.55, 1.0, 0.35))
        mesh.materials.append(mat)

        col = um.get_or_create_collection(context.scene, um.HELPER_COLLECTION_NAME, hide_viewport=False, hide_render=True)
        col.objects.link(plane_obj)

        context.scene.kitcut.cut_target_name = target.name
        um.select_only(context, [plane_obj], active=plane_obj)
        context.view_layer.update()
        return {"FINISHED"}


class KITCUT_OT_orient_cut_plane(bpy.types.Operator):
    bl_idname = "kitcut.orient_cut_plane"
    bl_label = "Orient Cut Plane"
    bl_options = {"REGISTER", "UNDO"}

    axis: EnumProperty(items=[("X", "X", ""), ("Y", "Y", ""), ("Z", "Z", "")], default="Z")

    @classmethod
    def poll(cls, context: bpy.types.Context) -> bool:
        return bpy.data.objects.get(um.CUT_PLANE_NAME) is not None

    def execute(self, context: bpy.types.Context) -> set[str]:
        plane = bpy.data.objects.get(um.CUT_PLANE_NAME)
        if plane is None:
            return {"CANCELLED"}
        if self.axis == "Z":
            plane.rotation_euler = (0.0, 0.0, 0.0)
        elif self.axis == "X":
            plane.rotation_euler = (0.0, math.pi * 0.5, 0.0)
        elif self.axis == "Y":
            plane.rotation_euler = (math.pi * 0.5, 0.0, 0.0)
        context.view_layer.update()
        return {"FINISHED"}


class KITCUT_OT_preview_cut_surface(bpy.types.Operator):
    bl_idname = "kitcut.preview_cut_surface"
    bl_label = "Preview Cut Surface"
    bl_description = "Generate a translucent preview cap inside the active cut curve"
    bl_options = {"REGISTER", "UNDO"}

    @classmethod
    def poll(cls, context: bpy.types.Context) -> bool:
        return bpy.data.objects.get(um.CUT_CURVE_NAME) is not None

    def execute(self, context: bpy.types.Context) -> set[str]:
        curve_obj = bpy.data.objects.get(um.CUT_CURVE_NAME)
        pts = _extract_curve_world_points(curve_obj) if curve_obj else []
        if len(pts) < 3:
            self.report({"WARNING"}, tr("msg_cut_need_guide", context))
            return {"CANCELLED"}

        old = bpy.data.objects.get(um.CUT_SURFACE_NAME)
        if old is not None:
            um.remove_object_and_data(old)

        bm = bmesh.new()
        verts = [bm.verts.new(p) for p in pts]
        edges = [bm.edges.new((verts[i], verts[(i + 1) % len(verts)])) for i in range(len(verts))]
        try:
            bmesh.ops.triangle_fill(bm, use_beauty=True, edges=edges)
        except Exception:
            bmesh.ops.contextual_create(bm, geom=edges)
        bmesh.ops.recalc_face_normals(bm, faces=bm.faces)

        mesh = bpy.data.meshes.new(um.CUT_SURFACE_NAME)
        bm.to_mesh(mesh)
        bm.free()

        surf = bpy.data.objects.new(um.CUT_SURFACE_NAME, mesh)
        surf["kitcut_is_helper"] = True
        surf["kitcut_is_cut_guide"] = True
        surf.show_wire = True
        surf.data.materials.append(um.get_or_create_preview_material("KitCut_CutPlaneMat", (0.05, 0.65, 1.0, 0.4)))
        col = um.get_or_create_collection(context.scene, um.HELPER_COLLECTION_NAME, hide_viewport=False, hide_render=True)
        col.objects.link(surf)
        return {"FINISHED"}


class KITCUT_OT_clear_cut_guides(bpy.types.Operator):
    bl_idname = "kitcut.clear_cut_guides"
    bl_label = "Clear Cut Guide"
    bl_options = {"REGISTER", "UNDO"}

    @classmethod
    def poll(cls, context: bpy.types.Context) -> bool:
        return has_active_cut_guide()

    def execute(self, context: bpy.types.Context) -> set[str]:
        clear_cut_guides()
        return {"FINISHED"}


# ---------------------------------------------------------------------------
# Shell-First ZERO-Boolean Split Execution (NEVER drops floating discs!)
# ---------------------------------------------------------------------------

def _ensure_pristine_backup(scene: bpy.types.Scene, target: bpy.types.Object) -> tuple[str, str]:
    """Ensure target has an untouched hidden backup before any pending slit modifies it."""
    existing_bname = target.get("kitcut_pending_backup_name")
    existing_cid = target.get("kitcut_pending_cut_id")
    if existing_bname and bpy.data.objects.get(existing_bname) is not None and existing_cid:
        return existing_cid, existing_bname

    backup_col = um.get_or_create_collection(
        scene, um.BACKUP_COLLECTION_NAME, hide_viewport=True, hide_render=True
    )
    cut_id = uuid.uuid4().hex[:8]
    backup_name = f"{target.name}_Backup_{cut_id}"
    backup_obj = um.duplicate_object(target, backup_name, scene, collection=backup_col)
    backup_obj["kitcut_is_backup"] = True
    backup_obj["kitcut_orig_name"] = target.name
    backup_obj["kitcut_cut_id"] = cut_id
    backup_obj.hide_viewport = True
    backup_obj.hide_render = True
    return cut_id, backup_name


class KITCUT_OT_execute_cut(bpy.types.Operator):
    bl_idname = "kitcut.execute_cut"
    bl_label = "Split Mesh Along Curve"
    bl_description = "Shell-first watertight BMesh split along the cut curve or plane (never drops floating caps!)"
    bl_options = {"REGISTER", "UNDO"}

    @classmethod
    def poll(cls, context: bpy.types.Context) -> bool:
        return has_active_cut_guide() and _resolve_cut_target(context) is not None

    def execute(self, context: bpy.types.Context) -> set[str]:
        t0 = time.perf_counter()
        scene = context.scene
        kc = scene.kitcut
        target = _resolve_cut_target(context)
        if target is None:
            self.report({"ERROR"}, tr("msg_select_mesh", context))
            return {"CANCELLED"}

        curve_obj = bpy.data.objects.get(um.CUT_CURVE_NAME)
        plane_obj = bpy.data.objects.get(um.CUT_PLANE_NAME)
        if curve_obj is None and plane_obj is None:
            self.report({"ERROR"}, tr("msg_cut_need_guide", context))
            return {"CANCELLED"}

        um.ensure_object_mode(context)
        context.view_layer.update()
        um.apply_scale_preserving_location(context, target)

        if curve_obj is not None:
            pts = _extract_curve_world_points(curve_obj)
            if len(pts) < 3:
                self.report({"ERROR"}, tr("msg_cut_need_guide", context))
                return {"CANCELLED"}

            if (
                curve_obj.get("kitcut_cut_mode") == "GROOVE_REGION"
                and target.name in _SCANNED_REGION_CACHE
                and len(_SCANNED_REGION_CACHE[target.name]) >= 4
            ):
                # Separate the EXACT orange-highlighted region directly (even across multiple bridges!)
                result = eng.split_mesh_by_face_selection(
                    target, _SCANNED_REGION_CACHE[target.name],
                    smooth_boundary=kc.cut_smooth_seam, snap_to_groove=kc.cut_groove_snap,
                )
            elif curve_obj.get("kitcut_cut_mode") == "PLANAR_LOOP" and curve_obj.get("kitcut_plane_co") is not None:
                p_co = Vector(curve_obj["kitcut_plane_co"])
                p_no = Vector(curve_obj["kitcut_plane_no"]).normalized()
                result = eng.split_mesh_planar_local(
                    target, p_co, p_no, seed_points_world=pts, local_only=True
                )
            else:
                result = eng.split_mesh_along_curve(
                    target, pts, groove_strength=0.0, smooth_seam=kc.cut_smooth_seam
                )
        else:
            mw = plane_obj.matrix_world
            p_co = mw.translation.copy()
            p_no = (mw.to_3x3() @ Vector((0.0, 0.0, 1.0))).normalized()
            result = eng.split_mesh_planar_local(
                target, p_co, p_no, seed_points_world=None, local_only=False
            )

        status = result.get("status", "FAILED")
        elapsed = time.perf_counter() - t0

        if status == "FAILED":
            self.report({"ERROR"}, tr("msg_cut_failed", context))
            return {"CANCELLED"}

        if status == "STILL_CONNECTED":
            # Save untouched backup before applying first pending slit so Restore Original ALWAYS works!
            cut_id, backup_name = _ensure_pristine_backup(scene, target)
            target["kitcut_pending_cut_id"] = cut_id
            target["kitcut_pending_backup_name"] = backup_name
            target["kitcut_cut_id"] = cut_id
            target["kitcut_backup_name"] = backup_name
            target["kitcut_pending_slits"] = int(result.get("pending_slits", 1))

            old_m = target.data
            new_m = result["mesh_updated"]
            for mat in old_m.materials:
                new_m.materials.append(mat)
            target.data = new_m
            if old_m.users == 0:
                bpy.data.meshes.remove(old_m)

            clear_cut_guides()
            um.select_only(context, [target], active=target)
            context.view_layer.update()
            self.report(
                {"WARNING"},
                tr("msg_cut_still_connected", context, sec=elapsed, count=target["kitcut_pending_slits"]),
            )
            return {"FINISHED"}

        # status == "SPLIT" -> Separate into watertight Part A & Part B!
        base_name = target.name
        part_a = bpy.data.objects.new(f"{base_name}_A", result["mesh_a"])
        part_b = bpy.data.objects.new(f"{base_name}_B", result["mesh_b"])
        part_a.matrix_world = target.matrix_world.copy()
        part_b.matrix_world = target.matrix_world.copy()
        um.link_to_same_collection(part_a, target, scene)
        um.link_to_same_collection(part_b, target, scene)

        for mat in target.data.materials:
            part_a.data.materials.append(mat)
            part_b.data.materials.append(mat)

        # If target already had a pristine backup from an earlier pending slit, keep THAT pristine backup!
        if target.get("kitcut_pending_backup_name") and bpy.data.objects.get(target["kitcut_pending_backup_name"]):
            cut_id = target["kitcut_pending_cut_id"]
            backup_name = target["kitcut_pending_backup_name"]
            um.remove_object_and_data(target)
        else:
            backup_col = um.get_or_create_collection(
                scene, um.BACKUP_COLLECTION_NAME, hide_viewport=True, hide_render=True
            )
            cut_id = uuid.uuid4().hex[:8]
            backup_name = f"{base_name}_Backup_{cut_id}"
            target.name = backup_name
            target["kitcut_is_backup"] = True
            target["kitcut_orig_name"] = base_name
            target["kitcut_cut_id"] = cut_id
            um.link_exclusively_to_collection(target, backup_col)
            target.hide_viewport = True
            target.hide_render = True

        cut_center = result["cut_center"]
        cut_normal = result["cut_normal"]
        cut_radius = result["cut_radius"]
        um.save_cut_metadata(part_a, cut_id, backup_name, cut_center, cut_normal, cut_radius, side="A")
        um.save_cut_metadata(part_b, cut_id, backup_name, cut_center, cut_normal, cut_radius, side="B")

        kc.part_a = part_a
        kc.part_b = part_b
        kc.is_exploded = False
        suggested_pin_mm = round(max(3.0, min(30.0, um.bu_to_mm(cut_radius * 0.55, scene))), 1)
        kc.pin_size_mm = suggested_pin_mm
        kc.pin_length_mm = suggested_pin_mm

        clear_cut_guides()
        um.select_only(context, [part_a, part_b], active=part_a)
        context.view_layer.update()

        self.report({"INFO"}, tr("msg_cut_done", context, a=part_a.name, b=part_b.name, sec=elapsed))
        return {"FINISHED"}


# ---------------------------------------------------------------------------
# Weld Back & Restore Original Operators
# ---------------------------------------------------------------------------

class KITCUT_OT_restore_original(bpy.types.Operator):
    bl_idname = "kitcut.restore_original"
    bl_label = "Restore Original"
    bl_description = "Undo a split (or pending slits) by restoring the untouched original mesh from KitCut_Backups"
    bl_options = {"REGISTER", "UNDO"}

    @classmethod
    def poll(cls, context: bpy.types.Context) -> bool:
        obj = context.active_object
        return obj is not None and bool(obj.get("kitcut_backup_name"))

    def execute(self, context: bpy.types.Context) -> set[str]:
        obj = context.active_object
        backup_name = obj.get("kitcut_backup_name")
        cut_id = obj.get("kitcut_cut_id")
        backup = bpy.data.objects.get(backup_name) if backup_name else None
        if backup is None:
            self.report({"WARNING"}, tr("msg_no_backup", context))
            return {"CANCELLED"}

        scene = context.scene
        orig_name = backup.get("kitcut_orig_name", backup_name)
        for col in list(backup.users_collection):
            col.objects.unlink(backup)
        um.link_to_same_collection(backup, obj, scene)
        backup.hide_viewport = False
        backup.hide_render = False
        backup.hide_set(False)
        for k in ("kitcut_is_backup", "kitcut_pending_slits", "kitcut_pending_backup_name", "kitcut_pending_cut_id"):
            if k in backup:
                del backup[k]

        if cut_id:
            for o in list(bpy.data.objects):
                if o is not backup and o.get("kitcut_cut_id") == cut_id:
                    um.remove_object_and_data(o)

        backup.name = orig_name
        kc = scene.kitcut
        if kc.part_a is None or kc.part_a.name not in bpy.data.objects:
            kc.part_a = None
        if kc.part_b is None or kc.part_b.name not in bpy.data.objects:
            kc.part_b = None
        kc.is_exploded = False

        um.select_only(context, [backup], active=backup)
        context.view_layer.update()
        self.report({"INFO"}, tr("msg_restore_done", context, name=backup.name))
        return {"FINISHED"}


class KITCUT_OT_weld_pieces(bpy.types.Operator):
    bl_idname = "kitcut.weld_pieces"
    bl_label = "Weld 2 Pieces"
    bl_description = "Fast watertight weld of 2 selected pieces (or Part A & Part B) back into one solid"
    bl_options = {"REGISTER", "UNDO"}

    @classmethod
    def poll(cls, context: bpy.types.Context) -> bool:
        sel = [o for o in context.selected_objects if o.type == "MESH" and not um.is_helper_or_backup(o)]
        if len(sel) >= 2:
            return True
        kc = context.scene.kitcut
        return kc.part_a is not None and kc.part_b is not None and kc.part_a != kc.part_b

    def execute(self, context: bpy.types.Context) -> set[str]:
        kc = context.scene.kitcut
        sel = [o for o in context.selected_objects if o.type == "MESH" and not um.is_helper_or_backup(o)]
        if len(sel) >= 2:
            obj_a, obj_b = sel[0], sel[1]
        else:
            obj_a, obj_b = kc.part_a, kc.part_b

        if obj_a is None or obj_b is None or obj_a == obj_b:
            self.report({"ERROR"}, tr("msg_joint_need_parts", context))
            return {"CANCELLED"}

        from . import ops_joints
        ops_joints.close_exploded_preview(context.scene)

        um.apply_scale_preserving_location(context, obj_a)
        um.apply_scale_preserving_location(context, obj_b)

        _center, normal, _r = um.get_joint_frame_from_parts(obj_a, obj_b)
        nudge = normal * um.mm_to_bu(0.05, context.scene)
        prev_loc = obj_b.location.copy()
        obj_b.location += nudge
        context.view_layer.update()

        ok = um.apply_boolean(context, obj_a, obj_b, operation="UNION")
        obj_b.location = prev_loc
        context.view_layer.update()

        if not ok:
            self.report({"ERROR"}, "Weld Boolean union failed.")
            return {"CANCELLED"}

        um.remove_object_and_data(obj_b)
        if kc.part_b is None or kc.part_b.name not in bpy.data.objects:
            kc.part_b = None
        um.select_only(context, [obj_a], active=obj_a)
        self.report({"INFO"}, tr("msg_weld_done", context, name=obj_a.name))
        return {"FINISHED"}


CLASSES = (
    KITCUT_OT_draw_cut_points,
    KITCUT_OT_loop_wrap,
    KITCUT_OT_groove_scan,
    KITCUT_OT_paint_separate_part,
    KITCUT_OT_snap_curve_groove,
    KITCUT_OT_smooth_cut_curve,
    KITCUT_OT_create_cut_plane,
    KITCUT_OT_orient_cut_plane,
    KITCUT_OT_preview_cut_surface,
    KITCUT_OT_clear_cut_guides,
    KITCUT_OT_execute_cut,
    KITCUT_OT_restore_original,
    KITCUT_OT_weld_pieces,
)


def register() -> None:
    for cls in CLASSES:
        bpy.utils.register_class(cls)


def unregister() -> None:
    for cls in reversed(CLASSES):
        bpy.utils.unregister_class(cls)
