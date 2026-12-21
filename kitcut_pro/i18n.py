# SPDX-License-Identifier: GPL-3.0-or-later
"""Bilingual localization dictionary (Vietnamese / English) for KitCut Pro v2.0."""

from __future__ import annotations

import bpy

STRINGS: dict[str, tuple[str, str]] = {
    # (Vietnamese, English)
    "panel_title": ("KitCut Pro v2.4", "KitCut Pro v2.4"),

    # Header / Model Prep
    "open_model": ("MỞ FILE MODEL", "OPEN 3D MODEL"),
    "dim_height": ("Cao (cm)", "Height (cm)"),
    "dim_width": ("Ngang (cm)", "Width (cm)"),
    "dim_depth": ("Sâu (cm)", "Depth (cm)"),
    "dim_sync": ("Đồng Bộ (đổi 1 là đổi cả 3)", "Uniform Lock (scale all 3)"),
    "dim_cut_warn": (
        "Đã cắt: đổi cỡ sẽ đổi cả khe hở khớp",
        "Already cut: resizing also scales joint clearance",
    ),
    "move_model": ("Di Chuyển", "Move"),
    "place_on_floor": ("Đặt Sàn Z=0", "Floor Z=0"),
    "no_mesh_selected": ("Chưa chọn mô hình lưới", "No mesh object selected"),
    "mesh_faces_light": ("Lưới: {count} mặt (Chuẩn)", "Mesh: {count} faces (Good)"),
    "mesh_faces_medium": ("Lưới: {count} mặt (Trung bình)", "Mesh: {count} faces (Medium)"),
    "mesh_faces_heavy": ("Lưới: {count} mặt (Rất nặng - nên giảm)", "Mesh: {count} faces (Heavy - decimate)"),
    "decimate_ratio": ("Giảm", "Reduce"),
    "decimate_btn": ("Giảm Lưới", "Decimate"),
    "clean_mesh_btn": ("Làm Sạch Lưới", "Clean Mesh"),

    # Main Tabs
    "tab_cut": ("1. Cắt Tách", "1. Cut"),
    "tab_joint": ("2. Tạo Khớp", "2. Joints"),
    "tab_region": ("3. Cắt Vùng", "3. Region"),
    "tab_export": ("4. Xuất File", "4. Export"),

    # Tab 1: Cut & Split (matching KitCut 2-step workflow)
    "cut_step_a": ("Bước A: Tạo Đường Cắt", "Step A: Create Cut Curve"),
    "cut_draw_points": ("Chấm Điểm", "Draw Points"),
    "cut_loop_wrap": ("Rê Quấn Vòng", "Loop Wrap"),
    "cut_groove_scan": ("Quét / Chọn Rãnh", "Scan / Pick Groove"),
    "cut_paint_separate": ("Tô Chọn Tách Phần", "Paint Separate Part"),
    "cut_paint_hint": ("(Tách đinh ba, vũ khí, áo choàng...)", "(Isolate trident, weapon, cape...)"),
    "cut_brush_mm": ("Cỡ Cọ (mm)", "Brush (mm)"),
    "cut_edit_curve": ("Chỉnh / Chấm Tiếp Điểm", "Edit / Add Points"),
    "cut_groove_snap": ("Hít Rãnh", "Groove Snap"),
    "cut_groove_radius": ("Tầm Hút Rãnh (mm)", "Groove Range (mm)"),
    "cut_snap_groove_btn": ("Hít Rãnh Lõm", "Snap to Groove"),
    "cut_smooth_curve_btn": ("Làm Mượt Tròn", "Smooth Loop"),
    "cut_create_plane": ("Mặt Cắt Phẳng", "Flat Cut Plane"),
    "cut_plane_axis": ("Xoay nhanh:", "Quick axis:"),
    "cut_step_b": ("Bước B: Cắt Tách", "Step B: Split Mesh"),
    "cut_preview_surface": ("Xem Trước Mặt Cắt", "Preview Cut Face"),
    "cut_clear_guides": ("Xóa Đường Cắt", "Clear Cut Curve"),
    "cut_execute": ("TÁCH KHỐI THEO CURVE", "SPLIT MESH ALONG CURVE"),
    "cut_weld_back": ("Hàn Lại 2 Mảnh", "Weld 2 Pieces"),
    "cut_restore_orig": ("Về Như Cũ", "Restore Original"),
    "cut_scan_size": ("Cỡ quét rãnh:", "Scan size:"),
    "scan_small": ("Nhỏ", "Small"),
    "scan_medium": ("Vừa", "Medium"),
    "scan_large": ("Lớn", "Large"),
    "cut_pending_slit_warn": (
        "Đang có {n} rãnh đã rạch — mẫu còn dính chỗ khác, hãy cắt tiếp chỗ nối!",
        "{n} pending slit(s) — still connected elsewhere, cut remaining bridge!",
    ),
    "cut_status_ready": ("Đường cắt đã sẵn sàng — bấm Tách Khối", "Cut curve ready — click Split Mesh"),
    "cut_status_none": ("Chọn model rồi bấm Chấm Điểm, Rê Vòng hoặc Chọn Rãnh", "Select mesh, then use Points, Loop Wrap or Groove Scan"),
    "cut_preserve_seam": ("Làm mượt viền cắt (khớp khít 2 mảnh)", "Smooth cut seam (matched on both halves)"),

    # Tab 2: Joints
    "joint_parts_box": ("2 Phần Cần Ghép Khớp", "2 Parts to Join"),
    "joint_part_a": ("Phần A (chốt)", "Part A (Pin)"),
    "joint_part_b": ("Phần B (lỗ)", "Part B (Socket)"),
    "joint_swap": ("Đảo A ↔ B", "Swap A ↔ B"),
    "joint_pick_selected": ("Lấy 2 Vật Chọn", "Use 2 Selected"),
    "joint_explode_dist": ("Tách (mm)", "Split (mm)"),
    "joint_explode_toggle": ("Tách / Đóng", "Split / Close"),
    "joint_mode_pin": ("Mộng Chốt", "Pin & Socket"),
    "joint_mode_socket": ("Hốc Lõm", "Recessed"),
    "joint_mode_magnet": ("Nam Châm (P2)", "Magnet (P2)"),
    "joint_autofit_btn": ("Tự Căn An Toàn (Auto-Fit)", "Auto-Fit Safe Pin"),
    "joint_auto_safe": ("Tự chống phạm vỏ khi đúc (nghiêng theo trục tay/chân)", "Auto anti-breakthrough on cast (tilt along limb)"),
    "joint_replace_existing": ("Tự xóa chốt cũ khi đúc lại (tránh hở rãnh)", "Auto-replace old joint on re-cast"),
    "joint_undo_btn": ("Hoàn Tác Khớp (Mặt Sạch)", "Undo Joint (Clean Cut)"),
    "joint_breakthrough_alert": (
        "CẢNH BÁO: Lỗ âm cắt phạm ra ngoài vỏ! Bấm Tự Căn An Toàn hoặc giảm cỡ/xoay chốt.",
        "WARNING: Socket breaks through outer wall! Click Auto-Fit or shrink/rotate pin.",
    ),
    "recess_tip": ("Phù hợp: Chân đinh ba, bàn tay, tai, sừng, phụ kiện (giấu viền)", "Best for: Trident base, hands, ears, horns, small parts"),
    "recess_scale": ("Tỉ Lệ Cỡ Hốc (%)", "Socket Scale (%)"),
    "recess_depth": ("Sâu Hốc Lõm (mm)", "Depth (mm)"),
    "recess_clearance": ("Dung Sai Hốc (mm)", "Clearance (mm)"),
    "recess_preview_btn": ("Xem Trước Hốc Lõm", "Preview Recessed"),
    "recess_cast_btn": ("TẠO HỐC LÕM GIẤU VIỀN", "CAST RECESSED SOCKET"),
    "joint_pin_style": ("Kiểu Chốt", "Pin Style"),
    "pin_cylinder": ("Trụ Vát (Tròn)", "Tapered Cylinder"),
    "pin_square": ("Vuông Chống Xoay", "Anti-Spin Square"),
    "pin_hex": ("Lục Giác (Hex)", "Hexagonal Key"),
    "pin_dovetail": ("Hình Thang / Đuôi Én", "Trapezoid / Keyed"),
    "joint_pin_size": ("Cỡ Chốt (mm)", "Pin Width (mm)"),
    "joint_pin_length": ("Dài Chốt (mm)", "Pin Length (mm)"),
    "joint_pin_taper": ("Vát Đầu (%)", "Tip Taper (%)"),
    "joint_clearance": ("Dung Sai Chốt (mm)", "Clearance (mm)"),
    "joint_pin_count": ("Số Chốt", "Pin Count"),
    "joint_pin_spacing": ("Khoảng Cách (mm)", "Spacing (mm)"),
    "joint_preview_btn": ("Xem Trước Chốt (Chỉnh Trực Tiếp)", "Preview Pin (Direct Edit)"),
    "joint_cast_btn": ("ĐÚC MỘNG ÂM - DƯƠNG", "CAST MALE - FEMALE JOINT"),
    "joint_tip_tolerance": (
        "Mẹo: In thử 1 khớp. Chặt thì tăng Dung Sai (0.25 → 0.30 mm)",
        "Tip: Test-print one joint. If tight, increase Clearance (0.25 → 0.30 mm)",
    ),
    "joint_p2_notice": (
        "Chế độ này sẽ được bổ sung ở Phase 2.",
        "This joint mode will be implemented in Phase 2.",
    ),

    # Tab 3: Region Cut (Phase 2)
    "region_p2_title": ("Cắt Vùng Bề Mặt (Phase 2)", "Surface Region Cut (Phase 2)"),
    "region_p2_desc1": ("Chuyên tách mắt, chân mày, chữ, số, hoa văn trên bề mặt.", "Cut eyes, eyebrows, text, numbers, and surface decals."),
    "region_p2_desc2": ("Hỗ trợ vẽ đa dây, hít rãnh (R), dò cạnh (T), chế độ Lõi rỗng ruột.", "Will include multi-curve draw, groove snap (R), edge trace (T), core mode."),

    # Tab 4: Batch Export
    "export_scan_btn": ("Quét Mảnh", "Scan Parts"),
    "export_check_btn": ("Kiểm Tra Lưới", "Check Meshes"),
    "export_select_all": ("Tất Cả", "All"),
    "export_select_none": ("Bỏ Chọn", "None"),
    "export_folder": ("Thư Mục Lưu", "Output Folder"),
    "export_unit_scale": ("Đơn Vị STL", "STL Units"),
    "export_unit_mm": ("mm (In 3D)", "mm (3D Print)"),
    "export_unit_cm": ("cm", "cm"),
    "export_unit_bu": ("1:1 Blender", "1:1 Blender"),
    "export_drop_floor": ("Đưa đáy mảnh về Z=0 khi xuất", "Drop each part to Z=0 on export"),
    "export_repair_btn": ("Vá Lưới Nhanh", "Quick Repair Mesh"),
    "export_all_btn": ("XUẤT TẤT CẢ PHẦN RA STL", "EXPORT ALL PARTS TO STL"),
    "export_status_unchecked": ("Chưa kiểm tra (bấm 'Kiểm Tra Lưới')", "Not checked yet (click 'Check Meshes')"),
    "export_status_ok": ("Kín nước (OK)", "Watertight (OK)"),
    "export_status_nonmanifold": ("Cảnh báo: {n} cạnh hở/non-manifold!", "Warning: {n} non-manifold edges!"),
    "export_status_size_warn": ("Cảnh báo kích thước lạ ({h:.1f} cm)", "Unusual size warning ({h:.1f} cm)"),
    "export_no_parts": ("Chưa có mảnh nào — bấm 'Quét Mảnh'", "No parts listed — click 'Scan Parts'"),

    # Reports & Messages
    "msg_select_mesh": ("Vui lòng chọn một đối tượng Mesh trước.", "Please select a Mesh object first."),
    "msg_import_ok": ("Đã nhập {n} đối tượng từ {name}.", "Imported {n} object(s) from {name}."),
    "msg_import_unsupported": ("Định dạng không hỗ trợ: {ext}", "Unsupported file format: {ext}"),
    "msg_decimate_done": ("Giảm lưới xong: {before:,} → {after:,} mặt ({sec:.2f}s).", "Decimated: {before:,} → {after:,} faces ({sec:.2f}s)."),
    "msg_clean_done": ("Làm sạch lưới xong ({verts} đỉnh đã gộp).", "Mesh cleaned ({verts} duplicate verts merged)."),
    "msg_cut_done": ("Đã tách thành '{a}' và '{b}' ({sec:.2f}s). Bản gốc được lưu ẩn.", "Split into '{a}' and '{b}' ({sec:.2f}s). Original backed up."),
    "msg_cut_still_connected": (
        "Đã rạch xong đường #{count} ({sec:.2f}s), nhưng mô hình vẫn còn dính ở vị trí nối khác (vd: tay cầm vũ khí / chân khác) — hãy cắt tiếp chỗ dính để tách rời!",
        "Slit #{count} cut ({sec:.2f}s), but mesh is still connected by another bridge (e.g. weapon/limb) — cut remaining bridge to separate!",
    ),
    "msg_cut_need_guide": ("Chưa có đường cắt. Hãy dùng Chấm Điểm, Rê Quấn Vòng hoặc Chọn Rãnh trước.", "No cut curve found. Use Draw Points, Loop Wrap, or Groove Scan first."),
    "msg_cut_failed": ("Không thể tách khối theo đường cắt này — thử chỉnh lại đường cắt hoặc làm mượt.", "Could not split along this curve — try adjusting or smoothing the loop."),
    "msg_snap_done": ("Đã hít đường cắt vào rãnh lõm.", "Snapped cut curve into concave groove."),
    "msg_smooth_done": ("Đã làm mượt đường cắt trên bề mặt.", "Smoothed cut curve on surface."),
    "msg_weld_done": ("Đã hàn lại thành '{name}'.", "Welded back into '{name}'."),
    "msg_restore_done": ("Đã khôi phục bản gốc '{name}'.", "Restored original backup '{name}'."),
    "msg_no_backup": ("Không tìm thấy bản gốc cho mảnh đang chọn.", "No backup found for the selected piece."),
    "msg_joint_need_parts": ("Vui lòng chọn đủ Phần A và Phần B (2 vật khác nhau).", "Please assign both Part A and Part B (two distinct meshes)."),
    "msg_joint_cast_done": ("Đã đúc chốt âm - dương ({count} chốt, dung sai {tol:.2f} mm, {sec:.2f}s).", "Cast male-female joint ({count} pin(s), clearance {tol:.2f} mm, {sec:.2f}s)."),
    "msg_joint_autocast_done": (
        "Đã tự căn chống phạm vỏ (nghiêng {angle:.0f}°, cỡ {size:.1f}×{length:.1f} mm, dung sai {tol:.2f} mm, {sec:.2f}s).",
        "Auto-safe cast (tilted {angle:.0f} deg, {size:.1f}x{length:.1f} mm, clearance {tol:.2f} mm, {sec:.2f}s).",
    ),
    "msg_joint_preview_ok": ("Đã tạo Xem Trước (Chốt Xanh + Lỗ Xanh Dương). Dùng G/R/S chỉnh trực tiếp rồi bấm Đúc.", "Preview created (Green Pin + Cyan Socket). Use G/R/S to adjust, then Cast."),
    "msg_joint_breakthrough_warn": ("Lỗ âm đang bị cắt phạm vỏ (hiển thị màu ĐỎ)! Hãy bấm Tự Căn An Toàn hoặc giảm cỡ/xoay chốt.", "Socket pokes through wall (shown RED)! Click Auto-Fit Safe Pin or shrink/rotate."),
    "msg_autofit_ok": ("Đã tự căn góc nghiêng {angle:.0f}° & cỡ an toàn: {size:.1f}×{length:.1f} mm (cách vỏ >= 1.8 mm).", "Auto-Fit safe pin (tilt {angle:.0f} deg): {size:.1f}x{length:.1f} mm (wall >= 1.8 mm)."),
    "msg_autofit_tight": ("Vùng cắt khá mỏng — đã thu về {size:.1f}×{length:.1f} mm. Nên dùng Hốc Lõm hoặc xoay tay.", "Thin region — shrunk to {size:.1f}x{length:.1f} mm. Consider Recessed Socket or manual tilt."),
    "msg_joint_undone": ("Đã hoàn tác khớp về mặt cắt sạch ban đầu.", "Restored both parts to clean pre-joint cut faces."),
    "msg_recess_cast_done": ("Đã tạo Hốc Lõm Giấu Viền (sâu {depth:.1f} mm, dung sai {tol:.2f} mm, {sec:.2f}s).", "Cast Recessed Socket (depth {depth:.1f} mm, clearance {tol:.2f} mm, {sec:.2f}s)."),
    "msg_paint_empty": ("Chưa tô chọn mặt nào — hãy kéo chuột trái tô lên bộ phận cần tách rồi bấm TÁCH NGAY / Enter.", "No faces painted — drag LMB over the part, then click SEPARATE / Enter."),
    "msg_groove_locked": ("Đã khóa vùng chọn ({n:,} mặt). Bấm 'TÁCH KHỐI THEO CURVE' để tách ngay!", "Region locked ({n:,} faces). Click 'SPLIT MESH ALONG CURVE' to separate!"),
    "msg_export_done": ("Đã xuất {count} file STL vào {folder}.", "Exported {count} STL file(s) to {folder}."),
    "msg_export_warn": ("Đã xuất {count} file STL ({warns} mảnh có cảnh báo lưới/kích thước — kiểm tra trong Slicer).", "Exported {count} STL(s) ({warns} part(s) have mesh/size warnings — verify in slicer)."),
    "msg_export_no_folder": ("Vui lòng chọn thư mục xuất file.", "Please choose an output folder."),
    "msg_export_none_checked": ("Không có phần nào được tích chọn để xuất.", "No parts are checked for export."),
}


def get_lang(context: bpy.types.Context | None = None) -> str:
    ctx = context or bpy.context
    scene = getattr(ctx, "scene", None)
    if scene is not None and hasattr(scene, "kitcut"):
        return scene.kitcut.language
    return "VI"


def tr(key: str, context: bpy.types.Context | None = None, **kwargs) -> str:
    pair = STRINGS.get(key)
    if pair is None:
        return key
    lang = get_lang(context)
    text = pair[0] if lang == "VI" else pair[1]
    if kwargs:
        try:
            return text.format(**kwargs)
        except Exception:
            return text
    return text
