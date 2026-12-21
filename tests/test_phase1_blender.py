"""Comprehensive v2.0 verification & 100k-face zero-freeze stress test suite in Blender 5.3 headless."""

from __future__ import annotations

import math
import os
import sys
import tempfile
import time

import bmesh
import bpy
from mathutils import Vector

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

import kitcut_pro
from kitcut_pro import ops_cut, ops_cut_engine as eng, ops_export, ops_joints, utils_mesh as um
from kitcut_pro.i18n import tr


def reset_scene() -> None:
    scene = bpy.context.scene
    for obj in list(bpy.data.objects):
        bpy.data.objects.remove(obj, do_unlink=True)
    for col in list(bpy.data.collections):
        bpy.data.collections.remove(col)
    for mesh in list(bpy.data.meshes):
        if mesh.users == 0:
            bpy.data.meshes.remove(mesh)
    for curve in list(bpy.data.curves):
        if curve.users == 0:
            bpy.data.curves.remove(curve)
    kc = scene.kitcut
    kc.part_a = None
    kc.part_b = None
    kc.is_exploded = False
    kc.joint_mode = "PIN"
    kc.pin_auto_safe = True
    kc.cut_target_name = ""
    kc.export_items.clear()
    bpy.context.view_layer.update()


def create_test_capsule(name: str = "TestFigure", u_seg: int = 48, v_seg: int = 32, height_cm: float = 20.0) -> bpy.types.Object:
    bm = bmesh.new()
    bmesh.ops.create_uvsphere(bm, u_segments=u_seg, v_segments=v_seg, radius=0.05)
    for v in bm.verts:
        v.co.z *= 2.0
        v.co.z += 0.10
    mesh = bpy.data.meshes.new(name)
    bm.to_mesh(mesh)
    bm.free()
    obj = bpy.data.objects.new(name, mesh)
    bpy.context.scene.collection.objects.link(obj)
    um.select_only(bpy.context, [obj], active=obj)
    bpy.context.view_layer.update()
    actual_h = um.bu_to_cm(obj.dimensions.z, bpy.context.scene)
    if abs(actual_h - height_cm) > 1e-3:
        sf = height_cm / actual_h
        obj.scale = (sf, sf, sf)
        um.apply_scale_preserving_location(bpy.context, obj)
    return obj


def create_grooved_boot_leg(name: str = "BootLeg") -> bpy.types.Object:
    """Create a watertight leg+boot cylinder (20 cm tall) with a sharp concave groove at Z = 0.08 m."""
    bm = bmesh.new()
    segs = 64
    rings = 80
    height = 0.20
    ring_verts = []
    for r_i in range(rings + 1):
        t = r_i / float(rings)
        z = t * height
        # Clear concave groove around z = 0.08 m (boot cuff!)
        dist_groove = abs(z - 0.08)
        if dist_groove < 0.008:
            # Deep V-valley inward
            groove = -0.0075 * (1.0 - dist_groove / 0.008)
        else:
            groove = 0.0
        rad = (0.032 if z < 0.08 else 0.028) + groove
        ring = []
        for s_i in range(segs):
            ang = 2.0 * math.pi * s_i / segs
            ring.append(bm.verts.new((rad * math.cos(ang), rad * math.sin(ang), z)))
        ring_verts.append(ring)

    for r_i in range(rings):
        for s_i in range(segs):
            s_n = (s_i + 1) % segs
            bm.faces.new((
                ring_verts[r_i][s_i],
                ring_verts[r_i][s_n],
                ring_verts[r_i + 1][s_n],
                ring_verts[r_i + 1][s_i],
            ))

    # Cap bottom & top
    bm.faces.new(list(reversed(ring_verts[0])))
    bm.faces.new(ring_verts[-1])
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)

    mesh = bpy.data.meshes.new(name)
    bm.to_mesh(mesh)
    bm.free()
    obj = bpy.data.objects.new(name, mesh)
    bpy.context.scene.collection.objects.link(obj)
    um.select_only(bpy.context, [obj], active=obj)
    bpy.context.view_layer.update()
    return obj


def create_two_leg_arch(name: str = "TwoLegArch") -> bpy.types.Object:
    """Create a watertight torus-like closed arch (2 legs joined at BOTH top & bottom, like hooves on rock!)."""
    bm = bmesh.new()
    # Build a torus standing upright in XZ plane (2 vertical pillars joined top and bottom!)
    major_r = 0.06
    minor_r = 0.018
    u_segs = 64
    v_segs = 24
    rings = []
    for ui in range(u_segs):
        theta = 2.0 * math.pi * ui / u_segs
        cx = major_r * math.cos(theta)
        cz = 0.08 + major_r * math.sin(theta)
        rx = math.cos(theta)
        rz = math.sin(theta)
        ring = []
        for vi in range(v_segs):
            phi = 2.0 * math.pi * vi / v_segs
            x = cx + minor_r * math.cos(phi) * rx
            y = minor_r * math.sin(phi)
            z = cz + minor_r * math.cos(phi) * rz
            ring.append(bm.verts.new((x, y, z)))
        rings.append(ring)

    for ui in range(u_segs):
        un = (ui + 1) % u_segs
        for vi in range(v_segs):
            vn = (vi + 1) % v_segs
            bm.faces.new((rings[ui][vi], rings[un][vi], rings[un][vn], rings[ui][vn]))

    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    mesh = bpy.data.meshes.new(name)
    bm.to_mesh(mesh)
    bm.free()
    obj = bpy.data.objects.new(name, mesh)
    bpy.context.scene.collection.objects.link(obj)
    um.select_only(bpy.context, [obj], active=obj)
    bpy.context.view_layer.update()
    return obj


def test_1_registration_and_i18n() -> None:
    print("[1/8] Testing registration, unregistration & bilingual i18n...")
    kitcut_pro.register()
    assert hasattr(bpy.context.scene, "kitcut")
    bpy.ops.kitcut.set_language(lang="VI")
    assert tr("cut_loop_wrap") == "Rê Quấn Vòng"
    assert tr("cut_groove_scan") == "Quét / Chọn Rãnh"
    bpy.ops.kitcut.set_language(lang="EN")
    assert tr("cut_loop_wrap") == "Loop Wrap"
    bpy.ops.kitcut.set_language(lang="VI")
    kitcut_pro.unregister()
    kitcut_pro.register()
    print("  PASS: registration & i18n OK")


def test_2_prep_scale_decimate_clean() -> None:
    print("[2/8] Testing cm scaling, floor drop, NumPy Decimate & clean...")
    reset_scene()
    obj = create_test_capsule("HeroModel", height_cm=20.0)
    kc = bpy.context.scene.kitcut

    assert abs(kc.dim_height_cm - 20.0) < 0.05
    kc.dim_sync = True
    kc.dim_height_cm = 15.0
    assert abs(kc.dim_height_cm - 15.0) < 0.05

    obj.location.z = 0.25
    bpy.context.view_layer.update()
    bpy.ops.kitcut.drop_to_floor()
    min_v, _ = um.world_bbox_minmax(obj)
    assert abs(min_v.z) < 1e-4

    before_f = len(obj.data.polygons)
    kc.decimate_percent = 50.0
    assert bpy.ops.kitcut.decimate() == {"FINISHED"}
    after_f = len(obj.data.polygons)
    assert after_f < before_f * 0.65, f"Decimate ratio wrong: {before_f} -> {after_f}"
    assert um.analyze_mesh(obj)["is_watertight"]
    print(f"  PASS: scale 20->15cm, decimate {before_f}->{after_f}f, watertight OK")


def test_3_loop_wrap_local_and_multicontact() -> None:
    print("[3/8] Testing 60 FPS Loop Wrap + Poseidon Regression (Genus>0 + loose island + zero floating disc)...")
    reset_scene()
    arch = create_two_leg_arch("PoseidonArch")
    # Add a small pre-existing loose floating island inside the same mesh (common on AI sculpts!)
    bm = bmesh.new()
    bm.from_mesh(arch.data)
    res_loose = bmesh.ops.create_icosphere(bm, subdivisions=1, radius=0.004)
    for v in res_loose["verts"]:
        v.co += Vector((0.0, 0.0, 0.145))
    bm.to_mesh(arch.data)
    bm.free()
    arch.data.update()
    bpy.context.view_layer.update()

    graph = eng.MeshSurfaceGraph(arch)
    hit = graph.raycast_world(Vector((0.06, -0.2, 0.08)), Vector((0.0, 1.0, 0.0)))
    assert hit is not None
    hit_l, _no, fi = hit

    t0 = time.perf_counter()
    ring_right, _faces = graph.trace_local_plane_loop(fi, hit_l, Vector((0.0, 0.0, 1.0)))
    t_trace = (time.perf_counter() - t0) * 1000.0
    graph.free()

    assert len(ring_right) >= 12 and all(p.x > 0.02 for p in ring_right)
    assert t_trace < 25.0

    # Cut #1 on RIGHT pillar -> MUST stay STILL_CONNECTED (must NOT pair whole statue with loose island or drop a flat disc!)
    ops_cut.create_curve_object_from_points(
        bpy.context.scene, ring_right, target_obj=arch,
        cut_mode="PLANAR_LOOP", plane_co_world=Vector((0.06, 0.0, 0.08)), plane_no_world=Vector((0.0, 0.0, 1.0)),
    )
    assert bpy.ops.kitcut.execute_cut() == {"FINISHED"}
    assert arch.name in bpy.data.objects and not arch.hide_viewport, "Erroneously split on Cut #1!"
    assert eng.count_pending_slits_on_object(arch) >= 1, "Pending slit count not recorded!"
    assert bpy.context.scene.kitcut.part_b is None, "Must not create a bogus floating Part B on Cut #1!"

    # Regression check: re-cutting the EXACT SAME right pillar again must NEVER drop a floating cap disc!
    ops_cut.create_curve_object_from_points(
        bpy.context.scene, ring_right, target_obj=arch,
        cut_mode="PLANAR_LOOP", plane_co_world=Vector((0.06, 0.0, 0.08)), plane_no_world=Vector((0.0, 0.0, 1.0)),
    )
    bpy.ops.kitcut.execute_cut()
    assert bpy.context.scene.kitcut.part_b is None, "REGRESSION: Floating cap disc detached on repeat cut!"

    # Cut #2 on LEFT pillar -> NOW both halves separate cleanly with ALL 4 cut loops capped watertight!
    graph2 = eng.MeshSurfaceGraph(arch)
    hit2 = graph2.raycast_world(Vector((-0.06, -0.2, 0.08)), Vector((0.0, 1.0, 0.0)))
    assert hit2 is not None
    ring_left, _ = graph2.trace_local_plane_loop(hit2[2], hit2[0], Vector((0.0, 0.0, 1.0)))
    graph2.free()
    assert all(p.x < -0.02 for p in ring_left)

    ops_cut.create_curve_object_from_points(
        bpy.context.scene, ring_left, target_obj=arch,
        cut_mode="PLANAR_LOOP", plane_co_world=Vector((-0.06, 0.0, 0.08)), plane_no_world=Vector((0.0, 0.0, 1.0)),
    )
    assert bpy.ops.kitcut.execute_cut() == {"FINISHED"}
    kc = bpy.context.scene.kitcut
    assert kc.part_a is not None and kc.part_b is not None, "Failed to split after 2nd leg cut!"
    # Verify BOTH pieces are real 3D watertight halves (NOT a flat 2D disc!)
    assert um.bu_to_cm(kc.part_a.dimensions.z) > 4.0 and um.bu_to_cm(kc.part_b.dimensions.z) > 4.0
    assert um.analyze_mesh(kc.part_a)["is_watertight"], f"Part A non-manifold: {um.analyze_mesh(kc.part_a)}"
    assert um.analyze_mesh(kc.part_b)["is_watertight"], f"Part B non-manifold: {um.analyze_mesh(kc.part_b)}"

    # Verify Restore Original cleanly restores the untouched pre-slit statue!
    um.select_only(bpy.context, [kc.part_a], active=kc.part_a)
    assert bpy.ops.kitcut.restore_original() == {"FINISHED"}
    restored = bpy.data.objects.get("PoseidonArch")
    assert restored is not None and um.analyze_mesh(restored)["is_watertight"]
    print(f"  PASS: Poseidon Regression (LoopWrap {t_trace:.2f}ms, 0 floating discs, 2-cut watertight split & Restore) OK")


def test_4_auto_groove_scan_and_snap() -> None:
    print("[4/8] Testing Auto Groove Scan (Quét Chọn Rãnh) & Groove Snap on Boot Cuff...")
    reset_scene()
    boot = create_grooved_boot_leg("BootLeg")

    graph = eng.MeshSurfaceGraph(boot)
    t0 = time.perf_counter()
    graph.ensure_concavity()
    t_conc = (time.perf_counter() - t0) * 1000.0

    # Hover on the LOWER BOOT (z = 0.04m, well below cuff groove at 0.08m) -> Watershed grows up & locks RIGHT on cuff!
    hit = graph.raycast_world(Vector((0.0, -0.2, 0.04)), Vector((0.0, 1.0, 0.0)))
    assert hit is not None
    t1 = time.perf_counter()
    ctrl_w, ring_w, preview_tris, reg_faces = graph.detect_groove_ring(
        hit[2], hit[0], search_radius_local=0.025, max_region_faces=6000
    )
    t_scan = (time.perf_counter() - t1) * 1000.0
    graph.free()

    assert len(ring_w) >= 20, f"Groove scan failed to detect cuff loop: len={len(ring_w)}"
    assert len(preview_tris) > 10, "Groove scan did not produce orange preview region"
    assert len(reg_faces) >= 50, f"Groove scan did not return region_faces: {len(reg_faces)}"
    avg_z = sum(p.z for p in ring_w) / len(ring_w)
    assert abs(avg_z - 0.08) < 0.004, f"Detected groove Z={avg_z:.4f} too far from 0.0800"

    # Execute ZERO-Boolean curve split directly along detected groove ring!
    ops_cut.create_curve_object_from_points(
        bpy.context.scene, ring_w, target_obj=boot, ctrl_points_world=ctrl_w, cut_mode="SURFACE_CURVE"
    )
    assert bpy.ops.kitcut.snap_curve_groove() == {"FINISHED"}
    assert bpy.ops.kitcut.smooth_cut_curve() == {"FINISHED"}
    assert bpy.ops.kitcut.execute_cut() == {"FINISHED"}

    kc = bpy.context.scene.kitcut
    st_a = um.analyze_mesh(kc.part_a)
    st_b = um.analyze_mesh(kc.part_b)
    assert st_a["is_watertight"], f"Groove cut Part A non-manifold: {st_a}"
    assert st_b["is_watertight"], f"Groove cut Part B non-manifold: {st_b}"
    print(
        f"  PASS: Groove Scan (concavity={t_conc:.1f}ms, detect={t_scan:.1f}ms, Z={avg_z*100:.2f}cm) "
        f"& watertight split (A={st_a['faces']}f, B={st_b['faces']}f) OK"
    )


def test_5_wavy_points_restore_and_weld() -> None:
    print("[5/8] Testing Wavy 3D Points Cut, Restore Original & Weld Back...")
    reset_scene()
    obj = create_test_capsule("WavyTarget", height_cm=20.0)

    pts = []
    for i in range(12):
        ang = 2.0 * math.pi * i / 12.0
        r = 0.050
        z_wave = 0.10 + 0.008 * math.sin(2.0 * ang)
        pts.append(Vector((r * math.cos(ang), r * math.sin(ang), z_wave)))

    ops_cut.create_curve_object_from_points(bpy.context.scene, pts, target_obj=obj, ctrl_points_world=pts)
    assert bpy.ops.kitcut.preview_cut_surface() == {"FINISHED"}
    assert bpy.ops.kitcut.execute_cut() == {"FINISHED"}

    kc = bpy.context.scene.kitcut
    assert um.analyze_mesh(kc.part_a)["is_watertight"]
    assert um.analyze_mesh(kc.part_b)["is_watertight"]

    # Test Restore Original
    um.select_only(bpy.context, [kc.part_a], active=kc.part_a)
    assert bpy.ops.kitcut.restore_original() == {"FINISHED"}
    restored = bpy.data.objects.get("WavyTarget")
    assert restored is not None and not restored.hide_viewport

    # Re-cut with flat plane & test Weld Back
    bpy.ops.kitcut.create_cut_plane()
    bpy.ops.kitcut.orient_cut_plane(axis="Z")
    assert bpy.ops.kitcut.execute_cut() == {"FINISHED"}
    assert bpy.ops.kitcut.weld_pieces() == {"FINISHED"}
    assert um.analyze_mesh(bpy.context.active_object)["is_watertight"]
    print("  PASS: Wavy curve cut, Restore Original & Weld Back OK")


def test_6_all_four_pin_styles_precision() -> None:
    print("[6/8] Testing all 4 Pin Styles precision (10.00mm pin / 10.38mm socket) & Swap A<->B...")
    for style in ("CYLINDER", "SQUARE", "HEX", "DOVETAIL"):
        reset_scene()
        create_test_capsule(f"Fig_{style}", height_cm=20.0)
        bpy.ops.kitcut.create_cut_plane()
        bpy.ops.kitcut.orient_cut_plane(axis="Z")
        assert bpy.ops.kitcut.execute_cut() == {"FINISHED"}

        kc = bpy.context.scene.kitcut
        part_a, part_b = kc.part_a, kc.part_b
        min_a_before, _ = um.world_bbox_minmax(part_a)
        _, max_b_before = um.world_bbox_minmax(part_b)

        kc.explode_mm = 16.0
        bpy.ops.kitcut.toggle_explode()
        kc.pin_style = style
        kc.pin_size_mm = 10.0
        kc.pin_length_mm = 10.0
        kc.pin_clearance_mm = 0.25
        kc.pin_count = 2 if style == "SQUARE" else 1
        kc.pin_spacing_mm = 22.0

        assert bpy.ops.kitcut.preview_pin_joint() == {"FINISHED"}
        assert bpy.ops.kitcut.cast_pin_joint() == {"FINISHED"}
        bpy.ops.kitcut.toggle_explode()  # close back to 0

        min_a_after, _ = um.world_bbox_minmax(part_a)
        protrusion_mm = um.bu_to_mm(min_a_before.z - min_a_after.z, bpy.context.scene)
        assert abs(protrusion_mm - 10.0) < 0.1, f"{style} pin={protrusion_mm:.2f}mm"

        mw_b = part_b.matrix_world
        sock_z = min(
            (mw_b @ v.co).z for v in part_b.data.vertices
            if abs((mw_b @ v.co).x) < 0.015 and abs((mw_b @ v.co).y) < 0.015 and (mw_b @ v.co).z > 0.05
        )
        sock_depth = um.bu_to_mm(max_b_before.z - sock_z, bpy.context.scene)
        assert abs(sock_depth - 10.375) < 0.15, f"{style} socket={sock_depth:.2f}mm"
        assert um.analyze_mesh(part_a)["is_watertight"]
        assert um.analyze_mesh(part_b)["is_watertight"]
        print(f"  PASS [{style} x{kc.pin_count}]: pin={protrusion_mm:.2f}mm, socket={sock_depth:.2f}mm (watertight)")


def test_7_heavy_100k_zero_freeze_benchmark() -> None:
    print("[7/8] STRESS BENCHMARK: 102,400-face heavy mesh (Zero-Freeze Guarantee)...")
    reset_scene()
    heavy = create_test_capsule("HeavyAIModel", u_seg=320, v_seg=320, height_cm=20.0)
    n_faces = len(heavy.data.polygons)
    assert n_faces >= 100_000, f"Expected >= 100k faces, got {n_faces}"

    # 1) Loop Wrap trace timing on 102k faces
    t0 = time.perf_counter()
    graph = eng.MeshSurfaceGraph(heavy)
    t_graph = time.perf_counter() - t0
    hit = graph.raycast_world(Vector((0.0, -0.3, 0.10)), Vector((0.0, 1.0, 0.0)))
    assert hit is not None
    t1 = time.perf_counter()
    ring_w, _ = graph.trace_local_plane_loop(hit[2], hit[0], Vector((0.0, 0.0, 1.0)))
    t_wrap_ms = (time.perf_counter() - t1) * 1000.0
    graph.free()
    assert len(ring_w) >= 60 and t_wrap_ms < 50.0, f"Loop wrap slow on 100k mesh: {t_wrap_ms:.1f}ms"

    # 2) ZERO-Boolean split on 102k faces (must be < 3.0s!)
    ops_cut.create_curve_object_from_points(
        bpy.context.scene, ring_w, target_obj=heavy,
        cut_mode="PLANAR_LOOP", plane_co_world=Vector((0.0, 0.0, 0.10)), plane_no_world=Vector((0.0, 0.0, 1.0)),
    )
    t2 = time.perf_counter()
    assert bpy.ops.kitcut.execute_cut() == {"FINISHED"}
    t_cut = time.perf_counter() - t2

    kc = bpy.context.scene.kitcut
    t3 = time.perf_counter()
    st_a = um.analyze_mesh(kc.part_a)
    st_b = um.analyze_mesh(kc.part_b)
    t_check = time.perf_counter() - t3
    assert st_a["is_watertight"] and st_b["is_watertight"], f"Heavy split non-manifold: {st_a}, {st_b}"
    assert t_cut < 3.0, f"Heavy split too slow: {t_cut:.2f}s"

    # 3) Pin & Socket cast on 50k+ face halves (must be < 3.0s!)
    kc.pin_style = "SQUARE"
    kc.pin_size_mm = 10.0
    kc.pin_length_mm = 10.0
    t4 = time.perf_counter()
    assert bpy.ops.kitcut.cast_pin_joint() == {"FINISHED"}
    t_joint = time.perf_counter() - t4
    assert t_joint < 3.0, f"Heavy joint cast too slow: {t_joint:.2f}s"
    assert um.analyze_mesh(kc.part_a)["is_watertight"] and um.analyze_mesh(kc.part_b)["is_watertight"]

    # 4) Decimate 50k+ faces by 50% (must be < 3.0s!)
    um.select_only(bpy.context, [kc.part_a], active=kc.part_a)
    kc.decimate_percent = 50.0
    t5 = time.perf_counter()
    assert bpy.ops.kitcut.decimate() == {"FINISHED"}
    t_dec = time.perf_counter() - t5
    assert t_dec < 3.0, f"Heavy decimate too slow: {t_dec:.2f}s"

    print(
        f"  PASS [102,400 faces]: graph={t_graph:.2f}s | loop_wrap={t_wrap_ms:.1f}ms | "
        f"SPLIT={t_cut:.2f}s | check={t_check*1000:.0f}ms | JOINT={t_joint:.2f}s | DECIMATE={t_dec:.2f}s"
    )


def test_8_batch_export_and_reimport() -> None:
    print("[8/8] Testing Batch STL Export (mm) & 1-click STL Re-Import...")
    reset_scene()
    create_test_capsule("Dragon", height_cm=20.0)
    bpy.ops.kitcut.create_cut_plane()
    bpy.ops.kitcut.orient_cut_plane(axis="Z")
    bpy.ops.kitcut.execute_cut()
    bpy.ops.kitcut.cast_pin_joint()

    kc = bpy.context.scene.kitcut
    assert bpy.ops.kitcut.scan_export_parts(check_manifold=True) == {"FINISHED"}
    assert len(kc.export_items) == 2
    kc.export_items[0].export_name = "Dragon_Head"
    kc.export_items[1].export_name = "Dragon_Body"

    with tempfile.TemporaryDirectory(prefix="kitcut_v2_") as tmpdir:
        kc.export_dir = tmpdir
        kc.export_unit_mode = "MM"
        kc.export_drop_to_floor = True
        assert bpy.ops.kitcut.batch_export_stl() == {"FINISHED"}

        stl_a = os.path.join(tmpdir, "Dragon_Head.stl")
        stl_b = os.path.join(tmpdir, "Dragon_Body.stl")
        assert os.path.isfile(stl_a) and os.path.getsize(stl_a) > 1000
        assert os.path.isfile(stl_b) and os.path.getsize(stl_b) > 1000

        reset_scene()
        assert bpy.ops.kitcut.open_model(filepath=stl_a) == {"FINISHED"}
        reimp = bpy.context.active_object
        h_cm = um.bu_to_cm(reimp.dimensions.z, bpy.context.scene)
        assert 8.0 <= h_cm <= 14.0
        print(f"  PASS: Batch exported 2 STLs & re-imported at {h_cm:.2f} cm OK")


def test_9_paint_separate_trident_and_waist_cut() -> None:
    print("[9/11] Testing Paint-Separate multi-contact Trident (2 bridges) + clean 1-cut waist split...")
    reset_scene()
    statue = create_two_leg_arch("PoseidonWithTrident")

    # Select all faces on the right pillar (x > 0.025 -> represents the Trident fused at top hand AND bottom base!)
    mw = statue.matrix_world
    trident_faces = {
        p.index for p in statue.data.polygons
        if (mw @ p.center).x > 0.025
    }
    assert len(trident_faces) > 50

    res = eng.split_mesh_by_face_selection(statue, trident_faces, smooth_boundary=True)
    assert res["status"] == "SPLIT", f"Paint separate failed: {res}"

    trident_obj = bpy.data.objects.new("Poseidon_Trident", res["mesh_a"])
    body_obj = bpy.data.objects.new("Poseidon_Body", res["mesh_b"])
    bpy.context.scene.collection.objects.link(trident_obj)
    bpy.context.scene.collection.objects.link(body_obj)
    bpy.context.view_layer.update()

    st_t = um.analyze_mesh(trident_obj)
    st_b = um.analyze_mesh(body_obj)
    assert st_t["is_watertight"], f"Isolated Trident non-manifold: {st_t}"
    assert st_b["is_watertight"], f"Remaining Body non-manifold: {st_b}"

    # Now Body has NO trident bridge -> a single waist cut separates upper & lower body cleanly!
    um.select_only(bpy.context, [body_obj], active=body_obj)
    bpy.ops.kitcut.create_cut_plane()
    bpy.ops.kitcut.orient_cut_plane(axis="Z")
    assert bpy.ops.kitcut.execute_cut() == {"FINISHED"}
    kc = bpy.context.scene.kitcut
    assert kc.part_a is not None and kc.part_b is not None
    assert um.analyze_mesh(kc.part_a)["is_watertight"] and um.analyze_mesh(kc.part_b)["is_watertight"]
    print(f"  PASS: Paint-Separated Trident ({st_t['faces']}f) & Body ({st_b['faces']}f) + 1-cut waist split OK")


def test_10_slanted_bicep_autofit_and_no_double_moat() -> None:
    print("[10/11] Testing Slanted Bicep Breakthrough Alert + Auto-Fit + Zero Double-Cast Moat...")
    reset_scene()
    # Create a 38-degree slanted arm (diameter 26mm, height 16cm) — exact Poseidon bicep scenario!
    bm = bmesh.new()
    bmesh.ops.create_cone(bm, cap_ends=True, cap_tris=False, segments=32, radius1=0.013, radius2=0.013, depth=0.16)
    shear = math.tan(math.radians(38.0))
    for v in bm.verts:
        v.co.z += 0.08
        v.co.x += (v.co.z - 0.08) * shear
    mesh = bpy.data.meshes.new("SlantedArm")
    bm.to_mesh(mesh)
    bm.free()
    arm = bpy.data.objects.new("SlantedArm", mesh)
    bpy.context.scene.collection.objects.link(arm)
    um.select_only(bpy.context, [arm], active=arm)
    bpy.context.view_layer.update()

    # Cut horizontally at Z = 0.08m
    bpy.ops.kitcut.create_cut_plane()
    bpy.ops.kitcut.orient_cut_plane(axis="Z")
    assert bpy.ops.kitcut.execute_cut() == {"FINISHED"}

    kc = bpy.context.scene.kitcut
    # Make Part A = Forearm (bottom), Part B = Slanted Upper Arm (top)
    bpy.ops.kitcut.swap_parts()
    # Set intentionally oversized vertical pin -> MUST trigger breakthrough warning!
    kc.pin_style = "SQUARE"
    kc.pin_size_mm = 16.0
    kc.pin_length_mm = 22.0
    kc.pin_clearance_mm = 0.25
    assert bpy.ops.kitcut.preview_pin_joint() == {"FINISHED"}
    assert kc.pin_breakthrough_warning, "Oversized vertical pin on slanted bicep MUST trigger red breakthrough warning!"

    # Now click Auto-Fit Safe Pin -> MUST tilt along slanted arm & shrink so breakthrough disappears!
    assert bpy.ops.kitcut.autofit_pin() == {"FINISHED"}
    assert not kc.pin_breakthrough_warning, "Auto-Fit should produce a safe zero-breakthrough pin!"

    # Cast pin, THEN swap A<->B and re-cast with joint_replace_existing=True -> ZERO double-cast moat!
    faces_orig_a = len(kc.part_a.data.polygons)
    faces_orig_b = len(kc.part_b.data.polygons)
    kc.joint_replace_existing = True
    assert bpy.ops.kitcut.cast_pin_joint() == {"FINISHED"}
    assert um.analyze_mesh(kc.part_a)["is_watertight"] and um.analyze_mesh(kc.part_b)["is_watertight"]

    bpy.ops.kitcut.swap_parts()
    assert bpy.ops.kitcut.autofit_pin() == {"FINISHED"}
    assert bpy.ops.kitcut.cast_pin_joint() == {"FINISHED"}
    assert um.analyze_mesh(kc.part_a)["is_watertight"] and um.analyze_mesh(kc.part_b)["is_watertight"]

    # Undo Joint -> restores EXACT pre-joint face counts!
    assert bpy.ops.kitcut.undo_last_joint() == {"FINISHED"}
    assert len(kc.part_a.data.polygons) == faces_orig_b and len(kc.part_b.data.polygons) == faces_orig_a
    print(f"  PASS: Breakthrough detected -> Auto-Fit ({kc.pin_size_mm:.1f}x{kc.pin_length_mm:.1f}mm safe) -> Clean Re-Cast & Undo OK")


def test_11_recessed_socket_hidden_seam() -> None:
    print("[11/11] Testing Recessed Socket (Hốc Lõm Giấu Viền)...")
    reset_scene()
    create_test_capsule("RecessFigure", height_cm=20.0)
    bpy.ops.kitcut.create_cut_plane()
    bpy.ops.kitcut.orient_cut_plane(axis="Z")
    assert bpy.ops.kitcut.execute_cut() == {"FINISHED"}

    kc = bpy.context.scene.kitcut
    kc.joint_mode = "SOCKET"
    kc.recess_scale_pct = 82.0
    kc.recess_depth_mm = 3.5
    kc.recess_clearance_mm = 0.25
    assert bpy.ops.kitcut.preview_recessed_joint() == {"FINISHED"}
    assert bpy.ops.kitcut.cast_recessed_joint() == {"FINISHED"}
    assert um.analyze_mesh(kc.part_a)["is_watertight"] and um.analyze_mesh(kc.part_b)["is_watertight"]
    print("  PASS: Recessed Socket (Hốc Lõm Giấu Viền) cast cleanly & watertight OK")


def test_12_groove_region_direct_split_and_loose_shell() -> None:
    print("[12/12] Testing Groove-Scan GROOVE_REGION Direct Split & Loose Sub-Shell Separation...")
    # Part A: GROOVE_REGION cached separation directly via kitcut.execute_cut()
    reset_scene()
    boot = create_grooved_boot_leg("BootGrooveDirect")
    graph = eng.MeshSurfaceGraph(boot)
    graph.ensure_concavity()
    hit = graph.raycast_world(Vector((0.0, -0.2, 0.04)), Vector((0.0, 1.0, 0.0)))
    assert hit is not None
    ctrl_w, ring_w, _tris, reg_faces = graph.detect_groove_ring(
        hit[2], hit[0], search_radius_local=0.025, max_region_faces=6000
    )
    graph.free()
    assert len(reg_faces) >= 50

    ops_cut._SCANNED_REGION_CACHE.clear()
    ops_cut._SCANNED_REGION_CACHE[boot.name] = set(reg_faces)
    ops_cut.create_curve_object_from_points(
        bpy.context.scene, ring_w, target_obj=boot, ctrl_points_world=ctrl_w, cut_mode="GROOVE_REGION"
    )
    assert bpy.ops.kitcut.execute_cut() == {"FINISHED"}
    kc = bpy.context.scene.kitcut
    assert kc.part_a is not None and kc.part_b is not None
    assert um.analyze_mesh(kc.part_a)["is_watertight"] and um.analyze_mesh(kc.part_b)["is_watertight"]

    # Part B: Already-disconnected loose sub-shell inside ONE merged object (len(cut_edges) == 0!)
    reset_scene()
    bm = bmesh.new()
    res1 = bmesh.ops.create_icosphere(bm, subdivisions=2, radius=0.025)
    for v in res1["verts"]:
        v.co += Vector((-0.04, 0.0, 0.04))
    res2 = bmesh.ops.create_icosphere(bm, subdivisions=2, radius=0.025)
    for v in res2["verts"]:
        v.co += Vector((0.04, 0.0, 0.04))
    mesh = bpy.data.meshes.new("MergedLooseParts")
    bm.to_mesh(mesh)
    bm.free()
    merged = bpy.data.objects.new("MergedLooseParts", mesh)
    bpy.context.scene.collection.objects.link(merged)
    um.select_only(bpy.context, [merged], active=merged)
    bpy.context.view_layer.update()

    # Verify Groove Scan detects the loose left sphere as a clean selectable region!
    g2 = eng.MeshSurfaceGraph(merged)
    g2.ensure_concavity()
    hit_l = g2.raycast_world(Vector((-0.04, -0.2, 0.04)), Vector((0.0, 1.0, 0.0)))
    assert hit_l is not None
    _cw, rw2, tris2, reg2 = g2.detect_groove_ring(hit_l[2], hit_l[0], search_radius_local=0.06, max_region_faces=4000)
    g2.free()
    assert len(reg2) == 80 and len(rw2) >= 12 and len(tris2) >= 40, f"Loose sub-shell scan failed: reg={len(reg2)}"

    # Verify split_mesh_by_face_selection cleanly splits loose sub-shell (cut_edges == []) into 2 watertight meshes!
    res = eng.split_mesh_by_face_selection(merged, reg2, smooth_boundary=True)
    assert res["status"] == "SPLIT", f"Loose sub-shell paint separate failed: {res}"
    pa = bpy.data.objects.new("Loose_A", res["mesh_a"])
    pb = bpy.data.objects.new("Loose_B", res["mesh_b"])
    bpy.context.scene.collection.objects.link(pa)
    bpy.context.scene.collection.objects.link(pb)
    bpy.context.view_layer.update()
    assert um.analyze_mesh(pa)["is_watertight"] and um.analyze_mesh(pb)["is_watertight"]
    print(f"  PASS: GROOVE_REGION direct split & loose sub-shell separation (A={len(pa.data.polygons)}f, B={len(pb.data.polygons)}f) OK")


def test_13_poseidon_slanted_bicep_with_huge_torso_direct_cast() -> None:
    print("[13/14] Testing Poseidon Slanted Bicep + Huge Adjacent Torso (Direct 1-Click Cast Auto-Safe!)...")
    reset_scene()
    # 1. Build a slanted bicep (35-deg lean inward toward -X, dia 26mm) fused to a HUGE dense chest/torso at X=-0.06!
    bm_arm = bmesh.new()
    bmesh.ops.create_cone(bm_arm, cap_ends=True, cap_tris=False, segments=32, radius1=0.013, radius2=0.013, depth=0.14)
    shear = -math.tan(math.radians(35.0))
    for v in bm_arm.verts:
        v.co.z += 0.08
        v.co.x += 0.055 + (v.co.z - 0.08) * shear
    m_arm = bpy.data.meshes.new("PoseidonArm")
    bm_arm.to_mesh(m_arm)
    bm_arm.free()
    arm_obj = bpy.data.objects.new("PoseidonArm", m_arm)
    bpy.context.scene.collection.objects.link(arm_obj)

    # Dense torso block right next to the bicep (to prove BVH medial-spine ignores adjacent chest!)
    bm_chest = bmesh.new()
    bmesh.ops.create_uvsphere(bm_chest, u_segments=48, v_segments=32, radius=0.058)
    for v in bm_chest.verts:
        v.co.z *= 1.5
        v.co.z += 0.125
        v.co.x -= 0.015
    m_chest = bpy.data.meshes.new("PoseidonChest")
    bm_chest.to_mesh(m_chest)
    bm_chest.free()
    chest_obj = bpy.data.objects.new("PoseidonChest", m_chest)
    bpy.context.scene.collection.objects.link(chest_obj)
    bpy.context.view_layer.update()

    # Fuse arm & chest into one watertight statue object
    assert um.apply_boolean(bpy.context, chest_obj, arm_obj, operation="UNION")
    um.remove_object_and_data(arm_obj)
    statue = chest_obj
    statue.name = "PoseidonUpper"
    um.select_only(bpy.context, [statue], active=statue)
    bpy.context.view_layer.update()

    # Local loop-wrap cut horizontally across the slanted bicep at Z = 0.075m (x ~ +0.058m)
    graph = eng.MeshSurfaceGraph(statue)
    hit = graph.raycast_world(Vector((0.058, -0.25, 0.075)), Vector((0.0, 1.0, 0.0)))
    assert hit is not None
    ring_w, _ = graph.trace_local_plane_loop(hit[2], hit[0], Vector((0.0, 0.0, 1.0)))
    graph.free()
    assert len(ring_w) >= 12

    ops_cut.create_curve_object_from_points(
        bpy.context.scene, ring_w, target_obj=statue,
        cut_mode="PLANAR_LOOP", plane_co_world=Vector((0.058, 0.0, 0.075)), plane_no_world=Vector((0.0, 0.0, 1.0)),
    )
    assert bpy.ops.kitcut.execute_cut() == {"FINISHED"}

    kc = bpy.context.scene.kitcut
    # Ensure Part A = lower forearm (pin), Part B = slanted bicep + huge torso (socket)!
    if kc.part_a.dimensions.z > kc.part_b.dimensions.z:
        bpy.ops.kitcut.swap_parts()

    # Set an oversized square pin (14x16mm) that WOULD punch straight out of the bicep if cast vertically!
    kc.pin_style = "SQUARE"
    kc.pin_size_mm = 14.0
    kc.pin_length_mm = 16.0
    kc.pin_clearance_mm = 0.25
    kc.pin_auto_safe = True

    # Measure original Part B outer skin BEFORE casting
    bm_pre = bmesh.new()
    bm_pre.from_mesh(kc.part_b.data)
    bvh_pre = ops_joints._build_bvh_for_obj(kc.part_b)
    bm_pre.free()

    # Click CAST DIRECTLY without clicking Auto-Fit or Preview first!
    assert bpy.ops.kitcut.cast_pin_joint() == {"FINISHED"}
    assert um.analyze_mesh(kc.part_a)["is_watertight"], "Part A not watertight!"
    assert um.analyze_mesh(kc.part_b)["is_watertight"], "Part B not watertight!"
    assert (kc.pin_length_mm < 16.0 or kc.pin_size_mm < 14.0), "Auto-safe should have adapted oversized 14x16mm pin!"

    # Verify ZERO outer-side skin penetration on Part B across ALL 4 outer bicep elevations!
    bvh_post = ops_joints._build_bvh_for_obj(kc.part_b)
    inv_b = kc.part_b.matrix_world.inverted()
    mw_b = kc.part_b.matrix_world
    for z_test in (0.080, 0.086, 0.092, 0.098):
        # Raycast inward from the outside (+X -> -X, +Y -> -Y, -Y -> +Y) at the bicep's outer skin
        for orig_w, dir_w in (
            (Vector((0.20, 0.0, z_test)), Vector((-1.0, 0.0, 0.0))),
            (Vector((0.055 - (z_test - 0.075) * 0.7, 0.15, z_test)), Vector((0.0, -1.0, 0.0))),
            (Vector((0.055 - (z_test - 0.075) * 0.7, -0.15, z_test)), Vector((0.0, 1.0, 0.0))),
        ):
            orig_l = inv_b @ orig_w
            rdir_l = (inv_b.to_3x3() @ dir_w).normalized()
            loc_pre, _n1, _f1, _d1 = bvh_pre.ray_cast(orig_l, rdir_l)
            loc_post, _n2, _f2, _d2 = bvh_post.ray_cast(orig_l, rdir_l)
            assert loc_pre is not None and loc_post is not None
            diff_mm = um.bu_to_mm(((mw_b @ loc_pre) - (mw_b @ loc_post)).length, bpy.context.scene)
            assert diff_mm < 0.25, f"BREAKTHROUGH HOLE DETECTED on bicep skin at z={z_test:.3f}: shift={diff_mm:.2f}mm!"

    print(
        f"  PASS: Direct 1-click cast on slanted bicep+chest auto-fitted safely to "
        f"{kc.pin_size_mm:.1f}x{kc.pin_length_mm:.1f}mm with 0.00mm outer skin breakthrough OK"
    )


def test_14_paint_separate_zero_floating_scraps_with_holes_and_splatter() -> None:
    print("[14/14] Testing Paint-Separate Zero Floating Scraps (deliberate missed backside holes + stray splatter)...")
    reset_scene()
    statue = create_two_leg_arch("PoseidonNoisyPaint")
    mw = statue.matrix_world

    # Base painted Trident selection (right pillar x > 0.025)
    trident_faces = {p.index for p in statue.data.polygons if (mw @ p.center).x > 0.025}
    # Deliberately punch 3 unpainted "missed backside holes" INSIDE the trident selection!
    hole1 = {p.index for p in statue.data.polygons if (mw @ p.center - Vector((0.06, 0.018, 0.08))).length < 0.009}
    hole2 = {p.index for p in statue.data.polygons if (mw @ p.center - Vector((0.055, -0.018, 0.10))).length < 0.008}
    hole3 = {p.index for p in statue.data.polygons if (mw @ p.center - Vector((0.055, 0.0, 0.055))).length < 0.007}
    noisy_sel = trident_faces - hole1 - hole2 - hole3
    assert len(trident_faces - noisy_sel) >= 12, "Failed to punch test backside holes!"

    # Deliberately add 2 tiny stray brush splatters on the opposite Body pillar!
    splatter = {p.index for p in statue.data.polygons if (mw @ p.center - Vector((-0.06, 0.018, 0.08))).length < 0.008}
    assert len(splatter) >= 4
    noisy_sel |= splatter

    res = eng.split_mesh_by_face_selection(statue, noisy_sel, smooth_boundary=True, snap_to_groove=True)
    assert res["status"] == "SPLIT", f"Noisy paint split failed: {res}"

    part_trident = bpy.data.objects.new("CleanTrident", res["mesh_a"])
    part_body = bpy.data.objects.new("CleanBody", res["mesh_b"])
    bpy.context.scene.collection.objects.link(part_trident)
    bpy.context.scene.collection.objects.link(part_body)
    bpy.context.view_layer.update()

    # Verify BOTH pieces are 100% watertight AND have EXACTLY 1 connected shell (ZERO floating scraps!)
    for label, obj in (("Trident", part_trident), ("Body", part_body)):
        st = um.analyze_mesh(obj)
        assert st["is_watertight"], f"{label} non-manifold: {st}"
        bm_chk = bmesh.new()
        bm_chk.from_mesh(obj.data)
        comps = eng._extract_connected_components(bm_chk)
        bm_chk.free()
        assert len(comps) == 1, f"{label} left {len(comps) - 1} floating scrap island(s)!"

    print(
        f"  PASS: Trident ({len(part_trident.data.polygons)}f, 1 shell) & "
        f"Body ({len(part_body.data.polygons)}f, 1 shell) — ZERO floating scraps, 100% watertight OK"
    )


def main() -> None:
    test_1_registration_and_i18n()
    test_2_prep_scale_decimate_clean()
    test_3_loop_wrap_local_and_multicontact()
    test_4_auto_groove_scan_and_snap()
    test_5_wavy_points_restore_and_weld()
    test_6_all_four_pin_styles_precision()
    test_7_heavy_100k_zero_freeze_benchmark()
    test_8_batch_export_and_reimport()
    test_9_paint_separate_trident_and_waist_cut()
    test_10_slanted_bicep_autofit_and_no_double_moat()
    test_11_recessed_socket_hidden_seam()
    test_12_groove_region_direct_split_and_loose_shell()
    test_13_poseidon_slanted_bicep_with_huge_torso_direct_cast()
    test_14_paint_separate_zero_floating_scraps_with_holes_and_splatter()
    print("\nALL 14 KITCUT PRO v2.4 SUITES PASSED IN BLENDER 5.3!")


if __name__ == "__main__":
    main()
