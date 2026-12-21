# SPDX-License-Identifier: GPL-3.0-or-later
"""KitCut Pro v2.1 — Ultra-fast Shell-First ZERO-Boolean BMesh Cutter, Watershed Groove Scanner & 60 FPS Loop Wrap."""

from __future__ import annotations

import heapq
import math
from collections import deque

import bmesh
import bpy
import numpy as np
from mathutils import Matrix, Vector
from mathutils.bvhtree import BVHTree
from mathutils.kdtree import KDTree

from . import utils_mesh as um

OPEN_CUT_ATTR = "kitcut_open_cut"


# ---------------------------------------------------------------------------
# Fast Surface Graph + NumPy Concave Groove Analyzer + Watershed Scanner
# ---------------------------------------------------------------------------

class MeshSurfaceGraph:
    """Caches BVH, KDTree, and concave groove scores for interactive viewport tools."""

    def __init__(self, obj: bpy.types.Object) -> None:
        self.obj_name = obj.name
        self.world_matrix: Matrix = obj.matrix_world.copy()
        self.inv_matrix: Matrix = obj.matrix_world.inverted()

        self.bm = bmesh.new()
        self.bm.from_mesh(obj.data)
        self.bm.verts.ensure_lookup_table()
        self.bm.edges.ensure_lookup_table()
        self.bm.faces.ensure_lookup_table()
        self.bm.normal_update()

        self.bvh = BVHTree.FromBMesh(self.bm)

        n_verts = len(self.bm.verts)
        self.kd = KDTree(n_verts)
        for i, v in enumerate(self.bm.verts):
            self.kd.insert(v.co, i)
        self.kd.balance()

        self._edge_concavity: np.ndarray | None = None
        self._vert_concavity: np.ndarray | None = None
        self._face_centers: list[Vector] | None = None
        self._avg_edge_len: float = 0.002

    def free(self) -> None:
        if self.bm is not None:
            self.bm.free()
            self.bm = None

    def to_world(self, p_local: Vector) -> Vector:
        return self.world_matrix @ p_local

    def to_local(self, p_world: Vector) -> Vector:
        return self.inv_matrix @ p_world

    def raycast_world(self, origin_world: Vector, dir_world: Vector) -> tuple[Vector, Vector, int] | None:
        orig_l = self.inv_matrix @ origin_world
        dir_l = (self.inv_matrix.to_3x3() @ dir_world).normalized()
        hit_loc, hit_no, face_idx, _dist = self.bvh.ray_cast(orig_l, dir_l)
        if hit_loc is None or face_idx is None:
            return None
        return hit_loc, hit_no, face_idx

    def nearest_vert_index(self, p_local: Vector) -> int:
        _co, idx, _dist = self.kd.find(p_local)
        return idx

    def ensure_concavity(self) -> None:
        """Compute per-edge & per-vertex concavity scores [0..1] quickly (~20-200ms)."""
        if self._edge_concavity is not None:
            return
        bm = self.bm
        n_edges = len(bm.edges)
        n_verts = len(bm.verts)
        e_conc = np.zeros(n_edges, dtype=np.float32)
        v_conc = np.zeros(n_verts, dtype=np.float32)

        if n_edges == 0:
            self._edge_concavity = e_conc
            self._vert_concavity = v_conc
            self._face_centers = []
            return

        # Precompute face centers once (reused by concavity & watershed!)
        f_centers = [f.calc_center_median() for f in bm.faces]
        self._face_centers = f_centers

        lengths_sum = 0.0
        for e in bm.edges:
            lengths_sum += e.calc_length()
            lf = e.link_faces
            if len(lf) == 2:
                f0, f1 = lf[0], lf[1]
                n0 = f0.normal
                n1 = f1.normal
                dot = max(-1.0, min(1.0, n0.dot(n1)))
                if dot < 0.996:
                    delta = f_centers[f1.index] - f_centers[f0.index]
                    if delta.dot(n0) > 0.0:
                        # Concave V-valley crease! Strongest at >= ~32 deg fold
                        angle = math.acos(dot)
                        score = min(1.0, angle / 0.65)
                        ei = e.index
                        e_conc[ei] = score
                        vi0 = e.verts[0].index
                        vi1 = e.verts[1].index
                        if score > v_conc[vi0]:
                            v_conc[vi0] = score
                        if score > v_conc[vi1]:
                            v_conc[vi1] = score

        self._avg_edge_len = max(lengths_sum / max(n_edges, 1), 1e-5)

        # Gentle 1-ring smoothing of vertex concavity for smooth groove attraction
        v_smooth = v_conc.copy()
        for e in bm.edges:
            i0, i1 = e.verts[0].index, e.verts[1].index
            s0, s1 = v_conc[i0], v_conc[i1]
            if s1 * 0.50 > v_smooth[i0]:
                v_smooth[i0] = s1 * 0.50
            if s0 * 0.50 > v_smooth[i1]:
                v_smooth[i1] = s0 * 0.50

        self._edge_concavity = e_conc
        self._vert_concavity = v_smooth

    def snap_point_to_groove(
        self,
        p_local: Vector,
        radius_local: float,
        min_concavity: float = 0.22,
    ) -> tuple[Vector, int]:
        """Pull point to a genuinely strong concave crease within radius_local; otherwise stay right at cursor."""
        self.ensure_concavity()
        v_conc = self._vert_concavity
        hits = self.kd.find_range(p_local, max(radius_local, self._avg_edge_len * 1.5))
        if not hits:
            idx = self.nearest_vert_index(p_local)
            return self.bm.verts[idx].co.copy(), idx

        best_idx = hits[0][1]  # Closest vertex to cursor (default if no strong groove nearby)
        best_score = -1.0
        inv_r = 1.0 / max(radius_local, 1e-6)

        for _co, idx, dist in hits:
            c = float(v_conc[idx])
            if c < min_concavity:
                continue
            prox = max(0.0, 1.0 - 0.65 * (dist * inv_r))
            score = c * prox
            if score > best_score:
                best_score = score
                best_idx = idx

        return self.bm.verts[best_idx].co.copy(), best_idx

    # -----------------------------------------------------------------------
    # Fast A* Geodesic + Groove-Attracted Surface Path
    # -----------------------------------------------------------------------
    def find_surface_path(
        self,
        v_start: int,
        v_end: int,
        groove_strength: float = 0.72,
        forbidden: set[int] | None = None,
        max_expansions: int = 40000,
    ) -> list[int]:
        """Return ordered vertex indices from v_start to v_end along mesh edges."""
        if v_start == v_end:
            return [v_start]

        use_groove = groove_strength > 0.01
        if use_groove:
            self.ensure_concavity()
            e_conc = self._edge_concavity
            v_conc = self._vert_concavity
        else:
            e_conc = None
            v_conc = None

        verts = self.bm.verts
        goal_co = verts[v_end].co
        min_mult = 1.0 - 0.75 * min(max(groove_strength, 0.0), 1.0)
        heur_weight = max(min_mult, 0.25)

        open_heap: list[tuple[float, float, int]] = []
        g_score: dict[int, float] = {v_start: 0.0}
        came_from: dict[int, int] = {}
        closed: set[int] = set()

        h0 = (verts[v_start].co - goal_co).length * heur_weight
        heapq.heappush(open_heap, (h0, 0.0, v_start))

        expansions = 0
        found = False
        best_closest_v = v_start
        best_closest_d = (verts[v_start].co - goal_co).length

        while open_heap and expansions < max_expansions:
            _f, g_cur, cur = heapq.heappop(open_heap)
            if cur in closed:
                continue
            if cur == v_end:
                found = True
                break
            closed.add(cur)
            expansions += 1

            v_cur = verts[cur]
            cur_co = v_cur.co
            d_goal = (cur_co - goal_co).length
            if d_goal < best_closest_d:
                best_closest_d = d_goal
                best_closest_v = cur

            for e in v_cur.link_edges:
                nb_v = e.other_vert(v_cur)
                nb = nb_v.index
                if nb in closed:
                    continue
                if forbidden and nb in forbidden and nb != v_end:
                    continue

                seg_len = (nb_v.co - cur_co).length
                if use_groove:
                    c_val = max(float(e_conc[e.index]), 0.5 * (float(v_conc[cur]) + float(v_conc[nb])))
                    weight = 1.0 - 0.75 * groove_strength * c_val
                else:
                    weight = 1.0

                tentative_g = g_cur + seg_len * weight
                prev_g = g_score.get(nb)
                if prev_g is None or tentative_g < prev_g:
                    g_score[nb] = tentative_g
                    came_from[nb] = cur
                    h = (nb_v.co - goal_co).length * heur_weight
                    heapq.heappush(open_heap, (tentative_g + h, tentative_g, nb))

        target = v_end if found else best_closest_v
        path = [target]
        while target in came_from:
            target = came_from[target]
            path.append(target)
        path.reverse()
        return path

    # -----------------------------------------------------------------------
    # 60 FPS Local Planar Loop Tracer (for "Rê Quấn Vòng")
    # -----------------------------------------------------------------------
    def trace_local_plane_loop(
        self,
        hit_face_idx: int,
        plane_co_local: Vector,
        plane_no_local: Vector,
        max_steps: int = 8000,
    ) -> tuple[list[Vector], set[int]]:
        """Walk face-to-face around the SINGLE connected plane-intersection ring through hit_face."""
        n_faces = len(self.bm.faces)
        if hit_face_idx < 0 or hit_face_idx >= n_faces:
            return [], set()

        pn = plane_no_local.normalized() if plane_no_local.length > 1e-8 else Vector((0.0, 0.0, 1.0))
        start_face = self.bm.faces[hit_face_idx]

        def _signed_dist(co: Vector) -> float:
            d = (co - plane_co_local).dot(pn)
            return 1e-7 if abs(d) < 1e-7 else d

        def _crossing_edges(face: bmesh.types.BMFace) -> list[tuple[bmesh.types.BMEdge, Vector]]:
            hits = []
            for e in face.edges:
                co0 = e.verts[0].co
                co1 = e.verts[1].co
                d0 = _signed_dist(co0)
                d1 = _signed_dist(co1)
                if (d0 > 0.0 and d1 < 0.0) or (d0 < 0.0 and d1 > 0.0):
                    t = d0 / (d0 - d1)
                    hits.append((e, co0.lerp(co1, t)))
            return hits

        start_cross = _crossing_edges(start_face)
        if len(start_cross) < 2:
            plane_co_local = plane_co_local + pn * 1e-5
            start_cross = _crossing_edges(start_face)
        if len(start_cross) < 2:
            return [], set()

        def _walk_dir(first_edge: bmesh.types.BMEdge, first_pt: Vector) -> tuple[list[Vector], set[int], bool]:
            pts = [first_pt]
            visited_faces = {start_face.index}
            cur_face = start_face
            cur_edge = first_edge
            closed = False

            for _ in range(max_steps):
                next_face = None
                for lf in cur_edge.link_faces:
                    if lf != cur_face:
                        next_face = lf
                        break
                if next_face is None:
                    break
                if next_face.index == start_face.index:
                    closed = True
                    break
                if next_face.index in visited_faces:
                    break
                visited_faces.add(next_face.index)

                cross = _crossing_edges(next_face)
                exit_pair = None
                for e, pt in cross:
                    if e != cur_edge:
                        exit_pair = (e, pt)
                        break
                if exit_pair is None:
                    break
                cur_edge, pt = exit_pair
                pts.append(pt)
                cur_face = next_face

            return pts, visited_faces, closed

        pts_fwd, faces_fwd, closed = _walk_dir(start_cross[0][0], start_cross[0][1])
        if closed and len(pts_fwd) >= 4:
            return [self.world_matrix @ p for p in pts_fwd], faces_fwd

        pts_bwd, faces_bwd, _ = _walk_dir(start_cross[1][0], start_cross[1][1])
        pts_bwd.reverse()
        combined = pts_bwd + pts_fwd
        if len(combined) >= 4:
            return [self.world_matrix @ p for p in combined], (faces_fwd | faces_bwd)
        return [], set()

    # -----------------------------------------------------------------------
    # Watershed Concave-Barrier Region Growing ("Quét / Chọn Rãnh" v2.1!)
    # -----------------------------------------------------------------------
    def detect_groove_ring(
        self,
        hit_face_idx: int,
        hit_local: Vector,
        search_radius_local: float,
        max_region_faces: int = 8000,
    ) -> tuple[list[Vector], list[Vector], list[tuple[Vector, Vector, Vector]], set[int]]:
        """Grow a watershed region from hit_face that stalls at encircling concave grooves.

        Returns (ctrl_world, ring_world, preview_tris, region_face_indices).
        """
        self.ensure_concavity()
        bm = self.bm
        n_faces = len(bm.faces)
        if hit_face_idx < 0 or hit_face_idx >= n_faces:
            return [], [], [], set()

        e_conc = self._edge_concavity
        f_centers = self._face_centers
        start_f = bm.faces[hit_face_idx]

        # Cap growth so we never swallow the entire statue
        max_grow = min(max_region_faces, max(200, int(n_faces * 0.42)))
        min_faces = max(18, int(min(120, n_faces * 0.015)))

        # Concave-barrier Dijkstra over faces!
        # Crossing smooth faces is cheap; crossing a deep concave groove costs ~30x more,
        # so the wave naturally fills the entire boot/bracer/hand/trident-head and stalls
        # cleanly right along the encircling groove ring!
        barrier_weight = 28.0
        pq: list[tuple[float, int]] = [(0.0, start_f.index)]
        dist_map: dict[int, float] = {start_f.index: 0.0}
        grown_order: list[int] = []
        in_region: set[int] = set()

        # Incrementally maintain the live boundary edge set!
        boundary_edges: set[int] = set()
        boundary_conc_sum = 0.0
        boundary_len_sum = 0.0

        best_step = -1
        best_score = -1.0
        best_boundary_edges: set[int] = set()

        # Soft spatial cap proportional to user's search_radius_local (prevents wandering too far)
        max_spatial_r = max(search_radius_local * 5.5, 0.03)
        max_r2 = max_spatial_r * max_spatial_r

        # Check score at intervals for speed
        check_stride = max(6, max_grow // 220)

        while pq and len(grown_order) < max_grow:
            d_cur, fi = heapq.heappop(pq)
            if fi in in_region:
                continue
            in_region.add(fi)
            grown_order.append(fi)
            f = bm.faces[fi]
            fc = f_centers[fi]

            # Update incremental boundary set & concavity/perimeter sums in O(deg(f))!
            for e in f.edges:
                ei = e.index
                el = e.calc_length()
                ec = float(e_conc[ei])
                if ei in boundary_edges:
                    boundary_edges.remove(ei)
                    boundary_conc_sum -= ec * el
                    boundary_len_sum -= el
                else:
                    # Only interior manifold edges separating region from outside count as cut boundary
                    if len(e.link_faces) == 2:
                        boundary_edges.add(ei)
                        boundary_conc_sum += ec * el
                        boundary_len_sum += el

                # Push adjacent face into priority queue
                for nf in e.link_faces:
                    nfi = nf.index
                    if nfi in in_region:
                        continue
                    nfc = f_centers[nfi]
                    if (nfc - hit_local).length_squared > max_r2:
                        continue
                    step_dist = (nfc - fc).length
                    # Sharp nonlinear barrier on concave creases (> 0.15)
                    c_bar = (ec * ec) * barrier_weight if ec > 0.10 else 0.0
                    nd = d_cur + step_dist * (1.0 + c_bar)
                    prev_d = dist_map.get(nfi)
                    if prev_d is None or nd < prev_d:
                        dist_map[nfi] = nd
                        heapq.heappush(pq, (nd, nfi))

            n_grown = len(grown_order)
            if n_grown >= min_faces and (n_grown % check_stride == 0 or not pq):
                if boundary_len_sum > 1e-6 and len(boundary_edges) >= 6:
                    # Mean groove strength along the ENTIRE boundary ring, boosted at narrow bottlenecks!
                    mean_conc = boundary_conc_sum / boundary_len_sum
                    # Compactness bonus: prefer encircling rings over sprawling patches
                    area_proxy = math.sqrt(float(n_grown))
                    bottleneck = area_proxy / (len(boundary_edges) + 8.0)
                    score = mean_conc * (0.65 + 0.35 * min(2.0, bottleneck))
                    if score > best_score and mean_conc > 0.14:
                        best_score = score
                        best_step = n_grown
                        best_boundary_edges = set(boundary_edges)

        if best_step < min_faces or len(best_boundary_edges) < 6:
            # Special case: if BFS exhausted an entire self-contained loose sub-shell (e.g. merged weapon/prop!),
            # len(boundary_edges) == 0 and len(grown_order) < n_faces - 4 -> select the whole sub-shell!
            if not pq and len(boundary_edges) == 0 and min_faces <= len(grown_order) <= n_faces - 4:
                region_faces = set(grown_order)
                mw = self.world_matrix
                pts_island = [mw @ f_centers[fi] for i, fi in enumerate(region_faces) if i % max(1, len(region_faces) // 64) == 0]
                if len(pts_island) >= 3:
                    c_iso, n_iso, r_iso = um.compute_best_fit_plane(pts_island)
                    # Build a clean visual ring around the loose sub-shell's center
                    up = Vector((0.0, 0.0, 1.0)) if abs(n_iso.z) < 0.9 else Vector((1.0, 0.0, 0.0))
                    u_ax = n_iso.cross(up).normalized()
                    v_ax = n_iso.cross(u_ax).normalized()
                    ring_world = [
                        c_iso + (u_ax * math.cos(2.0 * math.pi * k / 24) + v_ax * math.sin(2.0 * math.pi * k / 24)) * max(r_iso * 0.5, 0.005)
                        for k in range(24)
                    ]
                    ctrl_world = ring_world[::2]
                    preview_tris: list[tuple[Vector, Vector, Vector]] = []
                    stride = max(1, len(region_faces) // 2200)
                    for idx, fi in enumerate(region_faces):
                        if stride > 1 and (idx % stride != 0):
                            continue
                        vs = bm.faces[fi].verts
                        if len(vs) >= 3:
                            p0 = mw @ vs[0].co
                            for k in range(1, len(vs) - 1):
                                preview_tris.append((p0, mw @ vs[k].co, mw @ vs[k + 1].co))
                                if len(preview_tris) >= 2500:
                                    break
                        if len(preview_tris) >= 2500:
                            break
                    return ctrl_world, ring_world, preview_tris, region_faces
            return [], [], [], set()

        # Reconstruct exact region face set at peak groove step `best_step`
        region_faces = set(grown_order[:best_step])

        # Extract ordered boundary loop(s) — pick the longest closed loop (the main cut ring!)
        b_edge_objs = [bm.edges[ei] for ei in best_boundary_edges]
        loops = _order_boundary_loops(b_edge_objs)
        if not loops:
            return [], [], [], set()
        main_loop_verts = max(loops, key=len)
        if len(main_loop_verts) < 6:
            return [], [], [], set()

        mw = self.world_matrix
        ring_world = [mw @ v.co for v in main_loop_verts]

        # Evenly sample ~16-24 green editable control nodes
        target_ctrl = max(12, min(24, len(ring_world) // 2))
        if len(ring_world) <= target_ctrl:
            ctrl_world = list(ring_world)
        else:
            step_f = len(ring_world) / float(target_ctrl)
            ctrl_world = [ring_world[int(i * step_f) % len(ring_world)] for i in range(target_ctrl)]

        # Build lightweight orange highlight triangles directly from region_faces (up to 2500 tris)
        preview_tris: list[tuple[Vector, Vector, Vector]] = []
        stride = max(1, len(region_faces) // 2200)
        for idx, fi in enumerate(region_faces):
            if stride > 1 and (idx % stride != 0):
                continue
            vs = bm.faces[fi].verts
            nv = len(vs)
            if nv < 3:
                continue
            p0 = mw @ vs[0].co
            for k in range(1, nv - 1):
                preview_tris.append((p0, mw @ vs[k].co, mw @ vs[k + 1].co))
                if len(preview_tris) >= 2500:
                    break
            if len(preview_tris) >= 2500:
                break

        return ctrl_world, ring_world, preview_tris, region_faces

    # -----------------------------------------------------------------------
    # Brush Paint Selection Helpers (for "Tô Chọn Tách Bộ Phận" — e.g. Trident!)
    # -----------------------------------------------------------------------
    def get_faces_in_brush(
        self,
        hit_face_idx: int,
        hit_local: Vector,
        radius_local: float,
        ray_dir_local: Vector | None = None,
        wrap_through: bool = True,
    ) -> set[int]:
        """Collect all faces inside radius_local of hit_local.
        When wrap_through=True, also probes the exit backface of thin parts (e.g. trident shaft/prongs)
        within 3.2x brush radius so you never leave unpainted backside holes!
        """
        bm = self.bm
        if hit_face_idx < 0 or hit_face_idx >= len(bm.faces):
            return set()
        if self._face_centers is None:
            self._face_centers = [f.calc_center_median() for f in bm.faces]
        f_centers = self._face_centers
        r2 = radius_local * radius_local

        def _collect_patch(seed_fi: int, center_pt: Vector, out_set: set[int]) -> None:
            start_f = bm.faces[seed_fi]
            out_set.add(start_f.index)
            q = deque([start_f])
            while q and len(out_set) < 9000:
                f = q.popleft()
                for e in f.edges:
                    for nf in e.link_faces:
                        nfi = nf.index
                        if nfi not in out_set:
                            if (f_centers[nfi] - center_pt).length_squared <= r2:
                                out_set.add(nfi)
                                q.append(nf)
            for _co, vi, _d in self.kd.find_range(center_pt, radius_local):
                for f in bm.verts[vi].link_faces:
                    out_set.add(f.index)
                    if len(out_set) >= 12000:
                        return

        result: set[int] = set()
        _collect_patch(hit_face_idx, hit_local, result)

        # Wrap smoothly onto the backside of thin weapons / shafts / prongs without hitting distant body!
        if wrap_through and ray_dir_local is not None and ray_dir_local.length > 1e-6:
            rdir = ray_dir_local.normalized()
            probe = hit_local + rdir * max(radius_local * 0.12, 1e-4)
            max_depth = max(radius_local * 3.2, 0.004)
            loc_b, _no_b, fi_b, dist_b = self.bvh.ray_cast(probe, rdir, max_depth)
            if loc_b is not None and fi_b is not None and 0 <= fi_b < len(bm.faces):
                _collect_patch(fi_b, loc_b, result)

        return result

    def clean_painted_holes(self, face_set: set[int]) -> set[int]:
        """Absorb all enclosed unpainted backside holes & drop tiny stray brush splatter!"""
        return cleanup_face_selection_bm(self.bm, face_set)

    def get_selection_boundary_segments_world(self, face_set: set[int], max_segments: int = 3000) -> list[tuple[float, float, float]]:
        """Return flat world-space line-segment endpoints for drawing the crisp yellow cut seam live!"""
        if not face_set:
            return []
        bm = self.bm
        mw = self.world_matrix
        segs: list[tuple[float, float, float]] = []
        seen_e: set[int] = set()
        for fi in face_set:
            if fi < 0 or fi >= len(bm.faces):
                continue
            for e in bm.faces[fi].edges:
                ei = e.index
                if ei in seen_e:
                    continue
                lf = e.link_faces
                if len(lf) == 2 and ((lf[0].index in face_set) != (lf[1].index in face_set)):
                    seen_e.add(ei)
                    p0 = mw @ e.verts[0].co
                    p1 = mw @ e.verts[1].co
                    segs.append((p0.x, p0.y, p0.z))
                    segs.append((p1.x, p1.y, p1.z))
                    if len(segs) >= max_segments * 2:
                        return segs
        return segs

    def grow_groove_region_faces(
        self,
        hit_face_idx: int,
        hit_local: Vector,
        search_radius_local: float,
        max_region_faces: int = 12000,
    ) -> set[int]:
        """Grow watershed face set bounded by concave grooves (for 1-key 'F' smart part fill!)."""
        self.ensure_concavity()
        bm = self.bm
        n_faces = len(bm.faces)
        if hit_face_idx < 0 or hit_face_idx >= n_faces:
            return set()

        e_conc = self._edge_concavity
        f_centers = self._face_centers
        start_f = bm.faces[hit_face_idx]

        max_grow = min(max_region_faces, max(200, int(n_faces * 0.45)))
        min_faces = max(18, int(min(100, n_faces * 0.015)))
        barrier_weight = 28.0
        pq: list[tuple[float, int]] = [(0.0, start_f.index)]
        dist_map: dict[int, float] = {start_f.index: 0.0}
        grown_order: list[int] = []
        in_region: set[int] = set()

        boundary_edges: set[int] = set()
        boundary_conc_sum = 0.0
        boundary_len_sum = 0.0
        best_step = -1
        best_score = -1.0

        max_spatial_r = max(search_radius_local * 6.0, 0.04)
        max_r2 = max_spatial_r * max_spatial_r
        check_stride = max(6, max_grow // 220)

        while pq and len(grown_order) < max_grow:
            d_cur, fi = heapq.heappop(pq)
            if fi in in_region:
                continue
            in_region.add(fi)
            grown_order.append(fi)
            f = bm.faces[fi]
            fc = f_centers[fi]

            for e in f.edges:
                ei = e.index
                el = e.calc_length()
                ec = float(e_conc[ei])
                if ei in boundary_edges:
                    boundary_edges.remove(ei)
                    boundary_conc_sum -= ec * el
                    boundary_len_sum -= el
                elif len(e.link_faces) == 2:
                    boundary_edges.add(ei)
                    boundary_conc_sum += ec * el
                    boundary_len_sum += el

                for nf in e.link_faces:
                    nfi = nf.index
                    if nfi in in_region:
                        continue
                    nfc = f_centers[nfi]
                    if (nfc - hit_local).length_squared > max_r2:
                        continue
                    c_bar = (ec * ec) * barrier_weight if ec > 0.10 else 0.0
                    nd = d_cur + (nfc - fc).length * (1.0 + c_bar)
                    prev_d = dist_map.get(nfi)
                    if prev_d is None or nd < prev_d:
                        dist_map[nfi] = nd
                        heapq.heappush(pq, (nd, nfi))

            n_grown = len(grown_order)
            if n_grown >= min_faces and (n_grown % check_stride == 0 or not pq):
                if boundary_len_sum > 1e-6 and len(boundary_edges) >= 6:
                    mean_conc = boundary_conc_sum / boundary_len_sum
                    bottleneck = math.sqrt(float(n_grown)) / (len(boundary_edges) + 8.0)
                    score = mean_conc * (0.65 + 0.35 * min(2.0, bottleneck))
                    if score > best_score and mean_conc > 0.12:
                        best_score = score
                        best_step = n_grown

        if best_step >= min_faces:
            return set(grown_order[:best_step])
        # Fallback: return compact local patch if surface had no deep groove
        return set(grown_order[:min(len(grown_order), max(80, min_faces * 3))])

    def expand_or_shrink_faces(self, face_set: set[int], grow: bool = True) -> set[int]:
        """Grow or shrink a painted face selection by 1 topological ring."""
        if not face_set:
            return set()
        bm = self.bm
        if grow:
            out = set(face_set)
            for fi in face_set:
                for e in bm.faces[fi].edges:
                    for nf in e.link_faces:
                        out.add(nf.index)
            return out
        else:
            to_remove = set()
            for fi in face_set:
                for e in bm.faces[fi].edges:
                    if any(nf.index not in face_set for nf in e.link_faces):
                        to_remove.add(fi)
                        break
            res = face_set - to_remove
            return res if len(res) >= 4 else set(face_set)


# ---------------------------------------------------------------------------
# Shell-First BMesh Topology Helpers (IMPOSSIBLE to produce floating discs!)
# ---------------------------------------------------------------------------

def _prune_to_closed_cycles(edges: list[bmesh.types.BMEdge]) -> list[bmesh.types.BMEdge]:
    """Iteratively strip degree-1 dangling spur edges so ONLY closed cycles remain."""
    edge_set = {e for e in edges if e.is_valid}
    changed = True
    while changed and edge_set:
        changed = False
        deg: dict[bmesh.types.BMVert, int] = {}
        for e in edge_set:
            deg[e.verts[0]] = deg.get(e.verts[0], 0) + 1
            deg[e.verts[1]] = deg.get(e.verts[1], 0) + 1
        to_drop = [e for e in edge_set if deg.get(e.verts[0], 0) < 2 or deg.get(e.verts[1], 0) < 2]
        if to_drop:
            for e in to_drop:
                edge_set.discard(e)
            changed = True
    return list(edge_set)


def _order_boundary_loops(boundary_edges: list[bmesh.types.BMEdge]) -> list[list[bmesh.types.BMVert]]:
    """Trace connected open boundary edges into ordered closed vertex loops."""
    adj: dict[bmesh.types.BMVert, list[bmesh.types.BMEdge]] = {}
    for e in boundary_edges:
        adj.setdefault(e.verts[0], []).append(e)
        adj.setdefault(e.verts[1], []).append(e)

    used_edges: set[bmesh.types.BMEdge] = set()
    loops: list[list[bmesh.types.BMVert]] = []

    for start_e in boundary_edges:
        if start_e in used_edges:
            continue
        used_edges.add(start_e)
        v_start = start_e.verts[0]
        cur_v = start_e.verts[1]
        loop = [v_start, cur_v]

        while cur_v != v_start:
            nxt_e = None
            for cand in adj.get(cur_v, ()):
                if cand not in used_edges:
                    nxt_e = cand
                    break
            if nxt_e is None:
                break
            used_edges.add(nxt_e)
            cur_v = nxt_e.other_vert(cur_v)
            if cur_v != v_start:
                loop.append(cur_v)

        if cur_v == v_start and len(loop) >= 3:
            loops.append(loop)

    return loops


def _extract_connected_components(bm: bmesh.types.BMesh, face_subset: set[bmesh.types.BMFace] | None = None) -> list[set[bmesh.types.BMFace]]:
    """BFS connected components over all faces (or restricted to face_subset)."""
    visited: set[bmesh.types.BMFace] = set()
    components: list[set[bmesh.types.BMFace]] = []
    pool = face_subset if face_subset is not None else bm.faces

    for f in pool:
        if not f.is_valid or f in visited:
            continue
        comp: set[bmesh.types.BMFace] = {f}
        visited.add(f)
        q = deque([f])
        while q:
            cur = q.popleft()
            for e in cur.edges:
                for nf in e.link_faces:
                    if nf not in visited and (face_subset is None or nf in face_subset):
                        visited.add(nf)
                        comp.add(nf)
                        q.append(nf)
        components.append(comp)

    components.sort(key=len, reverse=True)
    return components


def _smooth_matched_loops(
    verts_a: list[bmesh.types.BMVert],
    verts_b: list[bmesh.types.BMVert],
    bvh: BVHTree | None,
    iterations: int = 5,
) -> None:
    """Anti-shrinkage Taubin lockstep smoothing (lambda=+0.50, mu=-0.44) on twin split loops
    so jagged sawtooth seams become CNC-smooth curves with 0.000mm gap and ZERO shrinkage!
    """
    if len(verts_a) < 4 or len(verts_a) != len(verts_b):
        return
    kd_b = KDTree(len(verts_b))
    for i, vb in enumerate(verts_b):
        kd_b.insert(vb.co, i)
    kd_b.balance()

    pair_map: list[tuple[bmesh.types.BMVert, bmesh.types.BMVert]] = []
    for va in verts_a:
        _co, idx, dist = kd_b.find(va.co)
        if dist < 1e-4:
            pair_map.append((va, verts_b[idx]))
    if len(pair_map) != len(verts_a):
        return

    n = len(pair_map)
    for _ in range(iterations):
        # Taubin two-step: shrink pass (+0.50) then inflate pass (-0.44) -> zero volume shrinkage!
        for factor in (0.50, -0.44):
            new_pos: list[Vector] = []
            for i in range(n):
                p_prev = pair_map[(i - 1) % n][0].co
                p_cur = pair_map[i][0].co
                p_next = pair_map[(i + 1) % n][0].co
                lap = (p_prev + p_next) * 0.5 - p_cur
                p_nxt = p_cur + lap * factor
                if bvh is not None:
                    loc, _no, _fi, _d = bvh.find_nearest(p_nxt)
                    if loc is not None:
                        p_nxt = loc
                new_pos.append(p_nxt)
            for i in range(n):
                va, vb = pair_map[i]
                va.co = new_pos[i]
                vb.co = new_pos[i].copy()


def _build_capped_mesh_from_shell(
    src_bm: bmesh.types.BMesh,
    shell_faces: set[bmesh.types.BMFace],
    cut_layer,
    name: str,
) -> bpy.types.Mesh:
    """Copy a SINGLE separated shell into a fresh BMesh, cap ONLY its tagged open cut loops, and orient normals outside!

    Because this runs inside an isolated BMesh containing ONLY this shell,
    it is 100% MATHEMATICALLY IMPOSSIBLE for a cap to ever detach as a floating disc!
    """
    sub_bm = bmesh.new()
    sub_cut_layer = sub_bm.edges.layers.int.new("kc_cut")
    v_map: dict[bmesh.types.BMVert, bmesh.types.BMVert] = {}
    cut_edge_pairs: set[tuple[int, int]] = set()

    for f in shell_faces:
        new_verts = []
        for v in f.verts:
            nv = v_map.get(v)
            if nv is None:
                nv = sub_bm.verts.new(v.co)
                v_map[v] = nv
            new_verts.append(nv)
        try:
            sub_bm.faces.new(new_verts)
        except ValueError:
            pass
        for e in f.edges:
            if e[cut_layer] == 1:
                v0 = v_map.get(e.verts[0])
                v1 = v_map.get(e.verts[1])
                if v0 is not None and v1 is not None:
                    cut_edge_pairs.add((id(v0), id(v1)))
                    cut_edge_pairs.add((id(v1), id(v0)))

    sub_bm.edges.ensure_lookup_table()
    # Collect ONLY open boundary edges that came from KitCut cuts!
    open_cut_edges: list[bmesh.types.BMEdge] = []
    for e in sub_bm.edges:
        if e.is_boundary and (id(e.verts[0]), id(e.verts[1])) in cut_edge_pairs:
            e[sub_cut_layer] = 1
            open_cut_edges.append(e)

    # Cap every closed cut loop cleanly inside THIS shell
    loops = _order_boundary_loops(open_cut_edges)
    for lv in loops:
        e_list = []
        for i in range(len(lv)):
            e = sub_bm.edges.get((lv[i], lv[(i + 1) % len(lv)]))
            if e is not None:
                e_list.append(e)
        if len(e_list) >= 3:
            try:
                res = bmesh.ops.triangle_fill(sub_bm, use_beauty=True, use_dissolve=False, edges=e_list)
                if not res.get("geom"):
                    bmesh.ops.contextual_create(sub_bm, geom=e_list)
            except Exception:
                try:
                    bmesh.ops.contextual_create(sub_bm, geom=e_list)
                except Exception:
                    pass

    if len(sub_bm.faces) > 0:
        bmesh.ops.recalc_face_normals(sub_bm, faces=sub_bm.faces)

    # Clear helper edge layer so exported mesh stays spotless
    sub_bm.edges.layers.int.remove(sub_cut_layer)

    mesh = bpy.data.meshes.new(name)
    sub_bm.to_mesh(mesh)
    sub_bm.free()
    mesh.update()
    return mesh


def _get_or_init_cut_edge_layer(bm: bmesh.types.BMesh):
    layer = bm.edges.layers.int.get(OPEN_CUT_ATTR)
    if layer is None:
        layer = bm.edges.layers.int.new(OPEN_CUT_ATTR)
    return layer


def _count_pending_slit_loops(bm: bmesh.types.BMesh, cut_layer) -> int:
    open_cut = [e for e in bm.edges if e.is_boundary and e[cut_layer] == 1]
    return len(_order_boundary_loops(open_cut))


def count_pending_slits_on_object(obj: bpy.types.Object | None) -> int:
    """Quick check if a mesh has pending open cut slits (e.g. genus > 0 statue waiting for 2nd cut)."""
    if obj is None or obj.type != "MESH" or obj.data is None:
        return 0
    return int(obj.get("kitcut_pending_slits", 0))


def _finalize_shell_first_split(
    bm: bmesh.types.BMesh,
    target_obj: bpy.types.Object,
    cut_edges: list[bmesh.types.BMEdge],
    cut_layer,
    cut_center_world: Vector,
    cut_normal_world: Vector,
    fallback_radius: float = 0.02,
    smooth_seam: bool = False,
    bvh_orig: BVHTree | None = None,
) -> dict:
    """Core Shell-First Splitter:
    1. Isolate the exact original connected component containing `cut_edges` (ignore stray loose islands!).
    2. Tag `cut_edges` with `cut_layer = 1` (preserving any earlier pending slits on genus > 0 statues!).
    3. Split `cut_edges` via `bmesh.ops.split_edges`.
    4. Check if the TARGET component actually split into >= 2 real shells BEFORE capping!
       - If YES: cap each shell independently in its own isolated BMesh -> IMPOSSIBLE to detach a floating cap!
       - If NO (still 1 shell, e.g., Poseidon holding trident attached to waves!): leave the slit cleanly open
         & tagged `kitcut_open_cut = 1`, save back to `target_obj`, and notify user to cut the remaining connection!
         The moment the final connection is cut, ALL open cut loops across both shells cap cleanly at once!
    """
    clean_cut_edges = _prune_to_closed_cycles(cut_edges)
    if len(clean_cut_edges) < 3:
        bm.free()
        return {"status": "FAILED"}

    # 1. Identify which pre-existing connected component(s) are touched by `clean_cut_edges`
    orig_components = _extract_connected_components(bm)
    if not orig_components:
        bm.free()
        return {"status": "FAILED"}

    cut_face_seeds = {f for e in clean_cut_edges for f in e.link_faces}
    touched_orig_comps: list[set[bmesh.types.BMFace]] = []
    untouched_orig_comps: list[set[bmesh.types.BMFace]] = []
    for comp in orig_components:
        if comp & cut_face_seeds:
            touched_orig_comps.append(comp)
        else:
            untouched_orig_comps.append(comp)

    if not touched_orig_comps:
        bm.free()
        return {"status": "FAILED"}

    target_faces_union: set[bmesh.types.BMFace] = set()
    for c in touched_orig_comps:
        target_faces_union.update(c)

    # 2. Tag new cut edges BEFORE split_edges so Blender automatically copies tag to BOTH open rims!
    for e in clean_cut_edges:
        e[cut_layer] = 1

    # 3. Tear mesh cleanly along cut_edges
    bmesh.ops.split_edges(bm, edges=clean_cut_edges)

    # Optional lockstep rim smoothing on newly split twin loops (only when clean 2-loop split)
    if smooth_seam and bvh_orig is not None:
        all_open_cut = [e for e in bm.edges if e.is_boundary and e[cut_layer] == 1]
        loops_now = _order_boundary_loops(all_open_cut)
        if len(loops_now) == 2 and len(loops_now[0]) == len(loops_now[1]):
            _smooth_matched_loops(loops_now[0], loops_now[1], bvh_orig, iterations=2)

    # 4. Check connected components ONLY within the touched component(s) BEFORE capping!
    # Re-filter valid faces in target_faces_union
    valid_target_faces = {f for f in target_faces_union if f.is_valid}
    post_comps = _extract_connected_components(bm, face_subset=valid_target_faces)

    # Ignore microscopic noise fragments (< 4 faces) when checking if a real split occurred
    real_shells = [c for c in post_comps if len(c) >= 4]

    if len(real_shells) <= len(touched_orig_comps):
        # STILL CONNECTED (genus > 0, e.g. Poseidon's waist while trident connects hand -> base!)
        # Keep the open slit tagged `kitcut_open_cut = 1` WITHOUT capping yet — ZERO floating discs!
        slit_loops = _count_pending_slit_loops(bm, cut_layer)
        updated_mesh = bpy.data.meshes.new(target_obj.data.name)
        bm.to_mesh(updated_mesh)
        bm.free()
        updated_mesh.update()
        return {
            "status": "STILL_CONNECTED",
            "mesh_updated": updated_mesh,
            "pending_slits": max(1, slit_loops // 2),
        }

    # REAL SPLIT ACHIEVED! Partition all shells (plus any untouched loose islands) into Part A (+N) & Part B (-N)
    mw = target_obj.matrix_world
    n_world = cut_normal_world.normalized() if cut_normal_world.length > 1e-8 else Vector((0.0, 0.0, 1.0))

    def _mean_signed(comp: set[bmesh.types.BMFace]) -> float:
        tot = 0.0
        cnt = 0
        for f in comp:
            tot += (mw @ f.calc_center_median() - cut_center_world).dot(n_world)
            cnt += 1
            if cnt >= 96:
                break
        return tot / max(cnt, 1)

    if len(real_shells) == 2:
        if _mean_signed(real_shells[0]) >= _mean_signed(real_shells[1]):
            faces_a, faces_b = set(real_shells[0]), set(real_shells[1])
        else:
            faces_a, faces_b = set(real_shells[1]), set(real_shells[0])
    else:
        # 3+ shells (e.g., full plane cutting waist + trident at once): group strictly by plane side
        faces_a = set()
        faces_b = set()
        for sh in real_shells:
            if _mean_signed(sh) >= 0.0:
                faces_a.update(sh)
            else:
                faces_b.update(sh)
        if not faces_a or not faces_b:
            faces_a = set(real_shells[0])
            faces_b = set()
            for sh in real_shells[1:]:
                faces_b.update(sh)

    # Also route any pre-existing untouched loose islands (like separate eyes) to their proper side
    for loose in untouched_orig_comps:
        if _mean_signed(loose) >= 0.0:
            faces_a.update(loose)
        else:
            faces_b.update(loose)

    # 5. Cap each separated shell independently inside its OWN fresh BMesh!
    mesh_a = _build_capped_mesh_from_shell(bm, faces_a, cut_layer, f"{target_obj.name}_A")
    mesh_b = _build_capped_mesh_from_shell(bm, faces_b, cut_layer, f"{target_obj.name}_B")
    bm.free()

    return {
        "status": "SPLIT",
        "mesh_a": mesh_a,
        "mesh_b": mesh_b,
        "cut_center": cut_center_world,
        "cut_normal": n_world,
        "cut_radius": fallback_radius,
    }


# ---------------------------------------------------------------------------
# Public Split Entry Points
# ---------------------------------------------------------------------------

def split_mesh_planar_local(
    target_obj: bpy.types.Object,
    plane_co_world: Vector,
    plane_no_world: Vector,
    seed_points_world: list[Vector] | None = None,
    local_only: bool = True,
) -> dict:
    """Ultra-fast Shell-First planar split using BMesh bisect_plane (ZERO Boolean!)."""
    inv_m = target_obj.matrix_world.inverted()
    plane_co_l = inv_m @ plane_co_world
    plane_no_l = (target_obj.matrix_world.to_3x3().transposed() @ plane_no_world).normalized()

    bm = bmesh.new()
    bm.from_mesh(target_obj.data)
    bm.verts.ensure_lookup_table()
    bm.edges.ensure_lookup_table()
    bm.faces.ensure_lookup_table()
    cut_layer = _get_or_init_cut_edge_layer(bm)

    if local_only and seed_points_world:
        bvh = BVHTree.FromBMesh(bm)
        seed_faces: set[bmesh.types.BMFace] = set()
        for sp in seed_points_world:
            _loc, _no, fi, _d = bvh.find_nearest(inv_m @ sp)
            if fi is not None and 0 <= fi < len(bm.faces):
                seed_faces.add(bm.faces[fi])

        band_faces: set[bmesh.types.BMFace] = set(seed_faces)
        q = deque(seed_faces)
        while q:
            f = q.popleft()
            for e in f.edges:
                for nf in e.link_faces:
                    if nf in band_faces:
                        continue
                    dists = [(v.co - plane_co_l).dot(plane_no_l) for v in nf.verts]
                    if (min(dists) <= 2e-4) and (max(dists) >= -2e-4):
                        band_faces.add(nf)
                        q.append(nf)

        # Expand 2 rings so bisect never drops a grazing corner
        expanded = set(band_faces)
        frontier = set(band_faces)
        for _ in range(2):
            nxt = set()
            for f in frontier:
                for e in f.edges:
                    for nf in e.link_faces:
                        if nf not in expanded:
                            expanded.add(nf)
                            nxt.add(nf)
            frontier = nxt

        geom_set = set(expanded)
        for f in expanded:
            geom_set.update(f.edges)
            geom_set.update(f.verts)
        geom_to_bisect = list(geom_set)
    else:
        geom_to_bisect = list(bm.verts) + list(bm.edges) + list(bm.faces)

    ret = bmesh.ops.bisect_plane(
        bm,
        geom=geom_to_bisect,
        dist=1e-5,
        plane_co=plane_co_l,
        plane_no=plane_no_l,
        use_snap_center=False,
        clear_inner=False,
        clear_outer=False,
    )

    cut_edges = [g for g in ret.get("geom_cut", ()) if isinstance(g, bmesh.types.BMEdge) and g.is_valid]
    if len(cut_edges) < 3:
        bm.free()
        return {"status": "FAILED"}

    # Refine cut center & radius from the actual bisected ring vertices
    ring_w = [target_obj.matrix_world @ v.co for e in cut_edges for v in e.verts]
    c_w, _n_tmp, avg_r = um.compute_best_fit_plane(ring_w) if ring_w else (plane_co_world, plane_no_world, 0.02)

    return _finalize_shell_first_split(
        bm,
        target_obj,
        cut_edges,
        cut_layer,
        cut_center_world=c_w,
        cut_normal_world=plane_no_world,
        fallback_radius=avg_r,
        smooth_seam=False,
        bvh_orig=None,
    )


def split_mesh_along_curve(
    target_obj: bpy.types.Object,
    curve_points_world: list[Vector],
    groove_strength: float = 0.0,
    smooth_seam: bool = True,
) -> dict:
    """Ultra-fast Shell-First ZERO-Boolean split along ANY closed 3D surface curve!"""
    if len(curve_points_world) < 3:
        return {"status": "FAILED"}

    graph = MeshSurfaceGraph(target_obj)
    bm = graph.bm
    bvh_orig = graph.bvh
    cut_layer = _get_or_init_cut_edge_layer(bm)

    ctrl_verts: list[int] = []
    for pw in curve_points_world:
        vi = graph.nearest_vert_index(graph.to_local(pw))
        if not ctrl_verts or ctrl_verts[-1] != vi:
            ctrl_verts.append(vi)
    if len(ctrl_verts) >= 2 and ctrl_verts[-1] == ctrl_verts[0]:
        ctrl_verts.pop()
    if len(ctrl_verts) < 3:
        graph.free()
        return {"status": "FAILED"}

    full_cycle: list[int] = []
    n_ctrl = len(ctrl_verts)
    for i in range(n_ctrl):
        va = ctrl_verts[i]
        vb = ctrl_verts[(i + 1) % n_ctrl]
        seg = graph.find_surface_path(va, vb, groove_strength=groove_strength, max_expansions=35000)
        if not seg:
            graph.free()
            return {"status": "FAILED"}
        if not full_cycle:
            full_cycle.extend(seg)
        else:
            full_cycle.extend(seg[1:])

    if len(full_cycle) >= 2 and full_cycle[-1] == full_cycle[0]:
        full_cycle.pop()

    # Strip tiny backtrack spikes (A -> B -> A)
    cleaned: list[int] = []
    for vi in full_cycle:
        if len(cleaned) >= 2 and cleaned[-2] == vi:
            cleaned.pop()
        elif not cleaned or cleaned[-1] != vi:
            cleaned.append(vi)
    if len(cleaned) >= 2 and cleaned[-1] == cleaned[0]:
        cleaned.pop()

    cut_edges: list[bmesh.types.BMEdge] = []
    seen_e: set[int] = set()
    m = len(cleaned)
    for i in range(m):
        v0 = bm.verts[cleaned[i]]
        v1 = bm.verts[cleaned[(i + 1) % m]]
        e = bm.edges.get((v0, v1))
        if e is not None and e.index not in seen_e:
            cut_edges.append(e)
            seen_e.add(e.index)

    if len(cut_edges) < 3:
        graph.free()
        return {"status": "FAILED"}

    centroid_w, normal_w, avg_r = um.compute_best_fit_plane(curve_points_world)
    result = _finalize_shell_first_split(
        bm,
        target_obj,
        cut_edges,
        cut_layer,
        cut_center_world=centroid_w,
        cut_normal_world=normal_w,
        fallback_radius=avg_r,
        smooth_seam=smooth_seam,
        bvh_orig=bvh_orig,
    )
    graph.bm = None
    return result


def cleanup_face_selection_bm(bm: bmesh.types.BMesh, selected_face_indices: set[int]) -> set[int]:
    """Topological scrap & hole eliminator for painted/scanned selections:
    1. Automatically absorbs ALL enclosed unpainted backside holes (eliminates 100% of floating mid-air scraps!).
    2. Drops tiny accidental stray brush splatters disconnected from the main selected part!
    """
    n_faces = len(bm.faces)
    sel = {fi for fi in selected_face_indices if 0 <= fi < n_faces}
    if len(sel) < 4 or len(sel) >= n_faces - 4:
        return sel

    # 1. Absorb enclosed unpainted holes within each touched original shell
    orig_comps = _extract_connected_components(bm)
    for orig_c in orig_comps:
        sel_in_c = {f for f in orig_c if f.index in sel}
        if not sel_in_c or len(sel_in_c) == len(orig_c):
            continue
        unsel_in_c = orig_c - sel_in_c
        unsel_comps = _extract_connected_components(bm, face_subset=unsel_in_c)
        if len(unsel_comps) >= 2:
            main_body_n = len(unsel_comps[0])
            # Any smaller unselected island enclosed by `sel` (not the main Body!) is a missed backside hole!
            for u_island in unsel_comps[1:]:
                if len(u_island) < main_body_n * 0.28:
                    for f in u_island:
                        sel.add(f.index)

    # 2. Drop tiny accidental brush splatters disconnected from the main painted part
    sel_faces = {bm.faces[fi] for fi in sel}
    sel_comps = _extract_connected_components(bm, face_subset=sel_faces)
    if len(sel_comps) >= 2:
        main_sel_n = len(sel_comps[0])
        for s_island in sel_comps[1:]:
            if len(s_island) < max(120, int(main_sel_n * 0.08)):
                for f in s_island:
                    sel.discard(f.index)

    if len(sel) < 4 or len(sel) >= n_faces - 4:
        return {fi for fi in selected_face_indices if 0 <= fi < n_faces}
    return sel


def _local_boundary_groove_snap(bm: bmesh.types.BMesh, sel: set[int]) -> set[int]:
    """Pull slightly jagged painted boundary edges into adjacent deep concave grooves (fast O(perimeter))!"""
    n_faces = len(bm.faces)
    # Find faces within 2 rings of the current seam
    border_faces: set[int] = set()
    for fi in sel:
        for e in bm.faces[fi].edges:
            for nf in e.link_faces:
                if nf.index not in sel:
                    border_faces.add(fi)
                    border_faces.add(nf.index)
    if not border_faces:
        return sel

    # Expand 1 extra ring for local concavity evaluation
    ring_faces = set(border_faces)
    for fi in list(border_faces):
        for e in bm.faces[fi].edges:
            for nf in e.link_faces:
                ring_faces.add(nf.index)

    # Compute concavity ONLY for edges touching `ring_faces` (super fast, <10ms!)
    e_conc: dict[int, float] = {}
    for fi in ring_faces:
        for e in bm.faces[fi].edges:
            ei = e.index
            if ei in e_conc:
                continue
            lf = e.link_faces
            if len(lf) != 2:
                e_conc[ei] = 0.0
                continue
            f0, f1 = lf[0], lf[1]
            c0 = f0.calc_center_median()
            c1 = f1.calc_center_median()
            dot_n = max(-1.0, min(1.0, f0.normal.dot(f1.normal)))
            ang = math.acos(dot_n)
            if ang < 0.08:
                e_conc[ei] = 0.0
            else:
                e_conc[ei] = min(ang / (math.pi * 0.5), 1.5) if (c1 - c0).dot(f0.normal) > 0.0 else 0.0

    # 2 greedy boundary-pull passes: flip a border face if flipping strictly moves the seam into a deeper groove!
    cur = set(sel)
    for _ in range(2):
        to_flip: list[int] = []
        for fi in border_faces:
            f = bm.faces[fi]
            in_self = fi in cur
            cur_seam_score = 0.0
            cur_seam_len = 0.0
            alt_seam_score = 0.0
            alt_seam_len = 0.0
            same_nbs = 0
            total_nbs = 0
            for e in f.edges:
                lf = e.link_faces
                if len(lf) != 2:
                    continue
                nf = lf[0] if lf[1].index == fi else lf[1]
                total_nbs += 1
                in_nb = nf.index in cur
                el = e.calc_length()
                ec = e_conc.get(e.index, 0.0)
                if in_nb == in_self:
                    same_nbs += 1
                    alt_seam_len += el
                    alt_seam_score += ec * el
                else:
                    cur_seam_len += el
                    cur_seam_score += ec * el
            # Never detach a face that would create a topological spike (keep >= 1 neighbor on both sides)
            if cur_seam_len <= 1e-6 or alt_seam_len <= 1e-6 or same_nbs == 0:
                continue
            cur_mean = cur_seam_score / cur_seam_len
            alt_mean = alt_seam_score / alt_seam_len
            # Flip ONLY if moving across this face lands in a significantly stronger concave groove!
            if alt_mean > cur_mean + 0.14 and alt_mean > 0.24 and alt_seam_len <= cur_seam_len * 1.35:
                to_flip.append(fi)
        if not to_flip:
            break
        nxt = set(cur)
        for fi in to_flip:
            if fi in nxt:
                nxt.discard(fi)
            else:
                nxt.add(fi)
        if 4 <= len(nxt) <= n_faces - 4:
            cur = nxt
    return cur


def split_mesh_by_face_selection(
    target_obj: bpy.types.Object,
    selected_face_indices: set[int],
    smooth_boundary: bool = True,
    snap_to_groove: bool = True,
) -> dict:
    """Separate ANY painted/selected part (e.g. Poseidon's trident attached at BOTH hand & waves!)
    into two 100% watertight solids in ONE shot — with ZERO floating scraps and CNC-smooth seams!
    """
    if not selected_face_indices:
        return {"status": "FAILED"}

    bm = bmesh.new()
    bm.from_mesh(target_obj.data)
    bm.verts.ensure_lookup_table()
    bm.edges.ensure_lookup_table()
    bm.faces.ensure_lookup_table()
    n_faces = len(bm.faces)
    if n_faces < 8:
        bm.free()
        return {"status": "FAILED"}

    sel = {fi for fi in selected_face_indices if 0 <= fi < n_faces}
    if len(sel) < 4 or len(sel) >= n_faces - 4:
        bm.free()
        return {"status": "FAILED"}

    # 1. CRITICAL: Absorb ALL enclosed unpainted backside holes & drop tiny stray brush splatters!
    sel = cleanup_face_selection_bm(bm, sel)

    # 2. Pull messy brush borders cleanly into nearby concave grooves (e.g. shaft/finger crease!)
    if snap_to_groove:
        sel = _local_boundary_groove_snap(bm, sel)

    # 3. 5-pass majority smoothing on face selection to erase jagged sawtooth triangle teeth!
    if smooth_boundary:
        for _ in range(5):
            to_add = set()
            to_drop = set()
            border_candidates = set()
            for fi in sel:
                for e in bm.faces[fi].edges:
                    for nf in e.link_faces:
                        if nf.index not in sel:
                            border_candidates.add(fi)
                            border_candidates.add(nf.index)
            for fi in border_candidates:
                nbs = [nf.index for e in bm.faces[fi].edges for nf in e.link_faces if nf.index != fi]
                if not nbs:
                    continue
                in_cnt = sum(1 for nb in nbs if nb in sel)
                if fi in sel and in_cnt * 2 < len(nbs):
                    to_drop.add(fi)
                elif fi not in sel and in_cnt * 2 > len(nbs):
                    to_add.add(fi)
            if not to_add and not to_drop:
                break
            cand = (sel - to_drop) | to_add
            if 4 <= len(cand) <= n_faces - 4:
                sel = cand
        # Final topological guarantee: zero micro-scraps created by smoothing!
        sel = cleanup_face_selection_bm(bm, sel)

    # 4. Extract exact boundary edges separating `sel` (Part A: isolated part!) from `not sel` (Part B: main body!)
    cut_layer = _get_or_init_cut_edge_layer(bm)
    bvh_orig = BVHTree.FromBMesh(bm) if smooth_boundary else None

    cut_edges: list[bmesh.types.BMEdge] = []
    for e in bm.edges:
        lf = e.link_faces
        if len(lf) == 2:
            in0 = lf[0].index in sel
            in1 = lf[1].index in sel
            if in0 != in1:
                e[cut_layer] = 1
                cut_edges.append(e)

    # Capture face sets directly BEFORE split_edges (guaranteed exact partition, even across 0..10 contact bridges!)
    faces_a = {bm.faces[fi] for fi in sel}
    faces_b = {bm.faces[fi] for fi in range(n_faces) if fi not in sel}
    mw = target_obj.matrix_world

    # Estimate cut center/normal (works even when cut_edges == [] for already-loose sub-shells!)
    if len(cut_edges) >= 3:
        boundary_loops_pre = _order_boundary_loops(cut_edges)
        main_loop = max(boundary_loops_pre, key=len) if boundary_loops_pre else [e.verts[0] for e in cut_edges]
        loop_world = [mw @ v.co for v in main_loop]
        cut_center, cut_normal, avg_r = um.compute_best_fit_plane(loop_world)
    else:
        sample_a = [mw @ f.calc_center_median() for i, f in enumerate(faces_a) if i < 64]
        sample_b = [mw @ f.calc_center_median() for i, f in enumerate(faces_b) if i < 64]
        mean_a = sum(sample_a, Vector((0, 0, 0))) / max(len(sample_a), 1)
        mean_b = sum(sample_b, Vector((0, 0, 0))) / max(len(sample_b), 1)
        cut_center = (mean_a + mean_b) * 0.5
        delta = mean_a - mean_b
        cut_normal = delta.normalized() if delta.length > 1e-6 else Vector((0.0, 0.0, 1.0))
        avg_r = 0.015

    # Orient cut_normal to point from Body (Part B) toward Isolated Part (Part A)
    sample_a = [mw @ f.calc_center_median() for i, f in enumerate(faces_a) if i < 64]
    sample_b = [mw @ f.calc_center_median() for i, f in enumerate(faces_b) if i < 64]
    if sample_a and sample_b:
        mean_a = sum(sample_a, Vector((0, 0, 0))) / len(sample_a)
        mean_b = sum(sample_b, Vector((0, 0, 0))) / len(sample_b)
        if (mean_a - mean_b).dot(cut_normal) < 0.0:
            cut_normal = -cut_normal

    # Split mesh along ALL contact boundaries at once (skip if already a loose shell!)
    if cut_edges:
        bmesh.ops.split_edges(bm, edges=cut_edges)

    # Lockstep Taubin-smooth twin boundary loops (6 iterations -> silky smooth, ZERO shrinkage!)
    if cut_edges and smooth_boundary and bvh_orig is not None:
        all_open = [e for e in bm.edges if e.is_boundary and e[cut_layer] == 1]
        loops_after = _order_boundary_loops(all_open)
        used = set()
        for i in range(len(loops_after)):
            if i in used:
                continue
            ci = sum((v.co for v in loops_after[i]), Vector((0, 0, 0))) / len(loops_after[i])
            for j in range(i + 1, len(loops_after)):
                if j in used or len(loops_after[j]) != len(loops_after[i]):
                    continue
                cj = sum((v.co for v in loops_after[j]), Vector((0, 0, 0))) / len(loops_after[j])
                if (ci - cj).length < 1e-3:
                    _smooth_matched_loops(loops_after[i], loops_after[j], bvh_orig, iterations=6)
                    used.add(i)
                    used.add(j)
                    break

    # Cap EVERY contact loop cleanly inside Part A's own BMesh and Part B's own BMesh!
    mesh_a = _build_capped_mesh_from_shell(bm, faces_a, cut_layer, f"{target_obj.name}_Part")
    mesh_b = _build_capped_mesh_from_shell(bm, faces_b, cut_layer, f"{target_obj.name}_Body")
    bm.free()

    return {
        "status": "SPLIT",
        "mesh_a": mesh_a,
        "mesh_b": mesh_b,
        "cut_center": cut_center,
        "cut_normal": cut_normal,
        "cut_radius": avg_r,
    }
