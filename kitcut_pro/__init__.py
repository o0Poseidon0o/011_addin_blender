# SPDX-License-Identifier: GPL-3.0-or-later
"""KitCut Pro v2.0 — Ultra-fast BMesh 3D cutting, Loop Wrap, Groove Scan, Pin/Socket joints & Batch STL export."""

from __future__ import annotations

bl_info = {
    "name": "KitCut Pro",
    "author": "KitCut Pro Developers",
    "version": (2, 4, 0),
    "blender": (4, 2, 0),
    "location": "View3D > Sidebar (N) > KitCut",
    "description": "Ultra-fast BMesh 3D cutting (Points, Loop Wrap, Groove Scan), AI mesh decimation, 4-type joints & batch STL export.",
    "category": "Mesh",
}

from . import ops_cut, ops_export, ops_joints, ops_prep, properties, ui

MODULES = (
    properties,
    ops_prep,
    ops_cut,
    ops_joints,
    ops_export,
    ui,
)


def register() -> None:
    for mod in MODULES:
        mod.register()


def unregister() -> None:
    for mod in reversed(MODULES):
        mod.unregister()
