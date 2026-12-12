"""Validated 7-DoF robot URDF and peg/fixture mesh assets for PROBE-1 3D Benchmark v0.1.

Strictly independent of `simulation/tacsl_harness.py` (four-finger grasp harness).
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import math
from typing import Dict, List, Tuple
import xml.etree.ElementTree as ET


@dataclass(frozen=True)
class PegFixtureGeometrySpec:
    peg_length_m: float = 0.060
    peg_diameter_m: float = 0.020
    hole_depth_m: float = 0.035
    clearance_mm: float = 0.45
    radial_segments: int = 24
    isaac_lab_version: str = "2.3"
    isaac_sim_version: str = "5.1"

    @property
    def peg_radius_m(self) -> float:
        return self.peg_diameter_m * 0.5

    @property
    def hole_radius_m(self) -> float:
        return self.peg_radius_m + (self.clearance_mm * 1e-3)


def build_7dof_peg_robot_urdf(*, peg_length_m: float = 0.060, peg_diameter_m: float = 0.020) -> str:
    """Generates a deterministic 7-DoF articulated manipulator URDF with attached peg link."""
    link_lengths = [0.333, 0.0, 0.316, 0.0825, 0.384, 0.0, 0.107]
    joint_axes = ["0 0 1", "0 1 0", "0 0 1", "0 -1 0", "0 0 1", "0 1 0", "0 0 1"]
    lines = ['<?xml version="1.0"?>', '<robot name="probe1_7dof_peg_arm">', '  <link name="base_link">',
             '    <inertial><mass value="4.0"/><origin xyz="0 0 0.05"/><inertia ixx="0.02" ixy="0" ixz="0" iyy="0.02" iyz="0" izz="0.02"/></inertial>',
             '    <collision><geometry><cylinder radius="0.06" length="0.10"/></geometry></collision>',
             '  </link>']
    prev = "base_link"
    for idx in range(7):
        lname = f"link_{idx + 1}"
        jname = f"joint_{idx + 1}"
        z_off = link_lengths[idx]
        lines.extend([
            f'  <joint name="{jname}" type="revolute">',
            f'    <parent link="{prev}"/>',
            f'    <child link="{lname}"/>',
            f'    <origin xyz="0 0 {z_off:.4f}" rpy="0 0 0"/>',
            f'    <axis xyz="{joint_axes[idx]}"/>',
            '    <limit lower="-2.8973" upper="2.8973" effort="87.0" velocity="2.175"/>',
            '  </joint>',
            f'  <link name="{lname}">',
            '    <inertial><mass value="1.5"/><origin xyz="0 0 0"/><inertia ixx="0.01" ixy="0" ixz="0" iyy="0.01" iyz="0" izz="0.01"/></inertial>',
            '    <collision><geometry><cylinder radius="0.04" length="0.12"/></geometry></collision>',
            '  </link>',
        ])
        prev = lname

    # End-effector flange + rigid peg tool
    peg_r = peg_diameter_m * 0.5
    lines.extend([
        '  <joint name="ee_flange_joint" type="fixed">',
        f'    <parent link="{prev}"/>',
        '    <child link="ee_flange"/>',
        '    <origin xyz="0 0 0.04" rpy="0 0 0"/>',
        '  </joint>',
        '  <link name="ee_flange">',
        '    <inertial><mass value="0.35"/><origin xyz="0 0 0"/><inertia ixx="0.001" ixy="0" ixz="0" iyy="0.001" iyz="0" izz="0.001"/></inertial>',
        '    <collision><geometry><cylinder radius="0.035" length="0.02"/></geometry></collision>',
        '  </link>',
        '  <joint name="peg_mount_joint" type="fixed">',
        '    <parent link="ee_flange"/>',
        '    <child link="peg_link"/>',
        f'    <origin xyz="0 0 {peg_length_m * 0.5:.4f}" rpy="0 0 0"/>',
        '  </joint>',
        '  <link name="peg_link">',
        '    <inertial><mass value="0.35"/><origin xyz="0 0 0"/><inertia ixx="0.0005" ixy="0" ixz="0" iyy="0.0005" iyz="0" izz="0.0002"/></inertial>',
        f'    <visual><geometry><cylinder radius="{peg_r:.5f}" length="{peg_length_m:.5f}"/></geometry></visual>',
        f'    <collision><geometry><cylinder radius="{peg_r:.5f}" length="{peg_length_m:.5f}"/></geometry></collision>',
        '  </link>',
        '</robot>',
    ])
    return "\n".join(lines) + "\n"


def validate_urdf_structure(urdf_xml: str) -> Dict[str, object]:
    """Validates 7-DoF robot URDF structure, revolute joints, limits, and peg link."""
    root = ET.fromstring(urdf_xml)
    if root.tag != "robot":
        raise ValueError(f"Expected <robot> root, got <{root.tag}>.")
    links = {el.attrib["name"] for el in root.findall("link") if "name" in el.attrib}
    joints = root.findall("joint")
    revolute = [j for j in joints if j.attrib.get("type") == "revolute"]
    if len(revolute) != 7:
        raise ValueError(f"Expected 7 revolute joints, found {len(revolute)}.")
    if "peg_link" not in links or "ee_flange" not in links or "base_link" not in links:
        raise ValueError("Missing required base_link, ee_flange, or peg_link.")
    for j in revolute:
        if j.find("limit") is None or j.find("axis") is None:
            raise ValueError(f"Revolute joint {j.attrib.get('name')} missing limit or axis.")
    return {
        "valid": True,
        "robot_name": root.attrib.get("name"),
        "num_links": len(links),
        "num_revolute_joints": len(revolute),
        "urdf_sha256": hashlib.sha256(urdf_xml.encode("utf-8")).hexdigest(),
    }


def generate_cylinder_obj(radius_m: float, height_m: float, segments: int = 24) -> Tuple[str, Dict[str, int]]:
    """Generates a watertight closed cylinder .obj mesh centered at Z in [0, height_m]."""
    if radius_m <= 0 or height_m <= 0 or segments < 8:
        raise ValueError("Invalid cylinder mesh parameters.")
    verts: List[Tuple[float, float, float]] = [(0.0, 0.0, 0.0), (0.0, 0.0, height_m)]
    for i in range(segments):
        ang = 2.0 * math.pi * i / segments
        x = radius_m * math.cos(ang)
        y = radius_m * math.sin(ang)
        verts.append((x, y, 0.0))
        verts.append((x, y, height_m))
    faces: List[Tuple[int, int, int]] = []
    for i in range(segments):
        nxt = (i + 1) % segments
        b0 = 3 + 2 * i
        t0 = 4 + 2 * i
        b1 = 3 + 2 * nxt
        t1 = 4 + 2 * nxt
        faces.append((1, b1, b0))
        faces.append((2, t0, t1))
        faces.append((b0, b1, t1))
        faces.append((b0, t1, t0))
    lines = [f"v {x:.6f} {y:.6f} {z:.6f}" for x, y, z in verts]
    lines.extend(f"f {a} {b} {c}" for a, b, c in faces)
    return "\n".join(lines) + "\n", {"num_vertices": len(verts), "num_faces": len(faces)}


def generate_hole_fixture_obj(inner_radius_m: float, outer_radius_m: float, depth_m: float, segments: int = 24) -> Tuple[str, Dict[str, int]]:
    """Generates a closed cylindrical hole-fixture sleeve .obj mesh."""
    if inner_radius_m <= 0 or outer_radius_m <= inner_radius_m or depth_m <= 0 or segments < 8:
        raise ValueError("Invalid hole fixture mesh parameters.")
    verts: List[Tuple[float, float, float]] = []
    for i in range(segments):
        ang = 2.0 * math.pi * i / segments
        ca, sa = math.cos(ang), math.sin(ang)
        verts.append((inner_radius_m * ca, inner_radius_m * sa, 0.0))
        verts.append((inner_radius_m * ca, inner_radius_m * sa, depth_m))
        verts.append((outer_radius_m * ca, outer_radius_m * sa, 0.0))
        verts.append((outer_radius_m * ca, outer_radius_m * sa, depth_m))
    faces: List[Tuple[int, int, int]] = []
    for i in range(segments):
        nxt = (i + 1) % segments
        ib0, it0, ob0, ot0 = 1 + 4 * i, 2 + 4 * i, 3 + 4 * i, 4 + 4 * i
        ib1, it1, ob1, ot1 = 1 + 4 * nxt, 2 + 4 * nxt, 3 + 4 * nxt, 4 + 4 * nxt
        faces.extend([
            (ib0, it0, it1), (ib0, it1, ib1),  # inner wall
            (ob0, ob1, ot1), (ob0, ot1, ot0),  # outer wall
            (it0, ot0, ot1), (it0, ot1, it1),  # top rim
            (ib0, ob1, ob0), (ib0, ib1, ob1),  # bottom ring
        ])
    lines = [f"v {x:.6f} {y:.6f} {z:.6f}" for x, y, z in verts]
    lines.extend(f"f {a} {b} {c}" for a, b, c in faces)
    return "\n".join(lines) + "\n", {"num_vertices": len(verts), "num_faces": len(faces)}
