"""Physically validated Franka Emika Panda 7-DoF URDF & peg/fixture mesh assets.

Upstream Robot Provenance:
- Repository: https://github.com/frankaemika/franka_ros
- Pinned Commit: ddd2fffd9de44b02ad15b4bbb2bfa2cec4d60d98
- License: Apache-2.0
- Inertial Source: Gaz et al. (franka_description/robots/common/inertial.yaml)
- Joint Limits: franka_description/robots/panda/joint_limits.yaml
- Kinematics: franka_description/robots/common/franka_arm.xacro

Strictly independent of `simulation/tacsl_harness.py` (four-finger grasp harness).
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import math
from typing import Dict, List, Tuple
import xml.etree.ElementTree as ET
import numpy as np


FRANKA_UPSTREAM_REPO = "https://github.com/frankaemika/franka_ros"
FRANKA_PINNED_COMMIT = "ddd2fffd9de44b02ad15b4bbb2bfa2cec4d60d98"
FRANKA_LICENSE = "Apache-2.0"

# Exact joint chain from franka_description/robots/common/franka_arm.xacro + joint_limits.yaml
PANDA_JOINTS: Tuple[Dict[str, object], ...] = (
    {"name": "panda_joint1", "parent": "panda_link0", "child": "panda_link1", "xyz": (0.0, 0.0, 0.333), "rpy": (0.0, 0.0, 0.0), "lower": -2.8973, "upper": 2.8973, "velocity": 2.1750, "effort": 87.0},
    {"name": "panda_joint2", "parent": "panda_link1", "child": "panda_link2", "xyz": (0.0, 0.0, 0.0), "rpy": (-math.pi / 2, 0.0, 0.0), "lower": -1.7628, "upper": 1.7628, "velocity": 2.1750, "effort": 87.0},
    {"name": "panda_joint3", "parent": "panda_link2", "child": "panda_link3", "xyz": (0.0, -0.316, 0.0), "rpy": (math.pi / 2, 0.0, 0.0), "lower": -2.8973, "upper": 2.8973, "velocity": 2.1750, "effort": 87.0},
    {"name": "panda_joint4", "parent": "panda_link3", "child": "panda_link4", "xyz": (0.0825, 0.0, 0.0), "rpy": (math.pi / 2, 0.0, 0.0), "lower": -3.0718, "upper": -0.0698, "velocity": 2.1750, "effort": 87.0},
    {"name": "panda_joint5", "parent": "panda_link4", "child": "panda_link5", "xyz": (-0.0825, 0.384, 0.0), "rpy": (-math.pi / 2, 0.0, 0.0), "lower": -2.8973, "upper": 2.8973, "velocity": 2.6100, "effort": 12.0},
    {"name": "panda_joint6", "parent": "panda_link5", "child": "panda_link6", "xyz": (0.0, 0.0, 0.0), "rpy": (math.pi / 2, 0.0, 0.0), "lower": -0.0175, "upper": 3.7525, "velocity": 2.6100, "effort": 12.0},
    {"name": "panda_joint7", "parent": "panda_link6", "child": "panda_link7", "xyz": (0.088, 0.0, 0.0), "rpy": (math.pi / 2, 0.0, 0.0), "lower": -2.8973, "upper": 2.8973, "velocity": 2.6100, "effort": 12.0},
)

# Exact link inertials from franka_description/robots/common/inertial.yaml
PANDA_INERTIALS: Dict[str, Dict[str, object]] = {
    "panda_link0": {"mass": 0.629769, "xyz": (-0.041018, -0.00014, 0.049974), "i": (0.00315, 0.00388, 0.004285, 8.2904e-7, 0.00015, 8.2299e-6)},
    "panda_link1": {"mass": 4.970684, "xyz": (0.003875, 0.002081, -0.04762), "i": (0.70337, 0.70661, 0.009117, -0.000139, 0.006772, 0.019169)},
    "panda_link2": {"mass": 0.646926, "xyz": (-0.003141, -0.02872, 0.003495), "i": (0.007962, 0.028110, 0.025995, -0.003925, 0.010254, 0.000704)},
    "panda_link3": {"mass": 3.228604, "xyz": (0.027518, 0.039252, -0.066502), "i": (0.037242, 0.036155, 0.010830, -0.004761, -0.011396, -0.012805)},
    "panda_link4": {"mass": 3.587895, "xyz": (-0.05317, 0.104419, 0.027454), "i": (0.025853, 0.019552, 0.028323, 0.007796, -0.001332, 0.008641)},
    "panda_link5": {"mass": 1.225946, "xyz": (-0.011953, 0.041065, -0.038437), "i": (0.035549, 0.029474, 0.008627, -0.002117, -0.004037, 0.000229)},
    "panda_link6": {"mass": 1.666555, "xyz": (0.060149, -0.014117, -0.010517), "i": (0.001964, 0.004354, 0.005433, 0.000109, -0.001158, 0.000341)},
    "panda_link7": {"mass": 0.735522, "xyz": (0.010517, -0.004252, 0.061597), "i": (0.012516, 0.010027, 0.004815, -0.000428, -0.001196, -0.000741)},
}


@dataclass(frozen=True)
class PegFixtureGeometrySpec:
    peg_length_m: float = 0.060
    peg_diameter_m: float = 0.020
    peg_mass_kg: float = 0.350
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


def _rpy_to_matrix(r: float, p: float, y: float) -> np.ndarray:
    cr, sr = math.cos(r), math.sin(r)
    cp, sp = math.cos(p), math.sin(p)
    cy, sy = math.cos(y), math.sin(y)
    rz = np.array([[cy, -sy, 0.0], [sy, cy, 0.0], [0.0, 0.0, 1.0]])
    ry = np.array([[cp, 0.0, sp], [0.0, 1.0, 0.0], [-sp, 0.0, cp]])
    rx = np.array([[1.0, 0.0, 0.0], [0.0, cr, -sr], [0.0, sr, cr]])
    return rz @ ry @ rx


def _se3(xyz: Tuple[float, float, float], rpy: Tuple[float, float, float]) -> np.ndarray:
    mat = np.eye(4, dtype=np.float64)
    mat[:3, :3] = _rpy_to_matrix(*rpy)
    mat[:3, 3] = np.asarray(xyz, dtype=np.float64)
    return mat


def compute_panda_fk(q: np.ndarray, *, peg_length_m: float = 0.060) -> Dict[str, np.ndarray]:
    """Computes exact forward kinematics for Franka Panda + flange (`panda_link8`) + `peg_tip`."""
    q_arr = np.asarray(q, dtype=np.float64)
    if q_arr.shape != (7,):
        raise ValueError(f"Expected (7,) joint angles, got {q_arr.shape}.")
    t_cur = np.eye(4, dtype=np.float64)
    poses: Dict[str, np.ndarray] = {"panda_link0": t_cur.copy()}
    for idx, j in enumerate(PANDA_JOINTS):
        t_j = _se3(j["xyz"], j["rpy"])  # type: ignore[arg-type]
        t_rot = _se3((0.0, 0.0, 0.0), (0.0, 0.0, float(q_arr[idx])))
        t_cur = t_cur @ t_j @ t_rot
        poses[str(j["child"])] = t_cur.copy()
    t_flange = t_cur @ _se3((0.0, 0.0, 0.107), (0.0, 0.0, 0.0))
    poses["panda_link8"] = t_flange
    poses["peg_tip"] = t_flange @ _se3((0.0, 0.0, peg_length_m), (0.0, 0.0, 0.0))
    return poses


def build_franka_panda_peg_urdf(
    *,
    peg_length_m: float = 0.060,
    peg_diameter_m: float = 0.020,
    peg_mass_kg: float = 0.350,
) -> str:
    """Builds the Apache-2.0 Franka Emika Panda 7-DoF URDF with attached rigid peg tool."""
    lines = [
        '<?xml version="1.0"?>',
        f'<!-- Franka Emika Panda (franka_ros {FRANKA_PINNED_COMMIT}, {FRANKA_LICENSE}) -->',
        '<robot name="panda">',
    ]
    for i in range(8):
        lname = f"panda_link{i}"
        iner = PANDA_INERTIALS[lname]
        ix, iy, iz = iner["xyz"]  # type: ignore[misc]
        ixx, iyy, izz, ixy, ixz, iyz = iner["i"]  # type: ignore[misc]
        lines.extend([
            f'  <link name="{lname}">',
            '    <inertial>',
            f'      <origin xyz="{ix} {iy} {iz}" rpy="0 0 0"/>',
            f'      <mass value="{iner["mass"]}"/>',
            f'      <inertia ixx="{ixx}" ixy="{ixy}" ixz="{ixz}" iyy="{iyy}" iyz="{iyz}" izz="{izz}"/>',
            '    </inertial>',
            f'    <visual><geometry><mesh filename="package://franka_description/meshes/visual/link{i}.dae"/></geometry></visual>',
            f'    <collision><geometry><mesh filename="package://franka_description/meshes/collision/link{i}.stl"/></geometry></collision>',
            '  </link>',
        ])
    for j in PANDA_JOINTS:
        x, y, z = j["xyz"]  # type: ignore[misc]
        r, p, yw = j["rpy"]  # type: ignore[misc]
        lines.extend([
            f'  <joint name="{j["name"]}" type="revolute">',
            f'    <origin xyz="{x} {y} {z}" rpy="{r:.6f} {p:.6f} {yw:.6f}"/>',
            f'    <parent link="{j["parent"]}"/>',
            f'    <child link="{j["child"]}"/>',
            '    <axis xyz="0 0 1"/>',
            f'    <limit lower="{j["lower"]}" upper="{j["upper"]}" effort="{j["effort"]}" velocity="{j["velocity"]}"/>',
            '  </joint>',
        ])
    peg_r = peg_diameter_m * 0.5
    ixx_p = 0.25 * peg_mass_kg * (peg_r ** 2) + (1.0 / 12.0) * peg_mass_kg * (peg_length_m ** 2)
    izz_p = 0.5 * peg_mass_kg * (peg_r ** 2)
    lines.extend([
        '  <link name="panda_link8"/>',
        '  <joint name="panda_joint8" type="fixed">',
        '    <origin xyz="0 0 0.107" rpy="0 0 0"/>',
        '    <parent link="panda_link7"/>',
        '    <child link="panda_link8"/>',
        '  </joint>',
        '  <joint name="peg_mount_joint" type="fixed">',
        '    <parent link="panda_link8"/>',
        '    <child link="peg_link"/>',
        f'    <origin xyz="0 0 {peg_length_m * 0.5:.6f}" rpy="0 0 0"/>',
        '  </joint>',
        '  <link name="peg_link">',
        f'    <inertial><mass value="{peg_mass_kg}"/><origin xyz="0 0 0"/><inertia ixx="{ixx_p:.8f}" ixy="0" ixz="0" iyy="{ixx_p:.8f}" iyz="0" izz="{izz_p:.8f}"/></inertial>',
        f'    <visual><geometry><cylinder radius="{peg_r:.5f}" length="{peg_length_m:.5f}"/></geometry></visual>',
        f'    <collision><geometry><cylinder radius="{peg_r:.5f}" length="{peg_length_m:.5f}"/></geometry></collision>',
        '  </link>',
        '</robot>',
    ])
    return "\n".join(lines) + "\n"


def validate_urdf_structure(urdf_xml: str) -> Dict[str, object]:
    """Validates Franka Panda 7-DoF URDF structure, limits, inertials, and peg tool."""
    root = ET.fromstring(urdf_xml)
    if root.tag != "robot":
        raise ValueError(f"Expected <robot> root, got <{root.tag}>.")
    links = {el.attrib["name"]: el for el in root.findall("link") if "name" in el.attrib}
    joints = root.findall("joint")
    revolute = [j for j in joints if j.attrib.get("type") == "revolute"]
    if len(revolute) != 7:
        raise ValueError(f"Expected 7 revolute joints, found {len(revolute)}.")
    for req in ("panda_link0", "panda_link7", "panda_link8", "peg_link"):
        if req not in links:
            raise ValueError(f"Missing required link {req!r}.")
    for j in revolute:
        lim = j.find("limit")
        if lim is None or j.find("axis") is None:
            raise ValueError(f"Revolute joint {j.attrib.get('name')} missing limit or axis.")
        if float(lim.attrib["lower"]) >= float(lim.attrib["upper"]):
            raise ValueError(f"Invalid limits on {j.attrib.get('name')}.")
    for i in range(8):
        iner = links[f"panda_link{i}"].find("inertial")
        if iner is None or float(iner.find("mass").attrib["value"]) <= 0.0:  # type: ignore[union-attr]
            raise ValueError(f"Invalid inertial on panda_link{i}.")
    return {
        "valid": True,
        "robot_name": root.attrib.get("name"),
        "upstream_commit": FRANKA_PINNED_COMMIT,
        "license": FRANKA_LICENSE,
        "num_links": len(links),
        "num_revolute_joints": len(revolute),
        "urdf_sha256": hashlib.sha256(urdf_xml.encode("utf-8")).hexdigest(),
    }


def generate_cylinder_obj(radius_m: float, height_m: float, segments: int = 24) -> Tuple[str, Dict[str, int]]:
    if radius_m <= 0 or height_m <= 0 or segments < 8:
        raise ValueError("Invalid cylinder mesh parameters.")
    verts: List[Tuple[float, float, float]] = [(0.0, 0.0, 0.0), (0.0, 0.0, height_m)]
    for i in range(segments):
        ang = 2.0 * math.pi * i / segments
        x, y = radius_m * math.cos(ang), radius_m * math.sin(ang)
        verts.append((x, y, 0.0))
        verts.append((x, y, height_m))
    faces: List[Tuple[int, int, int]] = []
    for i in range(segments):
        nxt = (i + 1) % segments
        b0, t0, b1, t1 = 3 + 2 * i, 4 + 2 * i, 3 + 2 * nxt, 4 + 2 * nxt
        faces.extend([(1, b1, b0), (2, t0, t1), (b0, b1, t1), (b0, t1, t0)])
    lines = [f"v {x:.6f} {y:.6f} {z:.6f}" for x, y, z in verts]
    lines.extend(f"f {a} {b} {c}" for a, b, c in faces)
    return "\n".join(lines) + "\n", {"num_vertices": len(verts), "num_faces": len(faces)}


def generate_hole_fixture_obj(inner_radius_m: float, outer_radius_m: float, depth_m: float, segments: int = 24) -> Tuple[str, Dict[str, int]]:
    if inner_radius_m <= 0 or outer_radius_m <= inner_radius_m or depth_m <= 0 or segments < 8:
        raise ValueError("Invalid hole fixture mesh parameters.")
    verts: List[Tuple[float, float, float]] = []
    for i in range(segments):
        ang = 2.0 * math.pi * i / segments
        ca, sa = math.cos(ang), math.sin(ang)
        verts.extend([
            (inner_radius_m * ca, inner_radius_m * sa, 0.0),
            (inner_radius_m * ca, inner_radius_m * sa, depth_m),
            (outer_radius_m * ca, outer_radius_m * sa, 0.0),
            (outer_radius_m * ca, outer_radius_m * sa, depth_m),
        ])
    faces: List[Tuple[int, int, int]] = []
    for i in range(segments):
        nxt = (i + 1) % segments
        ib0, it0, ob0, ot0 = 1 + 4 * i, 2 + 4 * i, 3 + 4 * i, 4 + 4 * i
        ib1, it1, ob1, ot1 = 1 + 4 * nxt, 2 + 4 * nxt, 3 + 4 * nxt, 4 + 4 * nxt
        faces.extend([
            (ib0, it0, it1), (ib0, it1, ib1),  # inner wall (outward normal points inward toward hole center)
            (ob0, ob1, ot1), (ob0, ot1, ot0),  # outer wall
            (it0, ot0, ot1), (it0, ot1, it1),  # top rim
            (ib0, ob1, ob0), (ib0, ib1, ob1),  # bottom ring
        ])
    lines = [f"v {x:.6f} {y:.6f} {z:.6f}" for x, y, z in verts]
    lines.extend(f"f {a} {b} {c}" for a, b, c in faces)
    return "\n".join(lines) + "\n", {"num_vertices": len(verts), "num_faces": len(faces)}


def validate_obj_mesh_watertight(obj_text: str) -> Dict[str, object]:
    """Validates closed 2-manifold topology, consistent winding, and positive enclosed volume."""
    verts: List[np.ndarray] = []
    faces: List[Tuple[int, int, int]] = []
    for raw in obj_text.splitlines():
        parts = raw.strip().split()
        if not parts:
            continue
        if parts[0] == "v":
            verts.append(np.array([float(parts[1]), float(parts[2]), float(parts[3])], dtype=np.float64))
        elif parts[0] == "f":
            idx = tuple(int(p.split("/")[0]) - 1 for p in parts[1:4])
            faces.append(idx)  # type: ignore[arg-type]
    if not verts or not faces:
        raise ValueError("Empty mesh.")

    directed_edges: Dict[Tuple[int, int], int] = {}
    signed_vol_6 = 0.0
    for a, b, c in faces:
        for u, v in ((a, b), (b, c), (c, a)):
            directed_edges[(u, v)] = directed_edges.get((u, v), 0) + 1
        signed_vol_6 += float(np.dot(verts[a], np.cross(verts[b], verts[c])))

    boundary_edges = [e for e, cnt in directed_edges.items() if cnt != 1 or directed_edges.get((e[1], e[0]), 0) != 1]
    if boundary_edges:
        raise ValueError(f"Mesh is not watertight/manifold: {len(boundary_edges)} unmatched directed edges.")
    if signed_vol_6 <= 0.0:
        raise ValueError(f"Mesh has non-positive signed volume ({signed_vol_6 / 6.0:.6e}); winding is inverted.")

    num_undirected_edges = len(directed_edges) // 2
    euler = len(verts) - num_undirected_edges + len(faces)
    return {
        "watertight": True,
        "num_vertices": len(verts),
        "num_faces": len(faces),
        "euler_characteristic": euler,
        "volume_m3": signed_vol_6 / 6.0,
        "mesh_sha256": hashlib.sha256(obj_text.encode("utf-8")).hexdigest(),
    }
