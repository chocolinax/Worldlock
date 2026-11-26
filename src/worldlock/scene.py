from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, List, Optional, Sequence, Tuple

import numpy as np
import pyrender
import trimesh

RGBColor = Tuple[int, int, int]


@dataclass
class _MeshRecord:
    """Internal tracking record for toggling between natural RGB and segmentation ID passes."""

    mesh: pyrender.Mesh
    natural_rgb: RGBColor
    id_rgb: RGBColor


@dataclass
class SceneObject:
    """Represents a movable/animatable 3D object or group of parts inside a WorldScene."""

    name: str
    node: pyrender.Node
    _scene: pyrender.Scene
    _on_add_mesh: Callable[[pyrender.Mesh, RGBColor, RGBColor], None]
    _frame_transforms: dict[int, np.ndarray] = field(default_factory=dict)

    def add_box(
        self,
        extents: Sequence[float] = (1.0, 1.0, 1.0),
        position: Sequence[float] = (0.0, 0.0, 0.0),
        color: RGBColor = (180, 140, 95),
        id_color: Optional[RGBColor] = None,
    ) -> "SceneObject":
        """Adds a box primitive to this object's local coordinate space."""
        box = trimesh.creation.box(extents=list(extents))
        box.apply_translation(list(position))
        self._add_trimesh(box, color=color, id_color=id_color)
        return self

    def load_mesh(
        self,
        file_path: str | Path,
        position: Sequence[float] = (0.0, 0.0, 0.0),
        scale: float = 1.0,
        color: RGBColor = (180, 140, 95),
        id_color: Optional[RGBColor] = None,
    ) -> "SceneObject":
        """Loads a custom .glb, .gltf, .obj, or .stl 3D model into this object."""
        loaded = trimesh.load(str(file_path), force="mesh")
        if not isinstance(loaded, trimesh.Trimesh):
            raise TypeError(f"Expected a single Trimesh geometry from {file_path}, got {type(loaded).__name__}.")
        if scale != 1.0:
            loaded.apply_scale(scale)
        loaded.apply_translation(list(position))
        self._add_trimesh(loaded, color=color, id_color=id_color)
        return self

    def set_pose(self, matrix: np.ndarray) -> None:
        """Sets the 4x4 transformation matrix of this object immediately."""
        self._scene.set_pose(self.node, pose=matrix)

    def animate_rotation(
        self,
        axis: str | Sequence[float] = "y",
        degrees: float = 180.0,
        num_frames: int = 16,
        start_degrees: float = 0.0,
    ) -> "SceneObject":
        """Precomputes per-frame rotation poses for turntable or object-spin animations."""
        axis_map = {
            "x": [1.0, 0.0, 0.0],
            "y": [0.0, 1.0, 0.0],
            "z": [0.0, 0.0, 1.0],
        }
        rot_axis = axis_map[axis.lower()] if isinstance(axis, str) else list(axis)

        for frame_idx in range(num_frames):
            t = frame_idx / max(num_frames - 1, 1)
            angle_rad = np.deg2rad(start_degrees + t * degrees)
            self._frame_transforms[frame_idx] = trimesh.transformations.rotation_matrix(angle_rad, rot_axis)
        return self

    def apply_frame(self, frame_idx: int) -> None:
        """Applies any scheduled animation transform for `frame_idx`."""
        if frame_idx in self._frame_transforms:
            self.set_pose(self._frame_transforms[frame_idx])

    def _add_trimesh(
        self,
        mesh_geom: trimesh.Trimesh,
        color: RGBColor,
        id_color: Optional[RGBColor] = None,
    ) -> None:
        mat = pyrender.MetallicRoughnessMaterial(
            baseColorFactor=[*(np.array(color, dtype=np.float32) / 255.0), 1.0],
            roughnessFactor=1.0,
            metallicFactor=0.0,
        )
        py_mesh = pyrender.Mesh.from_trimesh(mesh_geom, material=mat, smooth=False)
        self._scene.add(py_mesh, parent_node=self.node)
        resolved_id = id_color if id_color is not None else self._generate_auto_id()
        self._on_add_mesh(py_mesh, color, resolved_id)

    @staticmethod
    def _generate_auto_id() -> RGBColor:
        rng = np.random.default_rng()
        vals = rng.integers(30, 245, size=3)
        return (int(vals[0]), int(vals[1]), int(vals[2]))


class WorldScene:
    """Manages persistent 3D geometry, lighting, and dual-pass material states for Worldlock."""

    def __init__(self, ambient_light: Sequence[float] = (0.55, 0.55, 0.55)) -> None:
        self.ambient_light = np.array(ambient_light, dtype=np.float32)
        self.pyrender_scene = pyrender.Scene(ambient_light=self.ambient_light)
        self.world_root = pyrender.Node(name="world_root", matrix=np.eye(4))
        self.pyrender_scene.add_node(self.world_root)

        self._objects: dict[str, SceneObject] = {}
        self._mesh_records: List[_MeshRecord] = []

    def create_object(self, name: str, parent: Optional[SceneObject] = None) -> SceneObject:
        """Creates a named SceneObject node that can hold primitives or custom 3D models."""
        if name in self._objects:
            raise ValueError(f"SceneObject '{name}' already exists in WorldScene.")

        node = pyrender.Node(name=name, matrix=np.eye(4))
        parent_node = parent.node if parent is not None else self.world_root
        self.pyrender_scene.add_node(node, parent_node=parent_node)

        obj = SceneObject(
            name=name,
            node=node,
            _scene=self.pyrender_scene,
            _on_add_mesh=self._register_mesh,
        )
        self._objects[name] = obj
        return obj

    def get_object(self, name: str) -> SceneObject:
        return self._objects[name]

    def add_directional_light(
        self,
        color: Sequence[float] = (1.0, 0.99, 0.97),
        intensity: float = 9.0,
        euler_angles: Sequence[float] = (-np.pi / 2.15, 0.08, 0.0),
    ) -> "WorldScene":
        """Adds a fixed world-space directional light (does not rotate with objects)."""
        light = pyrender.DirectionalLight(color=list(color), intensity=intensity)
        pose = trimesh.transformations.euler_matrix(*euler_angles)
        self.pyrender_scene.add(light, pose=pose)
        return self

    def add_ground_grid(
        self,
        half_extent: int = 6,
        tile_step: int = 2,
        tile_size: float = 1.88,
        y_level: float = -0.55,
    ) -> SceneObject:
        """Populates a tiled stone floor grid with alternating natural and ID colors."""
        ground = self.create_object("ground_grid")
        for gx in range(-half_extent, half_extent + 1, tile_step):
            for gz in range(-half_extent, half_extent + 1, tile_step):
                is_even = ((gx + gz) // tile_step) % 2 == 0
                nat_rgb: RGBColor = (112, 116, 122) if is_even else (128, 132, 138)
                id_rgb: RGBColor = (45, 135, 215) if is_even else (65, 160, 240)
                ground.add_box(
                    extents=(tile_size, 0.1, tile_size),
                    position=(float(gx), y_level, float(gz)),
                    color=nat_rgb,
                    id_color=id_rgb,
                )
        return ground

    def add_slatted_crate(self, name: str = "crate") -> SceneObject:
        """Builds the reference hollow slatted oak crate with 3 walnut lid slats."""
        crate = self.create_object(name)

        # 4 hollow horizontal plank rings
        num_planks = 4
        plank_height = 0.96 / num_planks
        board_h = plank_height * 0.60
        board_thick = 0.05
        for i in range(num_planks):
            y_pos = -0.48 + (i + 0.5) * plank_height
            id_col: RGBColor = (245, 50 + i * 25, 15)
            nat_col: RGBColor = (196, 150, 92)
            for z_sign in (-1, 1):
                crate.add_box((0.96, board_h, board_thick), (0.0, y_pos, z_sign * 0.44), nat_col, id_col)
            for x_sign in (-1, 1):
                crate.add_box((board_thick, board_h, 0.96), (x_sign * 0.44, y_pos, 0.0), nat_col, id_col)

        # 4 vertical corner framing posts
        for idx, (x_sign, z_sign) in enumerate([(-1, -1), (-1, 1), (1, -1), (1, 1)]):
            crate.add_box(
                (0.12, 1.02, 0.12),
                (x_sign * 0.45, 0.0, z_sign * 0.45),
                color=(152, 102, 54),
                id_color=(60, 180 + idx * 18, 60),
            )

        # 3 dark walnut top slats with subtle wood-grain strips
        num_top_slats = 3
        slat_width = 0.72 / num_top_slats
        lid_id_color: RGBColor = (60, 140, 255)
        grain_offsets = (-10, 6, -4, 10, -8)
        for i in range(num_top_slats):
            base_x = -0.36 + (i + 0.5) * slat_width
            total_w = slat_width * 0.52
            strip_w = total_w / len(grain_offsets)
            for g_idx, delta in enumerate(grain_offsets):
                strip_x = base_x - (total_w / 2.0) + (g_idx + 0.5) * strip_w
                crate.add_box(
                    (strip_w, 0.08, 0.76),
                    (strip_x, 0.51, 0.0),
                    color=(112 + delta, 72 + delta, 42 + delta),
                    id_color=lid_id_color,
                )

        # Top & bottom perimeter rim rails
        for pos, size in [
            ((0.0, 0.51, 0.45), (1.02, 0.06, 0.10)),
            ((0.0, 0.51, -0.45), (1.02, 0.06, 0.10)),
            ((-0.45, 0.51, 0.0), (0.10, 0.06, 0.82)),
            ((0.45, 0.51, 0.0), (0.10, 0.06, 0.82)),
        ]:
            crate.add_box(size, pos, color=(104, 66, 38), id_color=lid_id_color)

        for idx, (pos, size) in enumerate(
            [
                ((0.0, -0.50, 0.45), (1.02, 0.05, 0.10)),
                ((0.0, -0.50, -0.45), (1.02, 0.05, 0.10)),
                ((-0.45, -0.50, 0.0), (0.10, 0.05, 0.82)),
                ((0.45, -0.50, 0.0), (0.10, 0.05, 0.82)),
            ]
        ):
            crate.add_box(size, pos, color=(138, 88, 44), id_color=(110 + idx * 25, 110, 200))

        return crate

    def step_animations(self, frame_idx: int) -> None:
        """Advances all animated SceneObjects to `frame_idx`."""
        for obj in self._objects.values():
            obj.apply_frame(frame_idx)

    def set_render_pass(self, mode: str = "natural") -> None:
        """Switches scene materials and ambient light between 'natural' RGB and 'id' edge passes."""
        if mode not in ("natural", "id"):
            raise ValueError(f"Unsupported render pass mode: {mode!r}. Expected 'natural' or 'id'.")

        self.pyrender_scene.ambient_light = (
            self.ambient_light if mode == "natural" else np.array([1.0, 1.0, 1.0], dtype=np.float32)
        )
        for record in self._mesh_records:
            rgb = record.natural_rgb if mode == "natural" else record.id_rgb
            rgba = [*(np.array(rgb, dtype=np.float32) / 255.0), 1.0]
            for prim in record.mesh.primitives:
                prim.material.baseColorFactor = rgba

    def _register_mesh(self, mesh: pyrender.Mesh, natural_rgb: RGBColor, id_rgb: RGBColor) -> None:
        self._mesh_records.append(_MeshRecord(mesh=mesh, natural_rgb=natural_rgb, id_rgb=id_rgb))
