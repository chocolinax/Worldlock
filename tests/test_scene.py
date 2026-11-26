from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import trimesh

from worldlock.scene import WorldScene


class TestWorldScene:
    def test_create_and_retrieve_object(self, empty_scene: WorldScene):
        crate = empty_scene.create_object("crate")
        assert crate.name == "crate"
        assert empty_scene.get_object("crate") is crate

    def test_duplicate_object_name_raises(self, empty_scene: WorldScene):
        empty_scene.create_object("crate")
        with pytest.raises(ValueError, match="already exists"):
            empty_scene.create_object("crate")

    def test_get_missing_object_raises_key_error(self, empty_scene: WorldScene):
        with pytest.raises(KeyError):
            empty_scene.get_object("non_existent")

    def test_add_box_and_slatted_crate_populates_meshes(self, empty_scene: WorldScene):
        box_obj = empty_scene.create_object("test_box").add_box(
            extents=(1.0, 2.0, 1.0),
            position=(0.0, 1.0, 0.0),
            color=(200, 150, 100),
            id_color=(10, 20, 30),
        )
        assert box_obj.name == "test_box"
        assert len(empty_scene._mesh_records) == 1
        assert len(empty_scene._mesh_records[0].mesh.primitives) == 1

        crate = empty_scene.add_slatted_crate("hero_crate")
        assert crate.name == "hero_crate"
        assert len(empty_scene._mesh_records) > 10

    def test_load_mesh_imports_external_model(self, empty_scene: WorldScene, tmp_path: Path):
        mesh_path = tmp_path / "sample_cube.obj"
        trimesh.creation.box(extents=[1.0, 1.0, 1.0]).export(mesh_path)

        imported = empty_scene.create_object("custom_model").load_mesh(
            file_path=mesh_path,
            position=(1.0, 0.5, -1.0),
            scale=2.0,
            color=(120, 140, 160),
            id_color=(200, 10, 10),
        )
        assert imported.name == "custom_model"
        assert len(empty_scene._mesh_records) == 1
        assert empty_scene._mesh_records[0].id_rgb == (200, 10, 10)

    def test_add_ground_grid_creates_alternating_tiles(self, empty_scene: WorldScene):
        ground = empty_scene.add_ground_grid(half_extent=2, tile_step=2)
        assert ground.name == "ground_grid"
        # Grid from -2 to +2 with step 2 -> 3x3 = 9 tiles
        assert len(empty_scene._mesh_records) == 9

    def test_animate_rotation_steps_poses_accurately(self, empty_scene: WorldScene):
        obj = empty_scene.create_object("spinner").add_box()
        obj.animate_rotation(axis="y", degrees=180.0, num_frames=3, start_degrees=0.0)

        # Frame 0 -> 0 degrees (identity rotation)
        empty_scene.step_animations(0)
        pose_0 = empty_scene.pyrender_scene.get_pose(obj.node)
        np.testing.assert_allclose(pose_0[:3, :3], np.eye(3), atol=1e-6)

        # Frame 1 -> 90 degrees around Y-axis
        empty_scene.step_animations(1)
        pose_90 = empty_scene.pyrender_scene.get_pose(obj.node)
        expected_90 = np.array(
            [
                [0.0, 0.0, 1.0],
                [0.0, 1.0, 0.0],
                [-1.0, 0.0, 0.0],
            ]
        )
        np.testing.assert_allclose(pose_90[:3, :3], expected_90, atol=1e-6)

        # Frame 2 -> 180 degrees around Y-axis
        empty_scene.step_animations(2)
        pose_180 = empty_scene.pyrender_scene.get_pose(obj.node)
        expected_180 = np.array(
            [
                [-1.0, 0.0, 0.0],
                [0.0, 1.0, 0.0],
                [0.0, 0.0, -1.0],
            ]
        )
        np.testing.assert_allclose(pose_180[:3, :3], expected_180, atol=1e-6)

    def test_set_render_pass_toggles_natural_and_id_colors(self):
        scene = WorldScene(ambient_light=(0.5, 0.5, 0.5))
        scene.create_object("tile").add_box(
            color=(100, 150, 200),
            id_color=(255, 0, 128),
        )

        # Switch to segmentation ID pass
        scene.set_render_pass("id")
        np.testing.assert_allclose(scene.pyrender_scene.ambient_light, [1.0, 1.0, 1.0])
        prim = scene._mesh_records[0].mesh.primitives[0]
        np.testing.assert_allclose(prim.material.baseColorFactor, [1.0, 0.0, 128.0 / 255.0, 1.0], atol=1e-5)

        # Switch back to natural RGB pass
        scene.set_render_pass("natural")
        np.testing.assert_allclose(scene.pyrender_scene.ambient_light, [0.5, 0.5, 0.5])
        np.testing.assert_allclose(
            prim.material.baseColorFactor,
            [100.0 / 255.0, 150.0 / 255.0, 200.0 / 255.0, 1.0],
            atol=1e-5,
        )

    def test_set_render_pass_invalid_mode_raises(self, empty_scene: WorldScene):
        with pytest.raises(ValueError, match="Unsupported render pass mode"):
            empty_scene.set_render_pass("wireframe")
