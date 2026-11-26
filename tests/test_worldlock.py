from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
import pytest
from PIL import Image

from worldlock.camera import CameraPath
from worldlock.conditioning import ConditioningExtractor, ConditioningSequence
from worldlock.scene import WorldScene


# ---------------------------------------------------------
# 1. WorldScene & SceneObject Tests
# ---------------------------------------------------------
class TestWorldScene:
    def test_create_object_and_duplicate_guard(self):
        scene = WorldScene()
        crate = scene.create_object("crate")
        assert crate.name == "crate"
        assert scene.get_object("crate") is crate

        with pytest.raises(ValueError, match="already exists"):
            scene.create_object("crate")

    def test_add_box_and_slatted_crate_populates_meshes(self):
        scene = WorldScene()
        box_obj = scene.create_object("test_box").add_box(
            extents=(1.0, 2.0, 1.0),
            position=(0.0, 1.0, 0.0),
            color=(200, 150, 100),
            id_color=(10, 20, 30),
        )
        assert box_obj.name == "test_box"
        assert len(scene._mesh_records) == 1
        assert len(scene._mesh_records[0].mesh.primitives) == 1

        crate = scene.add_slatted_crate("hero_crate")
        assert crate.name == "hero_crate"
        assert len(scene._mesh_records) > 10

    def test_animate_rotation_steps_poses_accurately(self):
        scene = WorldScene()
        obj = scene.create_object("spinner").add_box()
        obj.animate_rotation(axis="y", degrees=180.0, num_frames=3, start_degrees=0.0)

        # Frame 0 -> 0 degrees (identity rotation)
        scene.step_animations(0)
        pose_0 = scene.pyrender_scene.get_pose(obj.node)
        np.testing.assert_allclose(pose_0[:3, :3], np.eye(3), atol=1e-6)

        # Frame 1 -> 90 degrees around Y-axis
        scene.step_animations(1)
        pose_90 = scene.pyrender_scene.get_pose(obj.node)
        expected_90 = np.array(
            [
                [0.0, 0.0, 1.0],
                [0.0, 1.0, 0.0],
                [-1.0, 0.0, 0.0],
            ]
        )
        np.testing.assert_allclose(pose_90[:3, :3], expected_90, atol=1e-6)

        # Frame 2 -> 180 degrees around Y-axis
        scene.step_animations(2)
        pose_180 = scene.pyrender_scene.get_pose(obj.node)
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

        with pytest.raises(ValueError, match="Unsupported render pass mode"):
            scene.set_render_pass("wireframe")


# ---------------------------------------------------------
# 2. CameraPath Tests
# ---------------------------------------------------------
class TestCameraPath:
    @staticmethod
    def _assert_valid_pose(pose: np.ndarray):
        assert pose.shape == (4, 4)
        rot = pose[:3, :3]
        # Rotation block must be orthonormal (R^T R = I) with determinant +1
        np.testing.assert_allclose(rot.T @ rot, np.eye(3), atol=1e-6)
        assert np.isclose(np.linalg.det(rot), 1.0, atol=1e-6)
        np.testing.assert_allclose(pose[3, :], [0.0, 0.0, 0.0, 1.0])

    def test_static_camera_path(self):
        cam = CameraPath.static(position=(2.0, 3.0, 4.0), target=(0.0, 0.0, 0.0), num_frames=5)
        assert len(cam) == 5
        for pose in cam.poses:
            self._assert_valid_pose(pose)
            np.testing.assert_allclose(pose[:3, 3], [2.0, 3.0, 4.0])
        np.testing.assert_allclose(cam.poses[0], cam.poses[-1])

    def test_orbit_camera_path_maintains_constant_radius(self):
        center = (1.0, 0.0, -1.0)
        radius = 4.0
        height = 2.5
        cam = CameraPath.orbit(center=center, radius=radius, height=height, degrees=180.0, num_frames=9)
        assert len(cam) == 9

        for pose in cam.poses:
            self._assert_valid_pose(pose)
            pos = pose[:3, 3]
            assert np.isclose(pos[1], height, atol=1e-6)
            horiz_dist = np.hypot(pos[0] - center[0], pos[2] - center[2])
            assert np.isclose(horiz_dist, radius, atol=1e-6)

        # Start angle (0 deg -> +Z) and end angle (180 deg -> -Z) should be opposite around center
        np.testing.assert_allclose(cam.poses[0][:3, 3], [1.0, 2.5, 3.0], atol=1e-6)
        np.testing.assert_allclose(cam.poses[-1][:3, 3], [1.0, 2.5, -5.0], atol=1e-6)

    def test_dolly_camera_path_interpolates_linearly(self):
        cam = CameraPath.dolly(
            start_position=(0.0, 2.0, 6.0),
            end_position=(0.0, 2.0, 2.0),
            target=(0.0, 0.0, 0.0),
            num_frames=3,
        )
        assert len(cam) == 3
        np.testing.assert_allclose(cam.poses[0][:3, 3], [0.0, 2.0, 6.0], atol=1e-6)
        np.testing.assert_allclose(cam.poses[1][:3, 3], [0.0, 2.0, 4.0], atol=1e-6)
        np.testing.assert_allclose(cam.poses[2][:3, 3], [0.0, 2.0, 2.0], atol=1e-6)

    def test_invalid_frame_count_raises(self):
        with pytest.raises(ValueError, match="must be >= 1"):
            CameraPath.static(num_frames=0)


# ---------------------------------------------------------
# 3. ConditioningExtractor Tests (Headless / Mocked Renderer)
# ---------------------------------------------------------
class TestConditioningExtractor:
    def test_extract_generates_maps_and_saves_to_disk(self, tmp_path: Path):
        scene = WorldScene()
        crate = scene.add_slatted_crate("crate").animate_rotation(degrees=90.0, num_frames=2)
        assert crate is not None
        cam = CameraPath.static(num_frames=2)

        # Synthetic 64x64 frame buffer: left half red, right half blue + mid-range depth
        fake_rgb = np.zeros((64, 64, 3), dtype=np.uint8)
        fake_rgb[:, :32] = [240, 50, 20]
        fake_rgb[:, 32:] = [45, 135, 215]
        fake_depth = np.full((64, 64), 5.5, dtype=np.float32)

        mock_renderer = MagicMock()
        mock_renderer.render.return_value = (fake_rgb, fake_depth)

        with patch("worldlock.conditioning.pyrender.OffscreenRenderer", return_value=mock_renderer):
            extractor = ConditioningExtractor(width=64, height=64, min_depth=3.0, max_depth=10.0)
            seq = extractor.extract(scene, cam, save_dir=tmp_path)

        assert isinstance(seq, ConditioningSequence)
        assert len(seq) == 2
        assert len(seq.depth_maps) == 2
        assert len(seq.canny_maps) == 2
        assert len(seq.rgb_maps) == 2

        # Verify output image dimensions, RGB mode, and non-empty Canny boundary along x=32
        for d_img, c_img, r_img in zip(seq.depth_maps, seq.canny_maps, seq.rgb_maps):
            assert isinstance(d_img, Image.Image) and d_img.size == (64, 64) and d_img.mode == "RGB"
            assert isinstance(c_img, Image.Image) and c_img.size == (64, 64) and c_img.mode == "RGB"
            assert isinstance(r_img, Image.Image) and r_img.size == (64, 64) and r_img.mode == "RGB"
            assert np.array(c_img).max() == 255  # Vertical seam at x=32 must be detected

        # Verify files were written to save_dir
        assert (tmp_path / "depth" / "frame_000.png").exists()
        assert (tmp_path / "canny" / "frame_001.png").exists()
        assert (tmp_path / "rgb" / "frame_000.png").exists()
        mock_renderer.delete.assert_called_once()
