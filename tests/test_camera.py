from __future__ import annotations

import numpy as np
import pytest

from worldlock.camera import CameraPath, _look_at_matrix


def _assert_valid_pose(pose: np.ndarray) -> None:
    """Verifies that a 4x4 matrix is a valid rigid camera-to-world transform."""
    assert pose.shape == (4, 4)
    rot = pose[:3, :3]
    # Rotation block must be orthonormal (R^T R = I) with determinant +1
    np.testing.assert_allclose(rot.T @ rot, np.eye(3), atol=1e-6)
    assert np.isclose(np.linalg.det(rot), 1.0, atol=1e-6)
    np.testing.assert_allclose(pose[3, :], [0.0, 0.0, 0.0, 1.0], atol=1e-6)


class TestLookAtMatrix:
    def test_look_at_points_negative_z_toward_target(self):
        pose = _look_at_matrix(eye=(0.0, 0.0, 5.0), target=(0.0, 0.0, 0.0))
        _assert_valid_pose(pose)
        np.testing.assert_allclose(pose[:3, 3], [0.0, 0.0, 5.0])
        # OpenGL camera looks down -Z, so local +Z points away from target (+Z world)
        np.testing.assert_allclose(pose[:3, 2], [0.0, 0.0, 1.0], atol=1e-6)

    def test_look_at_vertical_view_uses_fallback_up(self):
        pose = _look_at_matrix(eye=(0.0, 5.0, 0.0), target=(0.0, 0.0, 0.0))
        _assert_valid_pose(pose)
        np.testing.assert_allclose(pose[:3, 2], [0.0, 1.0, 0.0], atol=1e-6)

    def test_look_at_identical_eye_and_target_raises(self):
        with pytest.raises(ValueError, match="cannot be identical"):
            _look_at_matrix(eye=(1.0, 2.0, 3.0), target=(1.0, 2.0, 3.0))


class TestCameraPath:
    def test_static_camera_path(self, static_camera: CameraPath):
        assert len(static_camera) == 4
        assert static_camera.num_frames == 4
        for idx, pose in enumerate(static_camera.poses):
            _assert_valid_pose(pose)
            np.testing.assert_allclose(pose[:3, 3], [1.8, 3.8, 4.1])
            np.testing.assert_allclose(static_camera.get_pose(idx), pose)
        np.testing.assert_allclose(static_camera.poses[0], static_camera.poses[-1])

    def test_orbit_camera_path_maintains_constant_radius(self):
        center = (1.0, 0.0, -1.0)
        radius = 4.0
        height = 2.5
        cam = CameraPath.orbit(
            center=center,
            radius=radius,
            height=height,
            degrees=180.0,
            num_frames=9,
        )
        assert len(cam) == 9

        for pose in cam.poses:
            _assert_valid_pose(pose)
            pos = pose[:3, 3]
            assert np.isclose(pos[1], height, atol=1e-6)
            horiz_dist = np.hypot(pos[0] - center[0], pos[2] - center[2])
            assert np.isclose(horiz_dist, radius, atol=1e-6)

        # 0 deg -> +Z offset from center; 180 deg -> -Z offset from center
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

    def test_build_pyrender_camera_respects_aspect_ratio_override(self):
        cam = CameraPath.static(fov_radians=0.8)
        default_py_cam = cam.build_pyrender_camera()
        assert np.isclose(default_py_cam.yfov, 0.8)
        assert np.isclose(default_py_cam.aspectRatio, 1.0)

        wide_py_cam = cam.build_pyrender_camera(aspect_ratio=1.5)
        assert np.isclose(wide_py_cam.aspectRatio, 1.5)

    @pytest.mark.parametrize(
        ("factory", "kwargs", "err_match"),
        [
            (CameraPath.static, {"num_frames": 0}, "must be >= 1"),
            (CameraPath.orbit, {"num_frames": 0}, "must be >= 1"),
            (CameraPath.orbit, {"radius": -2.0}, "must be positive"),
            (CameraPath.dolly, {"num_frames": 0}, "must be >= 1"),
        ],
    )
    def test_invalid_parameters_raise(self, factory, kwargs, err_match):
        with pytest.raises(ValueError, match=err_match):
            factory(**kwargs)
