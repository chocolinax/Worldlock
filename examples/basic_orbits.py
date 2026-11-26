import gc
import os

import cv2
import imageio
import numpy as np
import pyrender
import torch
import trimesh
from diffusers import (
    AnimateDiffControlNetPipeline,
    AutoencoderKL,
    ControlNetModel,
    DDIMScheduler,
    MotionAdapter,
)
from PIL import Image
from transformers import CLIPTextModel, CLIPTokenizer


# ---------------------------------------------------------
# 1. SCENE STATE MANAGER: Unified 3D World Root + Relief Crate
# ---------------------------------------------------------
def create_3d_scene():
    # Balanced ambient light paired with an overhead midday sun
    scene = pyrender.Scene(ambient_light=[0.55, 0.55, 0.55])

    # Overhead directional sun light (attached to scene, NOT world_root, so light stays consistent)
    sun = pyrender.DirectionalLight(color=[1.0, 0.99, 0.97], intensity=9)
    sun_pose = trimesh.transformations.euler_matrix(-np.pi / 2.15, 0.08, 0.0)
    scene.add(sun, pose=sun_pose)

    # Single root node so rotating world_root rotates the ENTIRE 3D world together
    world_root = pyrender.Node(name="world_root", matrix=np.eye(4))
    scene.add_node(world_root)

    # Separate node for the rotating crate (child of world_root)
    crate_node = pyrender.Node(name="crate_node", matrix=np.eye(4))
    scene.add_node(crate_node, parent_node=world_root)

    mesh_records = []

    def add_part(box_mesh, natural_rgb, id_rgb, parent=world_root):
        mat = pyrender.MetallicRoughnessMaterial(
            baseColorFactor=[*(np.array(natural_rgb) / 255.0), 1.0],
            roughnessFactor=1.0,
            metallicFactor=0.0,
        )
        mesh = pyrender.Mesh.from_trimesh(box_mesh, material=mat, smooth=False)
        scene.add(mesh, parent_node=parent)
        mesh_records.append((mesh, natural_rgb, id_rgb))

    # 1. Ground Tile Grid (cool blue-cyan IDs contrast sharply against warm red-orange crate planks)
    for gx in range(-6, 7, 2):
        for gz in range(-6, 7, 2):
            tile = trimesh.creation.box(extents=[1.88, 0.1, 1.88])
            tile.apply_translation([float(gx), -0.55, float(gz)])
            is_even = ((gx + gz) // 2) % 2 == 0
            nat_rgb = [112, 116, 122] if is_even else [128, 132, 138]
            id_rgb = [45, 135, 215] if is_even else [65, 160, 240]
            add_part(tile, nat_rgb, id_rgb)

    # 2. Four Hollow Horizontal Plank Rings (see-through gaps between boards!)
    num_planks = 4
    plank_height = 0.96 / num_planks
    board_h = plank_height * 0.60
    board_thick = 0.05

    for i in range(num_planks):
        y_pos = -0.48 + (i + 0.5) * plank_height
        id_col = [245, 50 + i * 25, 15]
        nat_col = [196, 150, 92]

        # Front & Back boards
        for z_sign in [-1, 1]:
            fb_board = trimesh.creation.box(extents=[0.96, board_h, board_thick])
            fb_board.apply_translation([0.0, y_pos, z_sign * 0.44])
            add_part(fb_board, nat_col, id_col, parent=crate_node)

        # Left & Right boards
        for x_sign in [-1, 1]:
            lr_board = trimesh.creation.box(extents=[board_thick, board_h, 0.96])
            lr_board.apply_translation([x_sign * 0.44, y_pos, 0.0])
            add_part(lr_board, nat_col, id_col, parent=crate_node)

    # 3. Four Vertical Corner Framing Posts (medium chestnut oak framing)
    for idx, (x_sign, z_sign) in enumerate([(-1, -1), (-1, 1), (1, -1), (1, 1)]):
        post = trimesh.creation.box(extents=[0.12, 1.02, 0.12])
        post.apply_translation([x_sign * 0.45, 0.0, z_sign * 0.45])
        add_part(post, [152, 102, 54], [60, 180 + idx * 18, 60], parent=crate_node)

    # 4. Strictly 3 Dark Walnut Top Slats
    num_top_slats = 3
    slat_width = 0.72 / num_top_slats
    lid_id_color = [60, 140, 255]
    grain_offsets = [-10, 6, -4, 10, -8]
    for i in range(num_top_slats):
        base_x = -0.36 + (i + 0.5) * slat_width
        total_w = slat_width * 0.52
        strip_w = total_w / len(grain_offsets)
        for g_idx, delta in enumerate(grain_offsets):
            strip = trimesh.creation.box(extents=[strip_w, 0.08, 0.76])
            strip_x = base_x - (total_w / 2.0) + (g_idx + 0.5) * strip_w
            strip.apply_translation([strip_x, 0.51, 0.0])
            add_part(strip, [112 + delta, 72 + delta, 42 + delta], lid_id_color, parent=crate_node)

    # 5. Top + Bottom Perimeter Rim Rails
    top_rim_rails = [
        ([0.0, 0.51, 0.45], [1.02, 0.06, 0.10]),
        ([0.0, 0.51, -0.45], [1.02, 0.06, 0.10]),
        ([-0.45, 0.51, 0.0], [0.10, 0.06, 0.82]),
        ([0.45, 0.51, 0.0], [0.10, 0.06, 0.82]),
    ]
    for pos, size in top_rim_rails:
        rail = trimesh.creation.box(extents=size)
        rail.apply_translation(pos)
        add_part(rail, [104, 66, 38], lid_id_color, parent=crate_node)

    bottom_rim_rails = [
        ([0.0, -0.50, 0.45], [1.02, 0.05, 0.10]),
        ([0.0, -0.50, -0.45], [1.02, 0.05, 0.10]),
        ([-0.45, -0.50, 0.0], [0.10, 0.05, 0.82]),
        ([0.45, -0.50, 0.0], [0.10, 0.05, 0.82]),
    ]
    for b_r_idx, (pos, size) in enumerate(bottom_rim_rails):
        rail = trimesh.creation.box(extents=size)
        rail.apply_translation(pos)
        add_part(rail, [138, 88, 44], [110 + b_r_idx * 25, 110, 200], parent=crate_node)

    # 6. Grounded 4-Sided Courtyard Walls (brought closer to +-6.2 to frame the crate)
    building_positions = [
        ([-5.4, 0.3, -5.4], [2.2, 1.6, 2.2]),
        ([5.4, 0.3, -5.4], [2.2, 1.6, 2.2]),
        ([0.0, 0.3, -6.2], [9.6, 1.6, 1.6]),
        ([-6.2, 0.3, 0.0], [1.6, 1.6, 9.6]),
        ([6.2, 0.3, 0.0], [1.6, 1.6, 9.6]),
        ([-5.4, 0.3, 5.4], [2.2, 1.6, 2.2]),
        ([5.4, 0.3, 5.4], [2.2, 1.6, 2.2]),
        ([0.0, 0.3, 6.2], [9.6, 1.6, 1.6]),
    ]
    for b_idx, (pos, size) in enumerate(building_positions):
        b_mesh = trimesh.creation.box(extents=size)
        b_mesh.apply_translation(pos)
        add_part(b_mesh, [186, 178, 162], [80 + b_idx * 20, 90, 100])

    # 7. Grounded Vertical Pillars (brought closer to +-4.8)
    # pillar_coords = [
    #     (-2.4, -4.8), (0.0, -4.8), (2.4, -4.8),
    #     (-4.8, -2.4), (-4.8, 0.0), (-4.8, 2.4),
    #     (4.8, -2.4),  (4.8, 0.0),  (4.8, 2.4),
    #     (-2.4, 4.8),  (0.0, 4.8),  (2.4, 4.8),
    # ]
    # for p_idx, (px, pz) in enumerate(pillar_coords):
    #     pillar = trimesh.creation.box(extents=[0.42, 1.75, 0.42])
    #     pillar.apply_translation([px, 1.15, pz])
    #     add_part(pillar, [164, 156, 142], [50, 120 + p_idx * 11, 150])

    # 8. Ground Paving Curbs (dark basalt stone)
    # for c_idx, (cx, cz) in enumerate([(-1.8, -1.8), (1.8, -1.8), (-1.8, 1.8), (1.8, 1.8)]):
    #     curb = trimesh.creation.box(extents=[1.2, 0.06, 1.2])
    #     curb.apply_translation([cx, -0.48, cz])
    #     add_part(curb, [92, 95, 100], [180, 180, 90 + c_idx * 40])

    # 9. Horizontal Stone Ledges (aligned flush with closer +-4.85 perimeter)
    ledge_positions = [
        ([0.0, 1.62, -4.85], [9.6, 0.08, 0.16]),
        ([0.0, 1.62, 4.85], [9.6, 0.08, 0.16]),
        ([-4.85, 1.62, 0.0], [0.16, 0.08, 9.6]),
        ([4.85, 1.62, 0.0], [0.16, 0.08, 9.6]),
    ]
    for l_idx, (pos, size) in enumerate(ledge_positions):
        ledge = trimesh.creation.box(extents=size)
        ledge.apply_translation(pos)
        add_part(ledge, [152, 145, 132], [200, 140 + l_idx * 28, 180])

    return scene, crate_node, mesh_records


# ---------------------------------------------------------
# 2. FULL-SCENE ROTATION & PER-FRAME DISK EXPORT
# ---------------------------------------------------------
def export_rotated_scene_frames(
    scene, crate_node, mesh_records, output_dir="scene_frames", num_frames=16, width=512, height=512
):
    os.makedirs(f"{output_dir}/rgb", exist_ok=True)
    os.makedirs(f"{output_dir}/depth", exist_ok=True)
    os.makedirs(f"{output_dir}/canny", exist_ok=True)

    renderer = pyrender.OffscreenRenderer(viewport_width=width, viewport_height=height)
    camera = pyrender.PerspectiveCamera(yfov=np.pi / 4.2, aspectRatio=1.0)

    cam_pos = np.array([1.8, 3.8, 4.1])
    z_axis = cam_pos / np.linalg.norm(cam_pos)
    x_axis = np.cross(np.array([0.0, 1.0, 0.0]), z_axis)
    x_axis /= np.linalg.norm(x_axis)
    y_axis = np.cross(z_axis, x_axis)

    cam_pose = np.eye(4)
    cam_pose[:3, 0] = x_axis
    cam_pose[:3, 1] = y_axis
    cam_pose[:3, 2] = z_axis
    cam_pose[:3, 3] = cam_pos
    scene.add(camera, pose=cam_pose)

    rgb_paths = []
    depth_paths = []
    canny_paths = []
    GLOBAL_MIN_DEPTH = 4.5
    GLOBAL_MAX_DEPTH = 9.0

    for i in range(num_frames):
        # Rotate ONLY the crate model around the vertical Y-axis
        angle = (np.pi * i) / (num_frames - 1)
        rot_matrix = trimesh.transformations.rotation_matrix(angle, [0.0, 1.0, 0.0])
        scene.set_pose(crate_node, pose=rot_matrix)

        # 1. Render natural base RGB + high-contrast float32 depth
        scene.ambient_light = np.array([0.55, 0.55, 0.55])
        _apply_color_mode(mesh_records, mode="natural")
        color_natural, depth = renderer.render(scene)

        # 2. Save flat-shaded 3D scene render
        rgb_path = f"{output_dir}/rgb/frame_{i:03d}.png"
        Image.fromarray(color_natural).save(rgb_path)
        rgb_paths.append(rgb_path)

        # 3. Save normalized Depth map
        valid_mask = depth > 0
        depth_norm = np.zeros_like(depth, dtype=np.float32)
        clipped = np.clip(depth[valid_mask], GLOBAL_MIN_DEPTH, GLOBAL_MAX_DEPTH)
        linear = 1.0 - (clipped - GLOBAL_MIN_DEPTH) / (GLOBAL_MAX_DEPTH - GLOBAL_MIN_DEPTH)
        depth_norm[valid_mask] = 255.0 * (linear**1.8)
        d_path = f"{output_dir}/depth/frame_{i:03d}.png"
        Image.fromarray(depth_norm.astype(np.uint8)).save(d_path)
        depth_paths.append(d_path)

        # 4. Save Multi-Channel Color-ID Canny map
        scene.ambient_light = np.array([1.0, 1.0, 1.0])
        _apply_color_mode(mesh_records, mode="id")
        color_id, _ = renderer.render(scene)
        edge_r = cv2.Canny(color_id[:, :, 0], threshold1=10, threshold2=30)
        edge_g = cv2.Canny(color_id[:, :, 1], threshold1=10, threshold2=30)
        edge_b = cv2.Canny(color_id[:, :, 2], threshold1=10, threshold2=30)
        edges = np.maximum.reduce([edge_r, edge_g, edge_b])
        c_path = f"{output_dir}/canny/frame_{i:03d}.png"
        Image.fromarray(edges).save(c_path)
        canny_paths.append(c_path)

    renderer.delete()
    print(f"Saved {num_frames} 3D scene frames (rgb, depth, canny) to '{output_dir}/'")
    return depth_paths, canny_paths, rgb_paths


# ---------------------------------------------------------
# 3. TEMPORAL + DUAL-CONTROLNET RENDERER (Depth + Canny)
# ---------------------------------------------------------
def generate_video_from_saved_frames(
    depth_paths, canny_paths, rgb_paths, prompt, neg_prompt, output_path="worldlock_demo.mp4"
):
    model_id = "SG161222/Realistic_Vision_V5.1_noVAE"

    long_clip_id = "zer0int/LongCLIP-GmP-ViT-L-14"
    text_encoder = CLIPTextModel.from_pretrained(long_clip_id, torch_dtype=torch.float16)
    tokenizer = CLIPTokenizer.from_pretrained(long_clip_id)

    depth_maps = [Image.open(p).convert("RGB") for p in depth_paths]
    canny_maps = [Image.open(p).convert("RGB") for p in canny_paths]
    # rgb_maps = [Image.open(p).convert("RGB") for p in rgb_paths]

    # Use AnimateDiff v1.5.2 + DDIM (20 steps) for rich 8K micro-textures & realistic lighting
    adapter = MotionAdapter.from_pretrained(
        "guoyww/animatediff-motion-adapter-v1-5-2", torch_dtype=torch.float16
    )
    controlnet_depth = ControlNetModel.from_pretrained(
        "lllyasviel/control_v11f1p_sd15_depth", torch_dtype=torch.float16
    )
    controlnet_canny = ControlNetModel.from_pretrained(
        "lllyasviel/control_v11p_sd15_canny", torch_dtype=torch.float16
    )
    # controlnet_tile = ControlNetModel.from_pretrained(
    #     "lllyasviel/control_v11f1e_sd15_tile", torch_dtype=torch.float16
    # )
    vae = AutoencoderKL.from_pretrained("stabilityai/sd-vae-ft-mse", torch_dtype=torch.float16)

    pipe = AnimateDiffControlNetPipeline.from_pretrained(
        model_id,
        motion_adapter=adapter,
        controlnet=[controlnet_depth, controlnet_canny],
        vae=vae,
        text_encoder=text_encoder,
        tokenizer=tokenizer,
        torch_dtype=torch.float16,
    )

    pipe.scheduler = DDIMScheduler.from_pretrained(
        model_id,
        subfolder="scheduler",
        clip_sample=False,
        timestep_spacing="linspace",
        beta_schedule="linear",
        steps_offset=1,
    )

    # 4GB dedicated VRAM memory optimizations
    pipe.enable_free_noise(context_length=16, context_stride=4)
    pipe.vae.enable_slicing()
    pipe.enable_sequential_cpu_offload()

    with torch.inference_mode():
        output = pipe(
            prompt=prompt,
            negative_prompt=neg_prompt,
            num_frames=len(depth_maps),
            width=512,
            height=512,
            conditioning_frames=[depth_maps, canny_maps],
            controlnet_conditioning_scale=[0.45, 0.45],
            control_guidance_end=0.85,
            guidance_scale=6.5,
            num_inference_steps=20,
            generator=torch.Generator("cpu").manual_seed(42),
        )

    rendered_frames = [np.array(img) for img in output.frames[0]]
    imageio.mimsave(output_path, rendered_frames, fps=16)

    del pipe, adapter, controlnet_depth, controlnet_canny, vae
    gc.collect()
    torch.cuda.empty_cache()
    print(f"Saved consistent 3D-rotated video to {output_path}")


def _apply_color_mode(mesh_records, mode="natural"):
    for mesh, natural_rgb, id_rgb in mesh_records:
        rgb = natural_rgb if mode == "natural" else id_rgb
        color_rgba = [*(np.array(rgb) / 255.0), 1.0]
        for prim in mesh.primitives:
            prim.material.baseColorFactor = color_rgba


if __name__ == "__main__":
    print("Building 3D world with isolated crate node...")
    world, crate, records = create_3d_scene()

    print("Rotating crate model and saving per-frame RGB, Depth & Canny maps...")
    d_paths, c_paths, r_path = export_rotated_scene_frames(
        world, crate, records, output_dir="scene_frames", num_frames=16, width=512, height=512
    )

    print("Rendering AI video from saved scene frames...")
    generate_video_from_saved_frames(
        d_paths,
        c_paths,
        r_path,
        prompt=(
            "An oak wooden slatted crate sitting in the center on granite tiles, "
            "bright daylight, crisp shadows, 8k uhd"
        ),
        neg_prompt=(
            "wooden walls, wooden pillars, timber beams, burnished wood, "
            "pastry, bread, food, plants, trees, "
            "3d render, cgi, blender, untextured, smooth plastic, cartoon, "
            "twisted, wrapped, interwined, "
            "mattress, curtain, fabric, cloth, carpet, rug, tapestry, "
            "blurry, distorted, morphing, flickering, barrel, curved, warped, low quality, low resolution, jpeg artifacts"
        ),
    )
