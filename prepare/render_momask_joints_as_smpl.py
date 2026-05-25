#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import List

import cv2
import numpy as np
import torch
from tqdm import tqdm


REPO_ROOT = Path(__file__).resolve().parents[1]
MOTION23_ROOT = REPO_ROOT.parent / "Motion-2-to-3"
GVHMR_ROOT = REPO_ROOT.parent / "MyGVHMR"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Render MoMask joint outputs as SMPL mesh videos."
    )
    parser.add_argument("--input-root", type=Path, required=True, help="MoMask generation root containing joints/**/*.npy.")
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--device-id", type=int, default=0)
    parser.add_argument("--num-smplify-iters", type=int, default=150)
    parser.add_argument("--max-samples", type=int, default=0)
    parser.add_argument("--fps", type=int, default=20)
    return parser.parse_args()


def load_motion23_modules():
    sys.path.insert(0, str(MOTION23_ROOT))
    from hmr4d.utils.phc.pos2smpl import convert_pos_to_smpl
    from hmr4d.utils.smplx_utils import make_smplx
    from hmr4d.utils.vis.renderer import Renderer, get_global_cameras_static, get_ground_params_from_points
    from hmr4d.utils.geo_transform import apply_T_on_points, compute_T_ayfz2ay

    return {
        "convert_pos_to_smpl": convert_pos_to_smpl,
        "make_smplx": make_smplx,
        "Renderer": Renderer,
        "get_global_cameras_static": get_global_cameras_static,
        "get_ground_params_from_points": get_ground_params_from_points,
        "apply_T_on_points": apply_T_on_points,
        "compute_T_ayfz2ay": compute_T_ayfz2ay,
    }


def ensure_smplh_symlink() -> bool:
    motion_body_root = MOTION23_ROOT / "inputs/checkpoints/body_models"
    motion_smplh = motion_body_root / "smplh"
    gvhmr_smplh = GVHMR_ROOT / "inputs/checkpoints/body_models/smplh"

    if motion_smplh.exists():
        return True
    if not gvhmr_smplh.exists():
        return False

    motion_body_root.mkdir(parents=True, exist_ok=True)
    if motion_smplh.is_symlink() or motion_smplh.exists():
        return True
    rel_target = os.path.relpath(str(gvhmr_smplh), str(motion_smplh.parent))
    motion_smplh.symlink_to(rel_target)
    return True


def save_video_cv2(frames: List[np.ndarray], video_path: Path, fps: int) -> None:
    if not frames:
        raise ValueError("No frames to save.")
    height, width = frames[0].shape[:2]
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(video_path), fourcc, fps, (width, height))
    if not writer.isOpened():
        raise RuntimeError(f"Failed to open video writer for {video_path}")
    try:
        for frame in frames:
            if frame.shape[:2] != (height, width):
                raise ValueError("Inconsistent frame size while writing video.")
            writer.write(cv2.cvtColor(frame, cv2.COLOR_RGB2BGR))
    finally:
        writer.release()


def move_to_start_point_face_z(
    verts: torch.Tensor,
    joints: torch.Tensor,
    compute_T_ayfz2ay,
    apply_T_on_points,
):
    verts = verts.clone()
    joints = joints.clone()

    offset = joints[0, 0].clone()
    offset[1] = verts[:, :, 1].min()

    verts = verts - offset
    joints = joints - offset

    T_ay2ayfz = compute_T_ayfz2ay(joints[[0]], inverse=True)
    verts = apply_T_on_points(verts, T_ay2ayfz)
    joints = apply_T_on_points(joints, T_ay2ayfz)
    return verts, joints


def render_single_motion(
    joint_path: Path,
    output_dir: Path,
    device_id: int,
    num_smplify_iters: int,
    fps: int,
    modules,
) -> dict:
    convert_pos_to_smpl = modules["convert_pos_to_smpl"]
    make_smplx = modules["make_smplx"]
    Renderer = modules["Renderer"]
    get_global_cameras_static = modules["get_global_cameras_static"]
    get_ground_params_from_points = modules["get_ground_params_from_points"]
    apply_T_on_points = modules["apply_T_on_points"]
    compute_T_ayfz2ay = modules["compute_T_ayfz2ay"]
    joints = np.load(joint_path)
    joints_tensor = torch.tensor(joints, dtype=torch.float32)

    cwd_prev = Path.cwd()
    os.chdir(MOTION23_ROOT)
    try:
        has_smplh = ensure_smplh_symlink()
        smpl_pose = convert_pos_to_smpl(
            joints_tensor,
            device=device_id,
            cuda=True,
            num_smplify_iters=num_smplify_iters,
        )
        transl = smpl_pose[:, :3]
        global_orient = smpl_pose[:, 3:6]
        body_pose = smpl_pose[:, 6:]

        render_model_type = "rich-smplh" if has_smplh else "rich-smplx"
        smpl_model = make_smplx(render_model_type, gender="neutral").cuda().eval()
        smpl_out = smpl_model(
            transl=transl,
            global_orient=global_orient,
            body_pose=body_pose,
        )
        vertices = smpl_out.vertices.detach()
        fit_joints = smpl_out.joints[:, :22].detach()
        faces = smpl_model.bm.faces
    finally:
        os.chdir(cwd_prev)

    verts_glob, joints_glob = move_to_start_point_face_z(
        vertices,
        fit_joints,
        compute_T_ayfz2ay,
        apply_T_on_points,
    )

    width, height = 960, 960
    K = torch.tensor(
        [[900.0, 0.0, width / 2.0], [0.0, 900.0, height / 2.0], [0.0, 0.0, 1.0]],
        dtype=torch.float32,
        device="cuda",
    )

    renderer = Renderer(width, height, device="cuda", faces=faces, K=K)
    global_R, global_T, global_lights = get_global_cameras_static(
        verts_glob.cpu(),
        beta=2.0,
        cam_height_degree=20,
        target_center_height=1.0,
    )
    scale, cx, cz = get_ground_params_from_points(joints_glob[:, 0], verts_glob)
    renderer.set_ground(scale * 1.5, cx, cz)
    color = torch.ones(3, device="cuda", dtype=torch.float32) * 0.8

    frames: List[np.ndarray] = []
    for frame_idx in range(verts_glob.shape[0]):
        cameras = renderer.create_camera(global_R[frame_idx], global_T[frame_idx])
        image = renderer.render_with_ground(verts_glob[[frame_idx]], color[None], cameras, global_lights)
        frames.append(image)

    output_dir.mkdir(parents=True, exist_ok=True)
    stem = joint_path.stem
    mesh_video = output_dir / f"{stem}_smpl.mp4"
    joint_cache = output_dir / f"{stem}_fit_joints.npy"
    smpl_param_cache = output_dir / f"{stem}_smpl_pose.pt"
    save_video_cv2(frames, mesh_video, fps=fps)
    np.save(joint_cache, fit_joints.cpu().numpy())
    torch.save(
        {
            "transl": transl.detach().cpu(),
            "global_orient": global_orient.detach().cpu(),
            "body_pose": body_pose.detach().cpu(),
        },
        smpl_param_cache,
    )
    return {
        "joint_path": str(joint_path),
        "mesh_video": str(mesh_video),
        "fit_joints": str(joint_cache),
        "smpl_pose": str(smpl_param_cache),
    }


def main() -> int:
    args = parse_args()
    modules = load_motion23_modules()

    joint_paths = sorted(
        p for p in args.input_root.glob("joints/**/*.npy") if not p.stem.endswith("_ik")
    )
    if args.max_samples > 0:
        joint_paths = joint_paths[: args.max_samples]

    if not joint_paths:
        raise FileNotFoundError(f"No generated joint files found under {args.input_root}")

    args.output_root.mkdir(parents=True, exist_ok=True)
    rows = []
    for joint_path in tqdm(joint_paths, desc="render smpl"):
        relative_parent = joint_path.parent.relative_to(args.input_root / "joints")
        output_dir = args.output_root / relative_parent
        rows.append(
            render_single_motion(
                joint_path=joint_path,
                output_dir=output_dir,
                device_id=args.device_id,
                num_smplify_iters=args.num_smplify_iters,
                fps=args.fps,
                modules=modules,
            )
        )

    manifest_path = args.output_root / "results.jsonl"
    with manifest_path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row) + "\n")

    print(f"rendered={len(rows)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
