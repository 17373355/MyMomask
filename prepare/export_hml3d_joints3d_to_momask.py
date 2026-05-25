import argparse
from pathlib import Path
import sys

import numpy as np
import torch
from tqdm import tqdm


def parse_args():
    parser = argparse.ArgumentParser(
        description="Convert a packed HumanML3D joints3d.pth into MoMask-style new_joint_vecs/*.npy files."
    )
    parser.add_argument(
        "--dataset-root",
        type=Path,
        default=Path("dataset/HumanML3D"),
        help="HumanML3D root containing joints3d.pth, split txt files, and texts/.",
    )
    parser.add_argument(
        "--split",
        type=str,
        default="all",
        choices=["all", "train", "val", "test", "train_val"],
        help="Which split list to export. Use 'all' to export every id listed in all.txt.",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=0,
        help="Optional cap on the number of ids to export, for smoke testing.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Overwrite existing new_joint_vecs/*.npy files.",
    )
    parser.add_argument(
        "--export-new-joints",
        action="store_true",
        help="Also export recovered new_joints/*.npy files.",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    dataset_root = args.dataset_root.resolve()
    pth_path = dataset_root / "joints3d.pth"
    if not pth_path.exists():
        raise FileNotFoundError(f"Missing joints3d.pth: {pth_path}")

    split_file = dataset_root / f"{args.split}.txt"
    if not split_file.exists():
        raise FileNotFoundError(f"Missing split file: {split_file}")

    sys.path.insert(0, str((Path(__file__).resolve().parents[1]).resolve()))
    import utils.motion_process as mp
    from common.skeleton import Skeleton
    from utils.paramUtil import t2m_kinematic_chain, t2m_raw_offsets

    motion_files = torch.load(pth_path, map_location="cpu")

    ids = [line.strip() for line in split_file.read_text().splitlines() if line.strip()]
    if args.limit > 0:
        ids = ids[: args.limit]

    if not ids:
        raise RuntimeError(f"No ids found in split file: {split_file}")

    # Match the original T2M preprocessing setup in utils/motion_process.py.
    mp.l_idx1, mp.l_idx2 = 5, 8
    mp.fid_r, mp.fid_l = [8, 11], [7, 10]
    mp.face_joint_indx = [2, 1, 17, 16]
    mp.r_hip, mp.l_hip = 2, 1
    mp.joints_num = 22
    mp.n_raw_offsets = torch.from_numpy(t2m_raw_offsets)
    mp.kinematic_chain = t2m_kinematic_chain

    # Reproduce the original T2M target skeleton initialization used by the preprocessing code.
    example_key = "000021.npy"
    if example_key not in motion_files:
        raise KeyError(f"Required target-skeleton reference {example_key} not found in {pth_path}")
    example_data = motion_files[example_key]["joints3d"]
    if isinstance(example_data, torch.Tensor):
        example_data = example_data.cpu()
    else:
        example_data = torch.from_numpy(np.asarray(example_data, dtype=np.float32))
    tgt_skel = Skeleton(mp.n_raw_offsets, mp.kinematic_chain, "cpu")
    mp.tgt_offsets = tgt_skel.get_offsets_joints(example_data[0])

    new_joint_vecs_dir = dataset_root / "new_joint_vecs"
    new_joint_vecs_dir.mkdir(parents=True, exist_ok=True)

    new_joints_dir = dataset_root / "new_joints"
    if args.export_new_joints:
        new_joints_dir.mkdir(parents=True, exist_ok=True)

    exported = 0
    skipped_existing = 0
    missing_motion = []
    failed = []

    for seq_id in tqdm(ids, desc=f"export {args.split}"):
        key = f"{seq_id}.npy"
        out_vec = new_joint_vecs_dir / key
        out_joint = new_joints_dir / key

        if out_vec.exists() and not args.overwrite:
            skipped_existing += 1
            continue

        if key not in motion_files:
            missing_motion.append(seq_id)
            continue

        try:
            source_data = motion_files[key]["joints3d"]
            if isinstance(source_data, torch.Tensor):
                source_data = source_data.cpu().numpy()
            source_data = np.asarray(source_data, dtype=np.float32)

            data, _, _, _ = mp.process_file(source_data.copy(), 0.002)
            np.save(out_vec, data.astype(np.float32))

            if args.export_new_joints:
                rec_ric_data = mp.recover_from_ric(torch.from_numpy(data).unsqueeze(0).float(), mp.joints_num)
                np.save(out_joint, rec_ric_data.squeeze(0).cpu().numpy().astype(np.float32))

            exported += 1
        except Exception as exc:
            failed.append((seq_id, str(exc)))

    print(f"dataset_root={dataset_root}")
    print(f"split={args.split}")
    print(f"requested={len(ids)}")
    print(f"exported={exported}")
    print(f"skipped_existing={skipped_existing}")
    print(f"missing_motion={len(missing_motion)}")
    print(f"failed={len(failed)}")

    if missing_motion:
        print("missing_motion_examples=", missing_motion[:10])
    if failed:
        print("failed_examples=", failed[:10])


if __name__ == "__main__":
    main()
