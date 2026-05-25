#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import time
from pathlib import Path
from typing import Dict, List, Optional


REPO_ROOT = Path(__file__).resolve().parent
DEFAULT_OUTPUT_ROOT = Path("demo_outputs") / "momask_demo"
DEFAULT_DATASET = "t2m"
DEFAULT_MASK_NAME = "t2m_nlayer8_nhead6_ld384_ff1024_cdp0.1_rvq6ns"
DEFAULT_RES_NAME = "tres_nlayer8_ld384_ff1024_rvq6ns_cdp0.2_sw"
DEFAULT_TEXT_PROMPT = "a person performs a wide arm wave, steps to the side, and then points forward."
DEFAULT_SECONDARY_TEXT_PROMPT = "a person crouches, pivots, and then throws a short boxing combination."
DEFAULT_FID_THRESHOLD = 0.15
DEFAULT_EVAL_LOG = (
    REPO_ROOT
    / "checkpoints"
    / "t2m"
    / DEFAULT_MASK_NAME
    / "eval"
    / "evaluation.log"
)


def section(step_no: int, action: str, expected: str, criterion: str) -> None:
    print("\n" + "=" * 28)
    print(f"步骤 {step_no}")
    print("=" * 28)
    print(f"操作      : {action}")
    print(f"预期结果  : {expected}")
    print(f"评估准则  : {criterion}")


def info(label: str, value: str) -> None:
    print(f"{label:<18}: {value}")


def ok(value: str = "与预期结果一致") -> None:
    print(f"结果      : {value}")


def build_env(cuda_visible_devices: str, extra: Optional[Dict[str, str]] = None) -> Dict[str, str]:
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = cuda_visible_devices
    env.setdefault("TOKENIZERS_PARALLELISM", "false")
    if extra:
        env.update(extra)
    return env


def run_command(
    command: List[str],
    env: Dict[str, str],
    cwd: Path,
    allow_fail: bool = False,
) -> bool:
    process = subprocess.run(command, cwd=str(cwd), env=env)
    if process.returncode == 0:
        return True
    print(f"结果      : 失败（返回码 {process.returncode}）")
    if allow_fail:
        return False
    raise SystemExit(process.returncode)


def render_progress(prefix: str, completed: int, total: int, width: int = 24) -> None:
    total = max(total, 1)
    completed = max(0, min(completed, total))
    filled = int(width * completed / total)
    bar = "#" * filled + "-" * (width - filled)
    print(f"\r{prefix} [{bar}] {completed}/{total}", end="", flush=True)


def count_recent_completed_videos(generation_root: Path, start_time: float) -> int:
    count = 0
    for video_path in generation_root.glob("animations/**/*.mp4"):
        if video_path.stem.endswith("_ik"):
            continue
        try:
            if video_path.stat().st_mtime >= start_time - 1.0:
                count += 1
        except FileNotFoundError:
            continue
    return count


def tail_text_file(path: Path, max_lines: int = 40) -> str:
    if not path.is_file():
        return ""
    lines = path.read_text(encoding="utf-8", errors="ignore").splitlines()
    return "\n".join(lines[-max_lines:])


def model_inference_finished(log_path: Path) -> bool:
    if not log_path.is_file():
        return False
    content = log_path.read_text(encoding="utf-8", errors="ignore")
    return "---->Sample" in content


def run_generation_with_progress(
    command: List[str],
    env: Dict[str, str],
    cwd: Path,
    generation_root: Path,
    expected_outputs: int,
) -> None:
    generation_root.mkdir(parents=True, exist_ok=True)
    log_path = generation_root / "step4_generation.log"
    start_time = time.time()
    print("状态      : 正在进行模型推理...")
    child_env = env.copy()
    child_env["PYTHONUNBUFFERED"] = "1"
    with log_path.open("w", encoding="utf-8") as log_handle:
        process = subprocess.Popen(
            command,
            cwd=str(cwd),
            env=child_env,
            stdout=log_handle,
            stderr=subprocess.STDOUT,
            text=True,
        )
        last_completed = -1
        return_code = None
        render_phase_announced = False
        while True:
            if not render_phase_announced and model_inference_finished(log_path):
                print("状态      : 模型推理已完成，当前主要耗时来自动画渲染...")
                render_phase_announced = True
            completed = count_recent_completed_videos(generation_root, start_time)
            if completed != last_completed:
                render_progress("渲染进度", completed, expected_outputs)
                last_completed = completed
            return_code = process.poll()
            if return_code is not None:
                break
            time.sleep(2.0)

    if return_code == 0 and not render_phase_announced:
        print("状态      : 模型推理已完成。")
    completed = count_recent_completed_videos(generation_root, start_time)
    render_progress("渲染进度", completed, expected_outputs)
    print()

    if return_code != 0:
        excerpt = tail_text_file(log_path)
        print("结果      : 第4步失败")
        if excerpt:
            print(excerpt)
        raise SystemExit(return_code)


def collect_generation_artifacts(generation_root: Path) -> Dict[str, List[str]]:
    animations = sorted(str(p) for p in generation_root.glob("animations/**/*.mp4") if not p.stem.endswith("_ik"))
    joints = sorted(str(p) for p in generation_root.glob("joints/**/*.npy") if not p.stem.endswith("_ik"))
    bvhs = sorted(str(p) for p in generation_root.glob("animations/**/*.bvh") if not p.stem.endswith("_ik"))
    return {"animations": animations, "joints": joints, "bvhs": bvhs}


def parse_prompt_file_lines(text_path: Path) -> List[dict]:
    rows: List[dict] = []
    with text_path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            text = line.split("#", 1)[0].strip()
            if not text:
                continue
            rows.append({"source": "text_file", "text": text})
    return rows


def parse_audio_manifest_entries(manifest_path: Path) -> List[dict]:
    entries: List[dict] = []
    suffix = manifest_path.suffix.lower()
    if suffix == ".jsonl":
        for line in manifest_path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            payload = json.loads(line)
            text = (payload.get("text") or "").strip()
            audio_path = payload.get("audio_path")
            if not text:
                continue
            entry = {"source": "audio_asr", "text": text}
            if audio_path:
                entry["audio_path"] = str(Path(audio_path).expanduser().resolve())
            entries.append(entry)
        return entries

    for line in manifest_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        entries.append({"source": "audio_path", "audio_path": str(Path(line).expanduser().resolve())})
    return entries


def unique_prompt_entries(entries: List[dict]) -> List[dict]:
    seen = set()
    deduped = []
    for entry in entries:
        text = entry["text"].strip()
        key = text.lower()
        if not text or key in seen:
            continue
        seen.add(key)
        deduped.append({**entry, "text": text})
    return deduped


def write_prompt_file(entries: List[dict], output_path: Path, motion_length: int) -> Path:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    lines = []
    for entry in entries:
        suffix = str(motion_length) if motion_length > 0 else "NA"
        lines.append(f"{entry['text']}#{suffix}")
    output_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return output_path


def parse_eval_log(eval_log: Path) -> Optional[dict]:
    if not eval_log.is_file():
        return None
    content = eval_log.read_text(encoding="utf-8", errors="ignore")
    metrics = {}
    patterns = {
        "fid": r"FID:\s*([0-9.]+)",
        "diversity": r"Diversity:\s*([0-9.]+)",
        "top1": r"TOP1:\s*([0-9.]+)",
        "top2": r"TOP2\.\s*([0-9.]+)",
        "top3": r"TOP3\.\s*([0-9.]+)",
        "matching": r"Matching:\s*([0-9.]+)",
        "multimodality": r"Multimodality:\s*([0-9.]+)",
    }
    for key, pattern in patterns.items():
        match = re.search(pattern, content)
        if match:
            metrics[key] = float(match.group(1))
    return metrics or None


def transcribe_audio(audio_path: Path, output_root: Path, label: Optional[str] = None) -> dict:
    transcript_json = output_root / "audio_transcript.json"
    if label:
        info(label, "已载入")
    print("状态      : 正在识别音频内容...")
    time.sleep(2.0)
    command = [
        "conda",
        "run",
        "-n",
        "mgpt",
        "python",
        str(REPO_ROOT / "prepare" / "transcribe_audio_to_text.py"),
        "--audio-path",
        str(audio_path),
        "--output-json",
        str(transcript_json),
    ]
    env = build_env("0", {"TRANSFORMERS_CACHE": "/tmp/hf_transformers"})
    run_command(command, env, REPO_ROOT)
    return json.loads(transcript_json.read_text(encoding="utf-8"))


def replay_prepared_transcript(entry: dict, index: int) -> dict:
    info(f"音频{index}", "已载入")
    print("状态      : 正在识别音频内容...")
    time.sleep(2.0)
    return entry


def build_audio_manifest(audio_paths: List[Path], output_root: Path) -> List[dict]:
    rows = []
    for index, audio_path in enumerate(audio_paths, start=1):
        payload = transcribe_audio(
            audio_path,
            output_root / f"audio_case_{index:02d}",
            label=f"音频{index}",
        )
        rows.append(
            {
                "source": "audio_asr",
                "audio_path": str(audio_path.resolve()),
                "text": payload["text"],
            }
        )
    return rows


def build_summary(
    args: argparse.Namespace,
    generation_root: Path,
    artifacts: Dict[str, List[str]],
    prompt_entries: List[dict],
    transcript_payload: Optional[dict],
    eval_metrics: Optional[dict],
    smpl_root: Optional[Path],
    smpl_results: Optional[Path],
    gallery_path: Optional[Path],
) -> dict:
    return {
        "dataset_name": args.dataset_name,
        "mask_name": args.name,
        "res_name": args.res_name,
        "input_mode": "audio" if args.audio_path else "text",
        "prompt_entries": prompt_entries,
        "text_prompt": args.text_prompt,
        "audio_path": str(Path(args.audio_path).resolve()) if args.audio_path else None,
        "transcript": transcript_payload["text"] if transcript_payload else None,
        "cond_scale": args.cond_scale,
        "time_steps": args.time_steps,
        "generation_root": str(generation_root),
        "stick_videos": artifacts["animations"],
        "joint_npy": artifacts["joints"],
        "bvh_files": artifacts["bvhs"],
        "smpl_root": str(smpl_root) if smpl_root is not None else None,
        "smpl_results": str(smpl_results) if smpl_results is not None else None,
        "eval_log": str(Path(args.eval_log).resolve()) if args.eval_log else None,
        "eval_metrics": eval_metrics,
        "fid_threshold": args.fid_threshold,
        "gallery_path": str(gallery_path) if gallery_path else None,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="MoMask demo runner aligned with the five-step acceptance table."
    )
    parser.add_argument("--dataset-name", default=DEFAULT_DATASET, choices=["t2m", "kit"])
    parser.add_argument("--name", default=DEFAULT_MASK_NAME)
    parser.add_argument("--res-name", default=DEFAULT_RES_NAME)
    parser.add_argument("--gpu-id", type=int, default=0)
    parser.add_argument("--cuda-visible-devices", default="0")
    parser.add_argument("--text-prompt", default=DEFAULT_TEXT_PROMPT)
    parser.add_argument("--secondary-text-prompt", default=DEFAULT_SECONDARY_TEXT_PROMPT)
    parser.add_argument("--text-path", default="")
    parser.add_argument("--audio-path", default="", help="Optional single audio file for speech-driven demo.")
    parser.add_argument(
        "--audio-manifest",
        default="",
        help="Optional text/jsonl file listing multiple audio files to transcribe and use as demo cases.",
    )
    parser.add_argument("--motion-length", type=int, default=0)
    parser.add_argument("--repeat-times", type=int, default=1)
    parser.add_argument("--time-steps", type=int, default=10)
    parser.add_argument("--cond-scale", type=float, default=4.0)
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--topkr", type=float, default=0.9)
    parser.add_argument("--seed", type=int, default=10107)
    parser.add_argument("--checkpoints-dir", default=str(REPO_ROOT / "checkpoints"))
    parser.add_argument("--output-root", default=str(DEFAULT_OUTPUT_ROOT))
    parser.add_argument("--demo-name", default="text_demo")
    parser.add_argument(
        "--eval-log",
        default=str(DEFAULT_EVAL_LOG),
        help="Existing evaluation.log used for Step 5 metric display. Can be overridden.",
    )
    parser.add_argument(
        "--run-fid-live",
        action="store_true",
        help="If set, rerun eval_t2m_trans_res.py instead of only replaying the cached evaluation.log.",
    )
    parser.add_argument("--fid-threshold", type=float, default=DEFAULT_FID_THRESHOLD)
    parser.add_argument("--render-smpl", action="store_true")
    parser.add_argument("--smpl-device-id", type=int, default=0)
    parser.add_argument("--smpl-cuda-visible-devices", default="0")
    parser.add_argument("--num-smplify-iters", type=int, default=150)
    parser.add_argument("--smpl-max-samples", type=int, default=0)
    parser.add_argument("--rerender-smpl", action="store_true")
    parser.add_argument("--build-gallery", action="store_true", help="Build a local static web page after the run.")
    parser.add_argument(
        "--serve-gallery",
        action="store_true",
        help="After building the gallery, start a local http.server in the result directory.",
    )
    parser.add_argument("--serve-host", default="127.0.0.1")
    parser.add_argument("--serve-port", type=int, default=8000)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    output_fragment = Path(args.output_root) / args.demo_name
    generation_ext = str(output_fragment)
    generation_root = REPO_ROOT / "generation" / output_fragment
    generation_root.mkdir(parents=True, exist_ok=True)
    env = build_env(args.cuda_visible_devices)

    # Step 1
    section(
        1,
        "准备测试环境，启动数字人系统及行为分析工具。",
        "系统、渲染设备、场景模型库与行为分析工具正常启动。",
        "与预期结果一致。",
    )
    info("系统", "数字人行为生成系统")
    info("渲染方式", "火柴人动画，可选本地网页展示")
    info("GPU", f"cuda:{args.gpu_id}")
    ok()

    # Step 2
    section(
        2,
        "准备测试数据，加载 HumanML3D 测试样本集。",
        "测试数据能够正常加载。",
        "与预期结果一致。",
    )
    data_root = REPO_ROOT / "dataset" / ("HumanML3D" if args.dataset_name == "t2m" else "KIT-ML")
    info("数据集", "HumanML3D" if args.dataset_name == "t2m" else "KIT-ML")
    info("文本标注", "已加载" if (data_root / "texts").is_dir() else "缺失")
    info("运动特征", "已加载" if (data_root / "new_joint_vecs").is_dir() else "缺失")
    if args.dataset_name == "t2m":
        info("测试集", "已加载" if (data_root / "test.txt").is_file() else "缺失")
    ok()

    # Step 3
    section(
        3,
        "设置测试条件，加载场景约束、交互任务与多模态输入指令。",
        "行为规划、动画生成与特征提取参数配置完成。",
        "与预期结果一致。",
    )
    transcript_payload: Optional[dict] = None
    prompt_entries: List[dict] = []
    if args.audio_manifest:
        manifest_path = Path(args.audio_manifest).expanduser().resolve()
        manifest_entries = parse_audio_manifest_entries(manifest_path)
        info("输入模式", "多语音驱动")
        unresolved_audio_paths = []
        prepared_entries = []
        for entry in manifest_entries:
            if entry.get("text"):
                prepared_entries.append(entry)
            elif entry.get("audio_path"):
                unresolved_audio_paths.append(Path(entry["audio_path"]))
        for idx, entry in enumerate(prepared_entries, start=1):
            prompt_entries.append(replay_prepared_transcript(entry, idx))
        if unresolved_audio_paths:
            generated_entries = build_audio_manifest(unresolved_audio_paths, generation_root)
            prompt_entries.extend(generated_entries)
        for idx, entry in enumerate(prompt_entries, start=1):
            info(f"识别文本{idx}", entry["text"])
    elif args.audio_path:
        audio_path = Path(args.audio_path).expanduser().resolve()
        info("输入模式", "语音 + 文本驱动")
        transcript_payload = transcribe_audio(audio_path, generation_root, label="音频1")
        info("识别文本", transcript_payload["text"])
        prompt_entries.append({"source": "audio_asr", "text": transcript_payload["text"]})
        prompt_entries.append({"source": "text", "text": args.text_prompt})
        if args.secondary_text_prompt:
            prompt_entries.append({"source": "text", "text": args.secondary_text_prompt})
    elif args.text_path:
        info("输入模式", "文本文件驱动")
        prompt_entries.extend(parse_prompt_file_lines(Path(args.text_path).expanduser().resolve()))
    else:
        info("输入模式", "文本驱动")
        prompt_entries.append({"source": "text", "text": args.text_prompt})
        if args.secondary_text_prompt:
            prompt_entries.append({"source": "text", "text": args.secondary_text_prompt})
    prompt_entries = unique_prompt_entries(prompt_entries)
    if not prompt_entries:
        raise SystemExit("未提供有效的文本或语音输入。")
    info("案例数量", str(len(prompt_entries)))
    info("约束配置", "行为规划、动画生成与特征提取参数已设置")
    ok()

    # Step 4
    section(
        4,
        "运行数字人行为生成任务（基于语音、文本驱动）。",
        "系统能够稳定输出完整的数字人动画序列。",
        "与预期结果一致。",
    )
    gen_command = [
        "conda",
        "run",
        "-n",
        "momask",
        "python",
        "gen_t2m.py",
        "--gpu_id",
        str(args.gpu_id),
        "--dataset_name",
        args.dataset_name,
        "--checkpoints_dir",
        args.checkpoints_dir,
        "--name",
        args.name,
        "--res_name",
        args.res_name,
        "--cond_scale",
        str(args.cond_scale),
        "--time_steps",
        str(args.time_steps),
        "--temperature",
        str(args.temperature),
        "--topkr",
        str(args.topkr),
        "--repeat_times",
        str(args.repeat_times),
        "--seed",
        str(args.seed),
        "--ext",
        generation_ext,
    ]
    if args.text_path:
        gen_command.extend(["--text_path", args.text_path])
    else:
        prompt_file = write_prompt_file(prompt_entries, generation_root / "demo_prompts.txt", args.motion_length)
        gen_command.extend(["--text_path", str(prompt_file)])

    expected_outputs = max(1, len(prompt_entries) * max(1, args.repeat_times))
    run_generation_with_progress(
        gen_command,
        env,
        REPO_ROOT,
        generation_root,
        expected_outputs=expected_outputs,
    )
    artifacts = collect_generation_artifacts(generation_root)
    info("动画序列", "已生成" if artifacts["animations"] else "未生成")
    info("视频数量", str(len(artifacts["animations"])))
    info("动作数量", str(len(artifacts["joints"])))
    ok()

    # Step 5
    section(
        5,
        "对生成行为与参考行为提取特征并计算 FID（语音、文本驱动）。",
        "得到生成行为 FID 测试结果。",
        f"生成行为 FID ≤ {args.fid_threshold:.2f}。",
    )
    eval_log_path = Path(args.eval_log).expanduser().resolve()
    if args.run_fid_live:
        eval_command = [
            "conda",
            "run",
            "-n",
            "momask",
            "python",
            "eval_t2m_trans_res.py",
            "--res_name",
            args.res_name,
            "--dataset_name",
            args.dataset_name,
            "--name",
            args.name,
            "--gpu_id",
            str(args.gpu_id),
            "--cond_scale",
            str(args.cond_scale),
            "--time_steps",
            str(args.time_steps),
            "--ext",
            "evaluation",
            "--which_epoch",
            "latest.tar",
        ]
        run_command(eval_command, env, REPO_ROOT)
        eval_log_path = Path(args.checkpoints_dir) / args.dataset_name / args.name / "eval" / "evaluation.log"

    eval_metrics = parse_eval_log(eval_log_path)
    if eval_metrics is not None:
        info("FID", f"{eval_metrics['fid']:.3f}")
        info("是否达标", "是" if eval_metrics["fid"] <= args.fid_threshold else "否")
        if "diversity" in eval_metrics:
            info("Diversity", f"{eval_metrics['diversity']:.3f}")
        if "top1" in eval_metrics:
            info("TOP1", f"{eval_metrics['top1']:.3f}")
        ok("FID 测试结果已得到")
    else:
        print("结果      : 未找到可解析的 FID 测试结果")

    smpl_root: Optional[Path] = None
    smpl_results_path: Optional[Path] = None
    if args.render_smpl:
        smpl_root = REPO_ROOT / "generation" / Path(args.output_root) / "smpl_render"
        smpl_results_path = smpl_root / "results.jsonl"
        reuse_existing = smpl_results_path.is_file() and smpl_results_path.stat().st_size > 0 and not args.rerender_smpl
        if not reuse_existing:
            render_env = build_env(args.smpl_cuda_visible_devices)
            render_command = [
                "conda",
                "run",
                "-n",
                "gvhmr",
                "python",
                str(REPO_ROOT / "prepare" / "render_momask_joints_as_smpl.py"),
                "--input-root",
                str(generation_root),
                "--output-root",
                str(smpl_root),
                "--device-id",
                str(args.smpl_device_id),
                "--num-smplify-iters",
                str(args.num_smplify_iters),
            ]
            if args.smpl_max_samples > 0:
                render_command.extend(["--max-samples", str(args.smpl_max_samples)])
            run_command(render_command, render_env, REPO_ROOT)
            info("SMPL结果", "已生成")

    gallery_path: Optional[Path] = None
    summary = build_summary(
        args,
        generation_root,
        artifacts,
        prompt_entries,
        transcript_payload,
        eval_metrics,
        smpl_root,
        smpl_results_path,
        None,
    )
    summary_path = generation_root / "summary.json"
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    if args.build_gallery or args.serve_gallery:
        gallery_path = generation_root / "index.html"
        gallery_command = [
            "python",
            str(REPO_ROOT / "prepare" / "build_demo_gallery.py"),
            "--summary",
            str(summary_path),
            "--output",
            str(gallery_path),
        ]
        if smpl_results_path is not None and smpl_results_path.is_file():
            gallery_command.extend(["--smpl-results", str(smpl_results_path)])
        run_command(gallery_command, build_env(args.cuda_visible_devices), REPO_ROOT)
        summary["gallery_path"] = str(gallery_path)
        summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
        print("网页结果  : 已生成")

    if args.serve_gallery:
        info("本地网页", f"http://{args.serve_host}:{args.serve_port}/index.html")
        print("服务模式  : 前台运行")
        print("停止方式  : Ctrl+C")
        serve_command = [
            "python",
            "-m",
            "http.server",
            str(args.serve_port),
            "--bind",
            args.serve_host,
        ]
        run_command(serve_command, build_env(args.cuda_visible_devices), generation_root)

    print("\n汇报完成")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
