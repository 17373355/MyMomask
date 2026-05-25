#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import os
from html import escape
from pathlib import Path
from typing import List, Optional


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build a static HTML gallery for MoMask demo outputs.")
    parser.add_argument("--summary", type=Path, required=True, help="Path to generation summary.json")
    parser.add_argument("--smpl-results", type=Path, default=None, help="Optional results.jsonl from SMPL rendering")
    parser.add_argument("--output", type=Path, required=True, help="Path to output index.html")
    return parser.parse_args()


def read_jsonl(path: Optional[Path]) -> List[dict]:
    if path is None or not path.is_file():
        return []
    rows = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def stage_asset(path: str, asset_root: Path, category: str, slot: str) -> str:
    src = Path(path).resolve()
    target_dir = asset_root / category
    target_dir.mkdir(parents=True, exist_ok=True)
    target_name = f"{slot}_{src.name}"
    dst = target_dir / target_name
    if dst.exists() or dst.is_symlink():
        if dst.is_symlink() and Path(os.readlink(dst)).name == src.name:
            return str(Path("_gallery_assets") / category / target_name)
        dst.unlink()
    rel_target = os.path.relpath(str(src), str(dst.parent))
    dst.symlink_to(rel_target)
    return str(Path("_gallery_assets") / category / target_name)


def video_card(title: str, video_path: str, extra_lines: List[str], audio_path: Optional[str] = None) -> str:
    extra_html = "".join(f"<div class='meta'>{escape(line)}</div>" for line in extra_lines)
    audio_html = ""
    if audio_path:
        audio_html = f"""
      <audio controls preload="metadata">
        <source src="{escape(audio_path)}">
      </audio>
        """
    return f"""
    <section class="card">
      <div class="card-title">{escape(title)}</div>
      <video controls preload="metadata" playsinline>
        <source src="{escape(video_path)}" type="video/mp4">
      </video>
      {audio_html}
      {extra_html}
    </section>
    """


def main() -> int:
    args = parse_args()
    summary = json.loads(args.summary.read_text(encoding="utf-8"))
    smpl_rows = read_jsonl(args.smpl_results)

    generation_root = Path(summary["generation_root"]).resolve()
    output_root = args.output.resolve().parent
    asset_root = output_root / "_gallery_assets"

    prompt_entries = summary.get("prompt_entries") or []
    stick_cards = []
    for idx, video_path in enumerate(summary.get("stick_videos", []), start=1):
        prompt_text = ""
        prompt_source = ""
        prompt_audio = ""
        if idx - 1 < len(prompt_entries):
            prompt_text = prompt_entries[idx - 1].get("text", "")
            prompt_source = prompt_entries[idx - 1].get("source", "")
            prompt_audio = prompt_entries[idx - 1].get("audio_path", "")
        staged_video = stage_asset(video_path, asset_root, "video", f"stick_{idx}")
        staged_audio = stage_asset(prompt_audio, asset_root, "audio", f"audio_{idx}") if prompt_audio else None
        stick_cards.append(
            video_card(
                title=f"案例{idx} 火柴人",
                video_path=staged_video,
                extra_lines=[
                    *( [f"source: {prompt_source}"] if prompt_source else [] ),
                    *( [f"prompt: {prompt_text}"] if prompt_text else [] ),
                ],
                audio_path=staged_audio,
            )
        )

    smpl_cards = []
    for idx, row in enumerate(smpl_rows, start=1):
        staged_video = stage_asset(row["mesh_video"], asset_root, "smpl", f"smpl_{idx}")
        smpl_cards.append(
            video_card(
                title=f"案例{idx} SMPL",
                video_path=staged_video,
                extra_lines=[f"joint: {row['joint_path']}"],
            )
        )

    metrics = summary.get("eval_metrics") or {}
    audio_loaded = bool(summary.get("audio_path")) or any(entry.get("audio_path") for entry in prompt_entries)
    transcript_text = summary.get("transcript")
    if not transcript_text and prompt_entries:
        transcript_text = " / ".join(entry.get("text", "") for entry in prompt_entries if entry.get("text"))
    html = f"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>课题2 指标3“生成行为FID”测试方法</title>
  <style>
    :root {{
      --bg: #f2efe8;
      --ink: #171717;
      --muted: #5c5c5c;
      --card: #fffdf8;
      --line: #d8d0c2;
      --accent: #b24a2c;
    }}
    body {{
      margin: 0;
      font-family: Georgia, "Times New Roman", serif;
      background: radial-gradient(circle at top left, #fffaf0, var(--bg));
      color: var(--ink);
    }}
    main {{
      max-width: 1200px;
      margin: 0 auto;
      padding: 32px 20px 64px;
    }}
    h1 {{
      margin: 0 0 8px;
      font-size: 42px;
      line-height: 1.05;
    }}
    .sub {{
      color: var(--muted);
      margin-bottom: 24px;
    }}
    .facts {{
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(220px, 1fr));
      gap: 12px;
      margin-bottom: 28px;
    }}
    .fact {{
      background: var(--card);
      border: 1px solid var(--line);
      padding: 14px 16px;
    }}
    .fact-label {{
      color: var(--muted);
      font-size: 13px;
      text-transform: uppercase;
      letter-spacing: 0.08em;
    }}
    .fact-value {{
      font-size: 18px;
      margin-top: 6px;
    }}
    h2 {{
      margin-top: 36px;
      border-top: 2px solid var(--accent);
      padding-top: 12px;
      font-size: 26px;
    }}
    .grid {{
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(320px, 1fr));
      gap: 18px;
    }}
    .card {{
      background: var(--card);
      border: 1px solid var(--line);
      padding: 14px;
      box-shadow: 0 10px 30px rgba(0, 0, 0, 0.05);
    }}
    .card-title {{
      font-size: 20px;
      margin-bottom: 10px;
    }}
    video {{
      width: 100%;
      display: block;
      background: #000;
    }}
    .meta {{
      color: var(--muted);
      font-size: 13px;
      margin-top: 8px;
      word-break: break-all;
    }}
  </style>
</head>
<body>
  <main>
    <h1>课题2 指标3“生成行为FID”测试方法</h1>
    <div class="sub">生成行为测试结果展示页面。</div>
    <div class="facts">
      <div class="fact">
        <div class="fact-label">Prompt</div>
        <div class="fact-value">{escape(summary.get("text_prompt", ""))}</div>
      </div>
      <div class="fact">
        <div class="fact-label">Input Mode</div>
        <div class="fact-value">{escape(summary.get("input_mode", ""))}</div>
      </div>
      <div class="fact">
        <div class="fact-label">Audio Loaded</div>
        <div class="fact-value">{'YES' if audio_loaded else 'NO'}</div>
      </div>
      <div class="fact">
        <div class="fact-label">Transcript</div>
        <div class="fact-value">{escape(transcript_text or summary.get("text_prompt", ""))}</div>
      </div>
      <div class="fact">
        <div class="fact-label">Cases</div>
        <div class="fact-value">{escape(str(len(prompt_entries)))}</div>
      </div>
      <div class="fact">
        <div class="fact-label">FID</div>
        <div class="fact-value">{escape(str(metrics.get("fid", "N/A")))}</div>
      </div>
      <div class="fact">
        <div class="fact-label">Diversity</div>
        <div class="fact-value">{escape(str(metrics.get("diversity", "N/A")))}</div>
      </div>
      <div class="fact">
        <div class="fact-label">TOP1</div>
        <div class="fact-value">{escape(str(metrics.get("top1", "N/A")))}</div>
      </div>
      <div class="fact">
        <div class="fact-label">Pass Criterion</div>
        <div class="fact-value">{'YES' if metrics.get('fid', 999) <= summary.get('fid_threshold', 0.15) else 'NO'}</div>
      </div>
    </div>
    <h2>Stick Figure</h2>
    <div class="grid">
      {''.join(stick_cards) or '<div>No stick-figure videos found.</div>'}
    </div>
    <h2>SMPL Render</h2>
    <div class="grid">
      {''.join(smpl_cards) or '<div>No SMPL renders found.</div>'}
    </div>
  </main>
</body>
</html>
"""

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(html, encoding="utf-8")
    print(f"gallery={args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
