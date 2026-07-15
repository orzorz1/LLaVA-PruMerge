#!/usr/bin/env python3
"""Download and materialize SparseVLM+ extra datasets.

This is the one-command entry point, mirroring ``scripts/download_mmmu.py``:
it downloads Hugging Face datasets into an explicit local dataset directory and
writes the local LLaVA-style files consumed by the SparseVLM+ jsonl runners.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.prepare_sparsevlm_plus_datasets import DATASET_PRESETS, convert_records


def parse_dataset_names(raw: str) -> List[str]:
    names = [item.strip().lower() for item in raw.replace(",", " ").split() if item.strip()]
    if not names or names == ["all"]:
        return sorted(DATASET_PRESETS)

    unknown = sorted(set(names) - set(DATASET_PRESETS))
    if unknown:
        valid = ", ".join(sorted(DATASET_PRESETS))
        raise SystemExit(f"Unknown dataset(s): {', '.join(unknown)}. Valid choices: all, {valid}")
    return names


def write_json(path: Path, payload: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def count_jsonl(path: Path) -> int:
    if not path.exists():
        return 0
    with path.open("r", encoding="utf-8") as f:
        return sum(1 for line in f if line.strip())


def load_or_download_dataset(
    name: str,
    preset: Dict[str, Any],
    raw_data_root: Path,
    force_download: bool,
    hf_endpoint: Optional[str],
):
    if hf_endpoint:
        os.environ["HF_ENDPOINT"] = hf_endpoint
        print(f"[{name}] HF_ENDPOINT={hf_endpoint}")

    try:
        from datasets import get_dataset_split_names, load_dataset, load_from_disk
    except ImportError as exc:
        raise SystemExit("Install datasets first: pip install -e '.[eval]' or pip install datasets") from exc

    raw_dir = raw_data_root / name
    if raw_dir.exists() and not force_download:
        print(f"[{name}] loading local dataset from {raw_dir}")
        return load_from_disk(str(raw_dir))

    split = preset["split"]
    download_work_dir = raw_data_root / "_download_work" / name
    try:
        available_splits = get_dataset_split_names(preset["hf_path"], cache_dir=str(download_work_dir))
    except Exception as exc:
        available_splits = []
        print(f"[{name}][WARN] cannot query split names for {preset['hf_path']}: {exc}")
    if available_splits and split not in available_splits:
        raise SystemExit(f"[{name}] split={split} not found. Available splits: {available_splits}")

    print(f"[{name}] downloading {preset['hf_path']} split={split} -> {raw_dir}")
    ds = load_dataset(preset["hf_path"], split=split, cache_dir=str(download_work_dir))
    if raw_dir.exists():
        shutil.rmtree(raw_dir)
    raw_dir.mkdir(parents=True, exist_ok=True)
    ds.save_to_disk(str(raw_dir))
    shutil.rmtree(download_work_dir, ignore_errors=True)
    return load_from_disk(str(raw_dir))


def build_dataset_config(name: str, preset: Dict[str, Any], out_dir: Path, raw_dir: Path) -> Dict[str, Any]:
    return {
        "name": name,
        "hf_path": preset["hf_path"],
        "split": preset["split"],
        "raw_dataset_dir": str(raw_dir),
        "output_dir": str(out_dir),
        "question_file": str(out_dir / "questions.jsonl"),
        "image_folder": str(out_dir / "images"),
        "metadata_file": str(out_dir / "metadata.jsonl"),
        "answers_dir": str(out_dir / "answers"),
    }


def materialize_dataset(
    name: str,
    preset: Dict[str, Any],
    data_root: Path,
    raw_data_root: Path,
    default_question: Optional[str],
    skip_existing: bool,
    force_download: bool,
    hf_endpoint: Optional[str],
    dry_run: bool,
) -> Dict[str, Any]:
    out_dir = data_root / name
    raw_dir = raw_data_root / name
    q_file = out_dir / "questions.jsonl"
    meta_file = out_dir / "metadata.jsonl"

    config = build_dataset_config(name, preset, out_dir, raw_dir)
    status = "planned" if dry_run else "prepared"

    if dry_run:
        endpoint_text = f" via {hf_endpoint}" if hf_endpoint else ""
        print(f"[{name}] would download {preset['hf_path']} split={preset['split']}{endpoint_text} -> {raw_dir}")
        print(f"[{name}] would materialize jsonl/images -> {out_dir}")
        config.update({"status": status, "num_samples": 0})
        return config

    if skip_existing and q_file.exists() and meta_file.exists():
        print(f"[{name}] skip existing {q_file}")
        status = "skipped"
    else:
        ds = load_or_download_dataset(
            name,
            preset,
            raw_data_root,
            force_download=force_download,
            hf_endpoint=hf_endpoint,
        )
        convert_records(
            name=name,
            ds=ds,
            out_dir=out_dir,
            default_question=default_question or preset.get("default_question"),
            preset=preset,
        )

    (out_dir / "answers").mkdir(parents=True, exist_ok=True)
    config.update(
        {
            "status": status,
            "num_samples": count_jsonl(q_file),
            "generated_at": datetime.now(timezone.utc).isoformat(),
        }
    )
    write_json(out_dir / "dataset_config.json", config)
    print(f"[{name}] wrote {out_dir / 'dataset_config.json'}")
    return config


def apply_single_dataset_overrides(names: Iterable[str], args: argparse.Namespace) -> Dict[str, Dict[str, Any]]:
    selected = list(names)
    presets = {name: dict(DATASET_PRESETS[name]) for name in selected}
    has_override = bool(args.hf_path or args.split)
    if has_override and len(selected) != 1:
        raise SystemExit("--hf-path and --split can only be used when preparing one dataset.")
    if has_override:
        preset = presets[selected[0]]
        if args.hf_path:
            preset["hf_path"] = args.hf_path
        if args.split:
            preset["split"] = args.split
    return presets


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--datasets",
        "--dataset",
        dest="datasets",
        default="all",
        help="Dataset list: all, or names separated by comma/space. "
        f"Choices: {', '.join(sorted(DATASET_PRESETS))}",
    )
    parser.add_argument("--data-root", type=Path, default=Path("playground/data/eval"))
    parser.add_argument("--raw-data-root", type=Path, default=Path("playground/data/eval/raw_datasets"))
    parser.add_argument("--hf-path", default=None, help="Override Hugging Face dataset path for one dataset.")
    parser.add_argument("--split", default=None, help="Override split for one dataset.")
    parser.add_argument("--default-question", default=None)
    parser.add_argument("--skip-existing", action="store_true")
    parser.add_argument("--force-download", action="store_true")
    parser.add_argument(
        "--hf-endpoint",
        default=os.environ.get("HF_ENDPOINT", "https://hf-mirror.com"),
        help="Hugging Face endpoint. Defaults to https://hf-mirror.com. Use an empty string to keep official defaults.",
    )
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    if args.hf_endpoint:
        os.environ["HF_ENDPOINT"] = args.hf_endpoint

    names = parse_dataset_names(args.datasets)
    presets = apply_single_dataset_overrides(names, args)

    args.data_root.mkdir(parents=True, exist_ok=True)
    args.raw_data_root.mkdir(parents=True, exist_ok=True)

    print(f"[SparseVLM+] data_root={args.data_root}")
    print(f"[SparseVLM+] raw_data_root={args.raw_data_root}")
    print(f"[SparseVLM+] hf_endpoint={args.hf_endpoint or '<official default>'}")
    print(f"[SparseVLM+] datasets={','.join(names)}")

    results = []
    for name in names:
        results.append(
            materialize_dataset(
                name=name,
                preset=presets[name],
                data_root=args.data_root,
                raw_data_root=args.raw_data_root,
                default_question=args.default_question,
                skip_existing=args.skip_existing,
                force_download=args.force_download,
                hf_endpoint=args.hf_endpoint,
                dry_run=args.dry_run,
            )
        )

    manifest = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "data_root": str(args.data_root),
        "raw_data_root": str(args.raw_data_root),
        "datasets": results,
    }
    manifest_path = args.data_root / "sparsevlm_plus_datasets_manifest.json"
    if not args.dry_run:
        write_json(manifest_path, manifest)
        print(f"[SparseVLM+] wrote {manifest_path}")
    else:
        print(f"[SparseVLM+] dry run; manifest would be written to {manifest_path}")


if __name__ == "__main__":
    main()
