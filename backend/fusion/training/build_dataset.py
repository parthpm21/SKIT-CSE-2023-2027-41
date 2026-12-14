"""
TruthLens — Build a fusion training set from the benchmark manifest
Author: Parth Maheshwari
Sprint: Development of Cross-Modal Fusion Transformer with dual Decoders.

Reads the manifest written by backend/ingestion/curation.py, runs every
sample through the upstream branches (CLIP:ViT probe + DIRE for images;
face alignment + dual-stream backbone + noise fingerprint for videos),
converts the results with the fusion adapters and writes a JSONL training file.

    python -m backend.fusion.training.build_dataset \
        --manifest backend/data/benchmark_manifest.json --out data/fusion/train.jsonl
"""
from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
from typing import Callable, Dict, Optional

from backend.fusion.adapters import build_fusion_input
from backend.fusion.contracts import FusionInput
from backend.fusion.training.schema import (
    FusionSample, weak_frame_labels, weak_pixel_mask, write_jsonl,
)

log = logging.getLogger("fusion.build_dataset")


def extract_image_input(path: str, sample_id: str, num_dire_steps: int = 15) -> FusionInput:
    """Run the image branches (CLIP:ViT probe + DDIM/DIRE) on one image file."""
    from backend.fusion.feature_extractor import ExtractionConfig, MultiBranchFeatureExtractor

    extractor = MultiBranchFeatureExtractor(
        config=ExtractionConfig(num_dire_steps=num_dire_steps)
    )
    return extractor.extract_image(path, sample_id).fusion_input


def extract_video_input(path: str, sample_id: str, num_frames: int = 16) -> FusionInput:
    """Run the video branches (backbone embeddings/scores + noise fingerprint) on one clip."""
    from backend.fusion.feature_extractor import ExtractionConfig, MultiBranchFeatureExtractor

    extractor = MultiBranchFeatureExtractor(
        config=ExtractionConfig(num_frames=num_frames)
    )
    return extractor.extract_video(path, sample_id).fusion_input


def build_from_manifest(
    manifest_path,
    out_path,
    limit: Optional[int] = None,
    image_extractor: Callable[[str, str], FusionInput] = extract_image_input,
    video_extractor: Callable[[str, str], FusionInput] = extract_video_input,
) -> Dict[str, int]:
    """Returns counts: written / skipped_missing / skipped_error."""
    entries = json.loads(Path(manifest_path).read_text(encoding="utf-8"))
    if limit is not None:
        entries = entries[:limit]
    samples, stats = [], {"written": 0, "skipped_missing": 0, "skipped_error": 0}

    for entry in entries:
        path = entry["file_path"]
        if not Path(path).exists():
            log.warning("missing file, skipped: %s", path)
            stats["skipped_missing"] += 1
            continue
        verdict = 1 if entry["label"] == "fake" else 0
        try:
            if entry["media_type"] == "image":
                fi = image_extractor(path, entry["sample_id"])
                sample = FusionSample(fi, verdict, pixel_mask=weak_pixel_mask(verdict),
                                      source=entry.get("dataset_origin", ""))
            else:
                fi = video_extractor(path, entry["sample_id"])
                sample = FusionSample(fi, verdict, frame_labels=weak_frame_labels(verdict, len(fi.video.frame_scores)),
                                      source=entry.get("dataset_origin", ""))
        except Exception as exc:  # one bad file must not abort a long extraction run
            log.warning("extraction failed for %s: %s", path, exc)
            stats["skipped_error"] += 1
            continue
        samples.append(sample)
        stats["written"] += 1

    write_jsonl(samples, out_path)
    return stats


def build_dataset_with_summary(
    manifest_path,
    out_path,
    limit: Optional[int] = None,
    split: Optional[str] = None,
    deduplicate: bool = True,
    image_extractor: Callable[[str, str], FusionInput] = extract_image_input,
    video_extractor: Callable[[str, str], FusionInput] = extract_video_input,
) -> Dict[str, object]:
    """Build a JSONL dataset from a manifest with optional split filtering, deduplication, and summary."""
    entries = json.loads(Path(manifest_path).read_text(encoding="utf-8"))
    if split is not None:
        entries = [e for e in entries if e.get("split") == split]
    if limit is not None:
        entries = entries[:limit]

    samples, seen_ids = [], set()
    summary: Dict[str, object] = {
        "written": 0,
        "skipped_missing": 0,
        "skipped_error": 0,
        "skipped_duplicate": 0,
        "by_media_type": {"image": 0, "video": 0},
        "by_label": {"real": 0, "fake": 0},
    }

    for entry in entries:
        sid = entry["sample_id"]
        if deduplicate and sid in seen_ids:
            summary["skipped_duplicate"] = int(summary["skipped_duplicate"]) + 1
            continue
        path = entry["file_path"]
        if not Path(path).exists():
            log.warning("missing file, skipped: %s", path)
            summary["skipped_missing"] = int(summary["skipped_missing"]) + 1
            continue

        verdict = 1 if entry["label"] == "fake" else 0
        try:
            if entry["media_type"] == "image":
                fi = image_extractor(path, sid)
                sample = FusionSample(
                    fi,
                    verdict,
                    pixel_mask=weak_pixel_mask(verdict),
                    source=entry.get("dataset_origin", ""),
                )
            else:
                fi = video_extractor(path, sid)
                sample = FusionSample(
                    fi,
                    verdict,
                    frame_labels=weak_frame_labels(verdict, len(fi.video.frame_scores)),
                    source=entry.get("dataset_origin", ""),
                )
        except Exception as exc:
            log.warning("extraction failed for %s: %s", path, exc)
            summary["skipped_error"] = int(summary["skipped_error"]) + 1
            continue

        seen_ids.add(sid)
        samples.append(sample)
        summary["written"] = int(summary["written"]) + 1
        media_counts = summary["by_media_type"]
        media_counts[entry["media_type"]] = media_counts.get(entry["media_type"], 0) + 1
        label_key = "fake" if verdict == 1 else "real"
        label_counts = summary["by_label"]
        label_counts[label_key] = label_counts.get(label_key, 0) + 1

    write_jsonl(samples, out_path)
    return summary


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--limit", type=int, default=None)
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO)
    print(build_from_manifest(args.manifest, args.out, args.limit))


if __name__ == "__main__":
    main()