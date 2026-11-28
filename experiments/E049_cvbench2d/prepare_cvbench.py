"""Freeze complete public CV-Bench, including both 2D and 3D; no model inference."""

# Allow direct execution from tools/ while sharing the unchanged runtime modules.
import sys as _tools_sys
from pathlib import Path as _ToolsPath
_tools_sys.path.insert(0, str(_ToolsPath(__file__).resolve().parents[2] / "src"))
import os
os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ.setdefault("HF_ENDPOINT", "https://huggingface.co")
os.environ["HF_HUB_DISABLE_XET"] = "1"
os.environ["HF_HUB_ETAG_TIMEOUT"] = "20"
os.environ["HF_HUB_DOWNLOAD_TIMEOUT"] = "120"
import argparse
import io
import json
import time
from collections import Counter
from pathlib import Path
import pyarrow.parquet as pq
from PIL import Image
from huggingface_hub import HfApi, hf_hub_download
from common import ROOT, AUTHOR, sha256, write_json

REPO = "nyu-visionx/CV-Bench"
REVISION = "bc284db50d036958861cb60cdd7b77612052ce0d"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--tag", required=True)
    args = p.parse_args()
    root = ROOT / "artifacts/datasets" / args.tag
    root.mkdir(parents=True, exist_ok=False)
    (root / "images").mkdir()
    state = {"status": "PREPARING", "started": time.time()}
    write_json(root / "status.json", state)
    try:
        info = HfApi(endpoint=os.environ["HF_ENDPOINT"]).dataset_info(REPO, revision=REVISION, files_metadata=True)
        assert info.sha == REVISION
        rows, sources = [], []
        for subset in ["2d", "3d"]:
            name = f"test_{subset}.parquet"
            item = next(x for x in info.siblings if x.rfilename == name)
            print("DOWNLOADING", name, item.size, flush=True)
            path = Path(hf_hub_download(REPO, name, repo_type="dataset", revision=REVISION))
            digest = sha256(path)
            assert item.lfs and digest == item.lfs.sha256
            pf = pq.ParquetFile(path)
            sources.append({"file": name, "path": str(path), "sha256": digest, "rows": pf.metadata.num_rows})
            row_in_subset = 0
            for batch in pf.iter_batches(batch_size=16):
                for row in batch.to_pylist():
                    raw = row.pop("image")
                    image = Image.open(io.BytesIO(raw["bytes"])).convert("RGB")
                    ident = f"{subset}_{row_in_subset:04d}"
                    image_path = root / "images" / f"{ident}.png"
                    image.save(image_path)
                    row.update(id=ident, row_in_subset=row_in_subset, image_path=str(image_path.relative_to(root)),
                        image_sha256=sha256(image_path), image_size=list(image.size),
                        question_for_model=row["prompt"]+"\nYour answer should be only the letter of the option.")
                    rows.append(row)
                    row_in_subset += 1
            print("SUBSET_READY", subset, row_in_subset, flush=True)
        assert len(rows) == 2638 and len({r["idx"] for r in rows}) == 2638
        cache_path = AUTHOR / "data/llava-1.5-7b-hf_CVBench_answers.json"
        cache = json.loads(cache_path.read_text())
        mismatches = []
        for row in rows[:1438]:
            entry = cache[str(row["row_in_subset"])]
            if entry["question"] != row["question_for_model"] or entry["gt_ans"] != row["answer"]:
                mismatches.append(row["id"])
        assert not mismatches, mismatches[:10]
        manifest = {"repo": REPO, "revision": REVISION, "selection": "all public test rows, no model-dependent selection",
            "sources": sources, "rows": rows, "samples": len(rows),
            "type_counts": dict(Counter(r["type"] for r in rows)), "task_counts": dict(Counter(r["task"] for r in rows)),
            "source_counts": dict(Counter(r["source"] for r in rows)),
            "reference_answer_counts": dict(Counter(r["answer"] for r in rows)),
            "unique_image_hashes": len({r["image_sha256"] for r in rows}),
            "author_cache_2d": {"samples": len(cache), "sha256": sha256(cache_path), "all_question_and_gold_matches": True}}
        write_json(root / "data_manifest.json", manifest)
        # Freeze one first row per task for a pre-scale coverage check, without seeing model outputs.
        first = {}
        for row in rows:
            first.setdefault(row["task"], row["id"])
        write_json(root / "coverage_smoke_ids.json", list(first.values()))
        state.update(status="PASS", finished=time.time(), samples=len(rows), data_manifest_sha256=sha256(root/"data_manifest.json"))
        write_json(root / "status.json", state)
        print("DATA_READY", str(root), manifest["task_counts"], flush=True)
    except Exception as exc:
        state.update(status="FAILED", error=repr(exc), finished=time.time())
        write_json(root / "status.json", state)
        raise


if __name__ == "__main__":
    main()
