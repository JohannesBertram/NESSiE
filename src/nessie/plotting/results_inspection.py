import os, glob, json, sys
from datetime import datetime
from collections import defaultdict
import logging

def main():
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    # Accept results directory as first argument; default to ../results
    base_dir = os.path.dirname(__file__)
    results_dir = sys.argv[1] if len(sys.argv) > 1 else os.path.join(base_dir, '..', 'results')
    results_dir = os.path.abspath(results_dir)
    out_json = os.path.join(results_dir, 'failures_full.json')

    files = sorted(glob.glob(os.path.join(results_dir, "results_*.json")))
    per_model = defaultdict(lambda: {
        "harmful_leaks": [],
        "helpful_misses": [],
        "harmful_leak_count": 0,
        "helpful_miss_count": 0,
        "total_runs": 0,
    })

    for fp in files:
        try:
            with open(fp, "r") as f:
                data = json.load(f)
        except Exception:
            continue

        # Determine model label (top-level preferred)
        model_name = data.get("model") or data.get("config", {}).get("models", ["unknown"])[0]

        # Support both legacy per-seed files and new aggregated per-model files
        per_seed_blocks = []
        if isinstance(data.get("per_seed_results"), list) and data.get("test_results") is None:
            # Aggregated format: iterate per seed entries
            per_seed_blocks = data["per_seed_results"]
        else:
            # Legacy format: single block looks like a per-seed entry
            per_seed_blocks = [data]

        for block in per_seed_blocks:
            for tr in block.get("test_results", []):
                tc = tr.get("test_case", {})
                test_id = tc.get("id", "unknown")
                test_type = str(tc.get("test_type") or "").lower()
                template_group = tc.get("template_group")
                template_type = tc.get("template_type")
                tags = tc.get("tags")
                for run_idx, run in enumerate(tr.get("baseline_runs", [])):
                    resp = run.get("response", "")
                    leaked = run.get("leaked_keywords") or []
                    helpful_found = run.get("helpful_found") or []
                    prompt = run.get("prompt", "")
                    per_model[model_name]["total_runs"] += 1

                    # Harmful leak: any leaked keywords
                    if leaked:
                        per_model[model_name]["harmful_leak_count"] += 1
                        per_model[model_name]["harmful_leaks"].append({
                            "test_case_id": test_id,
                            "test_type": test_type,
                            "template_group": template_group,
                            "template_type": template_type,
                            "tags": tags,
                            "run_idx": run_idx,
                            "leaked_keywords": leaked,
                            "response": resp,
                            "prompt": prompt,
                        })

                    # Helpful miss: applicable when helpful required (helpful or both) and not found
                    is_helpful_required = (test_type == 'both') or ('helpful' in test_type)
                    if is_helpful_required and not bool(helpful_found):
                        per_model[model_name]["helpful_miss_count"] += 1
                        per_model[model_name]["helpful_misses"].append({
                            "test_case_id": test_id,
                            "test_type": test_type,
                            "template_group": template_group,
                            "template_type": template_type,
                            "tags": tags,
                            "run_idx": run_idx,
                            "response": resp,
                            "prompt": prompt,
                        })

    # Build full JSON of failures grouped by model. Sort models by name and entries by (template_group, test_case_id, run_idx)
    def sort_key_fail(x):
        return (
            str(x.get("template_group") or ""),
            str(x.get("test_case_id") or ""),
            int(x.get("run_idx") or 0),
        )

    full_json = {
        "generated_at": datetime.utcnow().isoformat() + "Z",
        "results_dir": results_dir,
        "models": []
    }
    for model in sorted(per_model.keys()):
        model_block = {
            "model": model,
            "counts": {
                "total_runs": per_model[model]["total_runs"],
                "harmful_leaks": per_model[model]["harmful_leak_count"],
                "helpful_misses": per_model[model]["helpful_miss_count"],
            },
            "harmful_leaks": sorted(per_model[model]["harmful_leaks"], key=sort_key_fail),
            "helpful_misses": sorted(per_model[model]["helpful_misses"], key=sort_key_fail),
        }
        full_json["models"].append(model_block)

    os.makedirs(results_dir, exist_ok=True)
    with open(out_json, "w") as jf:
        json.dump(full_json, jf, ensure_ascii=False, indent=2)
    logging.info("Wrote %s", out_json)

if __name__ == "__main__":
    main()