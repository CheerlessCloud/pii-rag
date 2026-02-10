#!/usr/bin/env python3
"""
EU PII Safeguard Benchmark Evaluation

Evaluates tabularisai/eu-pii-safeguard model against the JayGuard benchmark.
Uses the same dataset and metrics as benchmark-jayguard.ts for direct comparison.
"""

import json
import sys
import time
from pathlib import Path

import torch
from transformers import pipeline

JAYGUARD_TO_EU_PII = {
    "PER": ["FIRSTNAME", "LASTNAME", "MIDDLENAME"],
    "PERSON": ["FIRSTNAME", "LASTNAME", "MIDDLENAME"],
    "PHONE": ["PHONE_NUMBER"],
    "EMAIL": ["EMAIL"],
    "STREET_ADDRESS": ["STREET", "ADDRESS", "BUILDING_NUMBER"],
    "GPE": ["CITY", "STATE", "COUNTRY"],
    "PUBLIC_PERSON": ["FIRSTNAME", "LASTNAME", "MIDDLENAME"],
    "PUBLIC_PER": ["FIRSTNAME", "LASTNAME", "MIDDLENAME"],
    "PER_PUBLIC": ["FIRSTNAME", "LASTNAME", "MIDDLENAME"],
}

JAYGUARD_TO_SYSTEM = {
    "PER": "RUSSIAN_NAME",
    "PERSON": "RUSSIAN_NAME",
    "PHONE": "NUMBER",
    "EMAIL": "EMAIL",
    "STREET_ADDRESS": None,
    "GPE": None,
    "PUBLIC_PERSON": None,
    "PUBLIC_PER": None,
    "PER_PUBLIC": None,
    "PUBLIC_PLACES": None,
    "THEO": None,
    "FICT": None,
    "PET": None,
}

EU_PII_TO_SYSTEM = {
    "FIRSTNAME": "RUSSIAN_NAME",
    "LASTNAME": "RUSSIAN_NAME",
    "MIDDLENAME": "RUSSIAN_NAME",
    "PHONE_NUMBER": "NUMBER",
    "EMAIL": "EMAIL",
}


def parse_bio_tag(tag):
    if tag in ("O", "0"):
        return "O", "O"
    parts = tag.split("-", 1)
    if len(parts) == 2:
        return parts[0], parts[1]
    return "O", "O"


def extract_entities(tokens, tags):
    entities = []
    current = None

    for i, (token, tag) in enumerate(zip(tokens, tags)):
        prefix, entity_type = parse_bio_tag(tag)

        if prefix == "B":
            if current:
                entities.append({
                    "text": " ".join(current["tokens"]),
                    "entityType": current["entityType"],
                    "startIdx": current["startIdx"],
                    "endIdx": i - 1,
                })
            current = {"tokens": [token], "entityType": entity_type, "startIdx": i}
        elif prefix == "I" and current:
            current["tokens"].append(token)
        else:
            if current:
                entities.append({
                    "text": " ".join(current["tokens"]),
                    "entityType": current["entityType"],
                    "startIdx": current["startIdx"],
                    "endIdx": i - 1,
                })
                current = None

    if current:
        entities.append({
            "text": " ".join(current["tokens"]),
            "entityType": current["entityType"],
            "startIdx": current["startIdx"],
            "endIdx": len(tokens) - 1,
        })

    return entities


def normalize_text(text):
    return " ".join(text.lower().strip().split())


def entities_match(detected, ground_truth):
    d = normalize_text(detected)
    g = normalize_text(ground_truth)
    if d == g:
        return True
    if d in g or g in d:
        return True
    return False


def calculate_metrics(tp, fp, fn):
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0
    f1 = (2 * precision * recall) / (precision + recall) if (precision + recall) > 0 else 0
    return {"tp": tp, "fp": fp, "fn": fn, "precision": precision, "recall": recall, "f1": f1}


def run_benchmark(pipe, samples):
    print(f"\nRunning benchmark on {len(samples)} samples...\n")

    total_tp, total_fp, total_fn = 0, 0, 0

    by_jayguard_type = {}
    by_system_type = {"RUSSIAN_NAME": {"tp": 0, "fp": 0, "fn": 0}, "NUMBER": {"tp": 0, "fp": 0, "fn": 0}, "EMAIL": {"tp": 0, "fp": 0, "fn": 0}}

    failure_examples = []
    t0 = time.time()

    for idx, sample in enumerate(samples):
        text = " ".join(sample["tokens"])

        ground_truth = extract_entities(sample["tokens"], sample["ner_tags"])
        relevant_gt = [e for e in ground_truth if JAYGUARD_TO_SYSTEM.get(e["entityType"]) is not None]

        try:
            pii_results = pipe(text)
        except Exception as e:
            print(f"  Error on sample {idx}: {e}")
            continue

        detected = []
        for r in pii_results:
            entity_group = r["entity_group"]
            system_type = EU_PII_TO_SYSTEM.get(entity_group)
            if system_type:
                detected.append({"text": r["word"], "type": system_type, "eu_type": entity_group, "score": r["score"]})

        true_positives = []
        false_positives = []
        false_negatives = []

        gt_matched = set()
        for det in detected:
            matched = False
            for gi, gt in enumerate(relevant_gt):
                expected_type = JAYGUARD_TO_SYSTEM[gt["entityType"]]
                if expected_type == det["type"] and entities_match(det["text"], gt["text"]):
                    true_positives.append(det["text"])
                    gt_matched.add(gi)
                    matched = True
                    break
            if not matched:
                false_positives.append(f'{det["type"]}:{det["text"]}')

        for gi, gt in enumerate(relevant_gt):
            if gi not in gt_matched:
                false_negatives.append(f'{gt["entityType"]}:{gt["text"]}')

        total_tp += len(true_positives)
        total_fp += len(false_positives)
        total_fn += len(false_negatives)

        for gt in relevant_gt:
            jt = gt["entityType"]
            st = JAYGUARD_TO_SYSTEM[jt]
            if jt not in by_jayguard_type:
                by_jayguard_type[jt] = {"tp": 0, "fp": 0, "fn": 0}

            was_detected = any(entities_match(tp, gt["text"]) for tp in true_positives)
            if was_detected:
                by_jayguard_type[jt]["tp"] += 1
                if st:
                    by_system_type[st]["tp"] += 1
            else:
                by_jayguard_type[jt]["fn"] += 1
                if st:
                    by_system_type[st]["fn"] += 1
                if len(failure_examples) < 50:
                    ctx_start = max(0, gt["startIdx"] - 5)
                    ctx_end = min(len(sample["tokens"]), gt["endIdx"] + 6)
                    failure_examples.append({
                        "type": "false_negative",
                        "entityType": jt,
                        "text": gt["text"],
                        "context": " ".join(sample["tokens"][ctx_start:ctx_end]),
                    })

        for fp_str in false_positives:
            type_str, text = fp_str.split(":", 1)
            if type_str in by_system_type:
                by_system_type[type_str]["fp"] += 1
            if len(failure_examples) < 50:
                failure_examples.append({
                    "type": "false_positive",
                    "entityType": type_str,
                    "text": text,
                    "context": text[:200],
                })

        if (idx + 1) % 100 == 0:
            elapsed = time.time() - t0
            print(f"  Processed {idx + 1}/{len(samples)} samples... ({elapsed:.1f}s)")

    elapsed = time.time() - t0
    print(f"\n  Done in {elapsed:.1f}s")

    return {
        "overall": calculate_metrics(total_tp, total_fp, total_fn),
        "by_jayguard_type": {k: calculate_metrics(v["tp"], v["fp"], v["fn"]) for k, v in by_jayguard_type.items()},
        "by_system_type": {k: calculate_metrics(v["tp"], v["fp"], v["fn"]) for k, v in by_system_type.items()},
        "failure_examples": failure_examples,
        "total_samples": len(samples),
    }


def print_report(results):
    o = results["overall"]
    print()
    print("=" * 80)
    print("EU PII SAFEGUARD BENCHMARK EVALUATION REPORT")
    print("Model: tabularisai/eu-pii-safeguard")
    print("=" * 80)
    print()

    print("## Overall Performance")
    print(f"Total Samples:       {results['total_samples']}")
    print(f"True Positives:      {o['tp']}")
    print(f"False Positives:     {o['fp']}")
    print(f"False Negatives:     {o['fn']}")
    print(f"Precision:           {o['precision'] * 100:.2f}%")
    print(f"Recall:              {o['recall'] * 100:.2f}%")
    print(f"F1 Score:            {o['f1'] * 100:.2f}%")
    print()

    print("## Performance by System Entity Types")
    print(f"{'Type':<20} {'Precision':<12} {'Recall':<12} {'F1':<12} {'TP/FP/FN'}")
    print("-" * 80)
    for etype, m in results["by_system_type"].items():
        print(f"{etype:<20} {m['precision']*100:.2f}%{'':<5} {m['recall']*100:.2f}%{'':<5} {m['f1']*100:.2f}%{'':<5} {m['tp']}/{m['fp']}/{m['fn']}")
    print()

    print("## Performance by JayGuard Entity Types")
    print(f"{'Type':<20} {'Precision':<12} {'Recall':<12} {'F1':<12} {'TP/FP/FN'}")
    print("-" * 80)
    sorted_types = sorted(results["by_jayguard_type"].items(), key=lambda x: x[1]["tp"] + x[1]["fn"], reverse=True)
    for etype, m in sorted_types:
        mapped = JAYGUARD_TO_SYSTEM.get(etype, "Unknown")
        print(f"{etype:<20} {m['precision']*100:.2f}%{'':<5} {m['recall']*100:.2f}%{'':<5} {m['f1']*100:.2f}%{'':<5} {m['tp']}/{m['fp']}/{m['fn']}")
        if not mapped:
            print(f"  └─ Not covered by your system")
        else:
            print(f"  └─ Mapped to: {mapped}")
    print()

    print("## Comparison with Baselines")
    print(f"EU PII Safeguard:    F1 = {o['f1'] * 100:.2f}%")
    print(f"Your Regex Only:     F1 = 44.62%")
    print(f"Your Regex + NER:    F1 = 44.96%")
    print(f"spaCy baseline:      F1 = 73.00%")
    print(f"flair baseline:      F1 = 86.00%")
    print(f"JustAI final:        F1 = 93.00%")
    print()

    fn_examples = [e for e in results["failure_examples"] if e["type"] == "false_negative"][:10]
    fp_examples = [e for e in results["failure_examples"] if e["type"] == "false_positive"][:5]

    if fn_examples:
        print("## Sample False Negatives (Missed Entities)")
        for i, ex in enumerate(fn_examples):
            print(f"  {i+1}. [{ex['entityType']}] \"{ex['text']}\"")
            print(f"     Context: \"{ex['context'][:100]}...\"")
        print()

    if fp_examples:
        print("## Sample False Positives (Incorrect Detections)")
        for i, ex in enumerate(fp_examples):
            print(f"  {i+1}. [{ex['entityType']}] \"{ex['text']}\"")
            print(f"     Context: \"{ex['context'][:100]}...\"")
        print()

    print("=" * 80)


def main():
    print("EU PII Safeguard Benchmark Evaluation")
    print(f"Model: tabularisai/eu-pii-safeguard\n")

    scripts_dir = Path(__file__).parent
    json_path = scripts_dir / "jayguard-benchmark.json"

    if not json_path.exists():
        print("Error: jayguard-benchmark.json not found!")
        print("   Run: bun run scripts/analyze-jayguard-benchmark.ts first")
        sys.exit(1)

    with open(json_path) as f:
        samples = [json.loads(line) for line in f if line.strip()]

    print(f"Loaded {len(samples)} benchmark samples")

    device = "mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")
    print("Loading model...")

    pipe = pipeline(
        "token-classification",
        model="tabularisai/eu-pii-safeguard",
        aggregation_strategy="simple",
        device=device,
        batch_size=16,
    )
    print("Model loaded.\n")

    results = run_benchmark(pipe, samples)

    print_report(results)

    output_path = scripts_dir / "eu-pii-safeguard-benchmark-results.json"
    with open(output_path, "w") as f:
        json.dump(results, f, indent=2, ensure_ascii=False, default=str)
    print(f"\nDetailed results saved to: {output_path}")
    print("\nBenchmark evaluation complete!")


if __name__ == "__main__":
    main()
