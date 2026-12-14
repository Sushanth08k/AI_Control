from __future__ import annotations

import csv
import json
import os
from pathlib import Path

import pytest

from bench.annotation.export_sheets import compute_cohens_kappa, export_annotation_sheet
from bench.generator import DEV_TEMPLATES, TEST_TEMPLATES, generate_benchmark_dataset
from bench.run_all import run_benchmark


def test_generator_split_disjointness_and_determinism():
    cases_a, hash_a = generate_benchmark_dataset(seed=42, cases_per_fault_per_split=2)
    cases_b, hash_b = generate_benchmark_dataset(seed=42, cases_per_fault_per_split=2)

    assert hash_a == hash_b
    assert len(cases_a) == len(cases_b)

    dev_tpls = {c.template_family for c in cases_a if c.split == "dev"}
    test_tpls = {c.template_family for c in cases_a if c.split == "test"}

    assert dev_tpls <= set(DEV_TEMPLATES)
    assert test_tpls <= set(TEST_TEMPLATES)
    assert dev_tpls.isdisjoint(test_tpls)
    assert all(c.source_type == "generated_fault_injection" for c in cases_a)


def test_annotation_export_and_kappa(tmp_path: Path):
    cases, _ = generate_benchmark_dataset(seed=42, cases_per_fault_per_split=2)
    test_cases = [c for c in cases if c.split == "test"]
    out_csv = export_annotation_sheet(test_cases, tmp_path / "sheet.csv", sample_size=10)

    assert out_csv.exists()
    with open(out_csv, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        rows = list(reader)
        headers = set(reader.fieldnames or [])

    assert len(rows) == 10
    assert "gold_verdict" not in headers
    assert "fault_type" not in headers
    assert "annotator_verdict" in headers

    assert compute_cohens_kappa(["PASS", "FAIL", "INCONCLUSIVE"], ["PASS", "FAIL", "INCONCLUSIVE"]) == 1.0
    kappa = compute_cohens_kappa(["PASS", "PASS", "FAIL", "INCONCLUSIVE"], ["PASS", "FAIL", "FAIL", "INCONCLUSIVE"])
    assert 0.0 < kappa < 1.0


@pytest.mark.skipif(
    os.getenv("RUN_LIVE_BENCHMARK") != "1",
    reason=("Full M0-M7 benchmark makes hundreds of live Gemini API calls (about 30 minutes). "
            "Set RUN_LIVE_BENCHMARK=1 to run it."),
)
def test_run_benchmark_outputs_and_m4_advantage(tmp_path: Path):
    summary = run_benchmark(split="test", seed=42, cases_per_fault=3, output_dir=tmp_path)

    assert (tmp_path / "results.csv").exists()
    assert (tmp_path / "results.tex").exists()
    assert (tmp_path / "summary.json").exists()

    loaded = json.loads((tmp_path / "summary.json").read_text(encoding="utf-8"))
    m4 = loaded["metrics"]["M4"]
    m3 = loaded["metrics"]["M3"]
    m0 = loaded["metrics"]["M0"]

    assert m4["verdict_accuracy"] >= m1_acc(loaded)
    assert m4["verdict_accuracy"] > m0["verdict_accuracy"]
    assert m4["verdict_accuracy"] > m3["verdict_accuracy"]
    assert m4["false_pass_rate"] < m3["false_pass_rate"]
    assert m4["ack_as_approval_error_rate"] == 0.0
    assert m3["ack_as_approval_error_rate"] == 1.0


def m1_acc(loaded: dict) -> float:
    return loaded["metrics"]["M1"]["verdict_accuracy"]
