"""The README numbers are generated, so they cannot drift from the files (problem 16).

`scripts/readme_stats.py` writes the STATS block and every `{{TOKEN}}` from
`data/index/meta.json`, `clean/chunks.jsonl`, `data/clean_kb.jsonl`,
`eval/questions30.jsonl` and the recorded CSVs. These tests are the same check
`make verify` runs: if the README stops matching the artifacts, they fail.
"""
from __future__ import annotations

import importlib.util
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))


def _module():
    spec = importlib.util.spec_from_file_location(
        "readme_stats", ROOT / "scripts" / "readme_stats.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


stats_mod = _module()


def test_readme_matches_the_artifacts():
    current = stats_mod.README.read_text()
    expected = stats_mod.rendered_readme(current, stats_mod.stats())
    assert expected == current, "README.md disagrees with the files: run make stats"


def test_block_carries_the_real_counts():
    text = stats_mod.README.read_text()
    assert stats_mod.START in text and stats_mod.END in text
    values = stats_mod.stats()
    chunks = sum(1 for l in (ROOT / "clean" / "chunks.jsonl").read_text().splitlines() if l.strip())
    records = sum(1 for l in (ROOT / "data" / "clean_kb.jsonl").read_text().splitlines() if l.strip())
    assert values["CHUNKS"] == str(chunks)
    assert values["RECORDS"] == str(records)
    block = text.split(stats_mod.START, 1)[1].split(stats_mod.END, 1)[0]
    assert f"| chunks (`clean/chunks.jsonl`) | {chunks} |" in block
    assert f"| cleaned records (`data/clean_kb.jsonl`) | {records} |" in block


def test_no_unfilled_tokens_left():
    text = stats_mod.README.read_text()
    leftovers = sorted(set(re.findall(r"\{\{([A-Z0-9_]+)\}\}", text)))
    assert not leftovers, f"unfilled tokens in README.md: {leftovers}"


def test_the_gate_bar_is_read_from_the_makefile():
    bar = stats_mod.gate_bar()
    # 21, not 22: the grader was fixed, so the deployed number and the bar both moved
    assert bar == 21, "the Makefile's --fail-under bar moved; update the docs with make stats"


def test_every_listed_csv_exists():
    missing = [path for _, path in stats_mod.SETS if not (ROOT / path).exists()]
    assert not missing, f"tables named in the README block do not exist: {missing}"
