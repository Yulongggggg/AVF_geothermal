"""Compare the rounded, independently calculated results with manuscript values."""
import json
from collections import Counter

from . import paper_co2, paper_forward, paper_inverse
from .artifacts import resource

SOURCE = resource("source_data")
SECTIONS = {"forward": paper_forward, "inverse": paper_inverse, "co2": paper_co2}


def check():
    report = []
    for section, module in SECTIONS.items():
        rows = list(module.checks())
        if not rows:
            raise ValueError(f"No comparisons for {section}")
        for name, computed, expected in rows:
            report.append((section, name, computed, expected, computed == expected))
    return report


def main():
    report = check()
    failures = [row for row in report if not row[-1]]
    for section, label, actual, expected, _ in failures:
        print(f"{section} / {label} calculated {actual}, expected {expected}")
    print(json.dumps(dict(checked=len(report), mismatches=len(failures),
                          sections=Counter(row[0] for row in report))))
    return int(bool(failures))
