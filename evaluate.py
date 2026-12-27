"""Re-score the saved Patram outputs. No GPU or packages needed:  python evaluate.py"""
import csv
import json
from pathlib import Path

from rules import decide_receipt, decide_slip, decide_slip_v1, money

RESULTS = Path(__file__).parent / "results"
if not RESULTS.exists(): RESULTS = RESULTS.parent
answers = []  # every answer with its status


def load(name):
    return json.loads((RESULTS / name).read_text())


def line(label, outcomes, total):
    """outcomes = list of True/False for the accepted answers."""
    n, ok = len(outcomes), sum(outcomes)
    wrong = n - ok
    note = f"  (95% upper bound on error rate about {3 / n:.1%})" if n and not wrong else ""
    accuracy = ok / n if n else 0
    print(f"  {label:<28} accepted {n:>3}/{total}  correct {ok:>3}  wrong {wrong}  "
          f"accuracy {accuracy:6.1%}  sent to person {total - n} ({(total - n) / total:.0%}){note}")


for name, title in [("results.json", "Synthetic slips, set 1"),
                    ("results_hard.json", "Synthetic slips, harder set")]:
    rows = load(name)
    print(f"\n{title} ({len(rows)} slips; an answer is the whole slip)")
    line("Patram alone", [r["ok"] for r in rows], len(rows))
    for label, rule in [("Checks, first version", decide_slip_v1), ("Checks, final", decide_slip)]:
        line(label, [r["ok"] for r in rows if rule(r["read"])[0] == "ACCEPT"], len(rows))
    planted = [r for r in rows if r["bad"]]
    caught = sum(decide_slip(r["read"])[0] != "ACCEPT" for r in planted)
    print(f"  Planted wrong totals sent to a person: {caught}/{len(planted)}")
    for r in rows:
        status, reason = decide_slip(r["read"])
        answers.append([name, r["case"], status, reason, r["ok"]])

for name, title in [("cord_validation.json", "CORD-v2 validation (used to choose the rule)"),
                    ("cord_test.json", "CORD-v2 test")]:
    rows = load(name)
    print(f"\n{title} ({len(rows)} receipts with a labelled total)")
    raw = [money(r["a"].get("total_price")) == r["truth"] for r in rows
           if money(r["a"].get("total_price")) is not None]
    line("Patram alone", raw, len(rows))
    for label, maths in [("Two readings agree (chosen)", False), ("Agree + maths (stricter)", True)]:
        acc = []
        for r in rows:
            status, reason = decide_receipt(r, maths)
            correct = money(r["a"].get("total_price")) == r["truth"]
            if status == "ACCEPT":
                acc.append(correct)
            answers.append([f"{name}:{'maths' if maths else 'agree'}", r["case"], status, reason, correct])
        line(label, acc, len(rows))

with open(RESULTS / "answers_with_status.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["source", "case", "status", "reason", "scored_correct"])
    w.writerows(answers)
print(f"\nStatus of every answer written to {RESULTS / 'answers_with_status.csv'}")
