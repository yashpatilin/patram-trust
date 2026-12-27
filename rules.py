"""Decision rules. Each answer gets ACCEPT, REVIEW or ABSTAIN. Same logic as the Kaggle notebook."""
import json
import re

CORD_KEYS = ["total_price", "subtotal_price", "tax_price", "service_price",
             "discount_price", "cashprice", "changeprice"]


def parse(reply):
    try:
        return json.loads(re.search(r"\{.*\}", reply, re.S).group())
    except Exception:
        return {}


# ---------- synthetic sale slips ----------
def num(value):
    m = re.search(r"\d[\d,]*(?:\.\d+)?", str(value or ""))
    return float(m.group().replace(",", "")) if m else None


def decide_slip_v1(data):
    keys = ["quantity", "rate", "total_amount", "deduction", "net_amount"]
    v = {k: num(data.get(k)) for k in keys}
    missing = [k for k in keys if v[k] is None]
    if missing:
        return "ABSTAIN", f"could not read {missing}"
    if abs(v["quantity"] * v["rate"] - v["total_amount"]) > 0.01:
        return "REVIEW", "quantity x rate does not match total"
    if abs(v["total_amount"] - v["deduction"] - v["net_amount"]) > 0.01:
        return "REVIEW", "total - deduction does not match net"
    return "ACCEPT", "all checks passed"


def decide_slip(data):
    """Final slip rule: v1 plus a check for a comma read as a full stop."""
    status, reason = decide_slip_v1(data)
    amounts = ["rate", "total_amount", "deduction", "net_amount"]
    if status == "ACCEPT" and any(re.search(r"\d\.\d{3}", str(data.get(k))) for k in amounts):
        return "REVIEW", "comma may have been read as a full stop"
    return status, reason


# ---------- CORD-v2 receipts (answer = total price) ----------
def money(v):
    v = (v[0] if v else None) if isinstance(v, list) else v
    s = re.sub(r"[.,]\d{2}(?!\d)", "", str(v or ""))  # drop cents
    m = re.search(r"\d[\d., ]*", s)
    return int(re.sub(r"\D", "", m.group())) if m else None


def decide_receipt(row, use_maths):
    v = {k: money(row["a"].get(k)) for k in CORD_KEYS}
    total = v["total_price"]
    if total is None:
        return "ABSTAIN", "no total in first reading"
    if money(row["b"]) != total:
        return "REVIEW", "two readings differ"
    if not use_maths:
        return "ACCEPT", "two readings agree"
    checks = []
    if v["cashprice"] is not None and v["changeprice"] is not None:
        checks.append(v["cashprice"] - v["changeprice"] == total)
    if v["subtotal_price"] is not None:
        checks.append(v["subtotal_price"] + (v["tax_price"] or 0)
                      + (v["service_price"] or 0) - (v["discount_price"] or 0) == total)
    if any(checks):
        return "ACCEPT", "readings agree and maths confirms"
    return "REVIEW", "maths could not confirm the total"
