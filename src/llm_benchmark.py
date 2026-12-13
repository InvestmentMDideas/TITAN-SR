"""Stateless commercial-chatbot screening benchmark (one API request per citation; no conversation state).

API keys are read from environment variables (OPENAI_API_KEY, DEEPSEEK_API_KEY, ...). No keys are shipped.

Inputs are validated strictly: every label must be 0 or 1, and every row of a
review must carry the same eligibility criteria. A response counts only if it
is JSON with ``decision`` INCLUDE or EXCLUDE and a finite ``confidence`` in
[0, 1]; anything else is retried and, once retries are exhausted, recorded as
a failure. Failures are never given a neutral score: they are listed in the
output and in a failure audit, and by default the run exits non-zero so that a
partial benchmark cannot be evaluated by accident.
"""
import argparse, csv, json, math, os, re, time, urllib.request
from collections import Counter

csv.field_size_limit(10**9)
SYS = ("You are an expert systematic-review screener. Decide whether a candidate citation should be included "
       "for full-text review based on the eligibility criteria. Output ONLY JSON: "
       '{"decision":"INCLUDE"|"EXCLUDE","confidence":0.0-1.0}.')
ENDPOINTS = {  # provider -> (url, model, env_var)
    "openai":  ("https://api.openai.com/v1/chat/completions", "gpt-4o-2024-11-20", "OPENAI_API_KEY"),
    "deepseek":("https://api.deepseek.com/chat/completions",  "deepseek-chat",     "DEEPSEEK_API_KEY"),
}
LABELS = {"0": 0, "1": 1, "0.0": 0, "1.0": 1}


class InvalidResponse(ValueError):
    """The model answered, but not with a usable decision and confidence."""


def parse_response(content):
    """Return (decision, confidence) from a model reply, or raise InvalidResponse."""
    match = re.search(r"\{[^{}]*\}", content or "")
    if not match:
        raise InvalidResponse("no JSON object in response")
    try:
        payload = json.loads(match.group(0))
    except json.JSONDecodeError as exc:
        raise InvalidResponse(f"malformed JSON: {exc}") from exc
    decision = str(payload.get("decision", "")).strip().upper()
    if decision not in ("INCLUDE", "EXCLUDE"):
        raise InvalidResponse(f"decision {payload.get('decision')!r} is not INCLUDE or EXCLUDE")
    try:
        confidence = float(payload["confidence"])
    except (KeyError, TypeError, ValueError) as exc:
        raise InvalidResponse(f"confidence {payload.get('confidence')!r} is missing or not a number") from exc
    if not math.isfinite(confidence) or not 0.0 <= confidence <= 1.0:
        raise InvalidResponse(f"confidence {confidence!r} is outside [0, 1]")
    return decision, confidence


def call(provider, criteria, title, abstract, attempts=4):
    """Return {"decision", "confidence"} or {"error"} after ``attempts`` tries."""
    url, model, env = ENDPOINTS[provider]; key = os.environ.get(env)
    if not key: raise SystemExit(f"set {env}")
    user = f"ELIGIBILITY CRITERIA:\n{criteria[:1500]}\n\nCANDIDATE:\nTitle: {title}\nAbstract: {abstract[:1500]}\n\nJSON only."
    body = json.dumps({"model": model, "temperature": 0, "max_tokens": 50,
                       "messages": [{"role": "system", "content": SYS}, {"role": "user", "content": user}]}).encode()
    req = urllib.request.Request(url, data=body, headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"})
    last_error = "no attempt made"
    for attempt in range(attempts):
        try:
            content = json.load(urllib.request.urlopen(req, timeout=60))["choices"][0]["message"]["content"]
            decision, confidence = parse_response(content)
            return {"decision": decision, "confidence": confidence}
        except InvalidResponse as exc:
            last_error = f"invalid_response: {exc}"
        except Exception as exc:  # urllib exposes several unrelated exception classes
            last_error = f"request_error: {type(exc).__name__}: {exc}"
        if attempt + 1 < attempts:
            time.sleep(2)
    return {"error": last_error}


def rank_score(dec, conf):
    """Decision-adjusted ranking score in [0, 1]. Only valid parsed responses reach here."""
    if dec not in ("INCLUDE", "EXCLUDE") or not math.isfinite(conf) or not 0.0 <= conf <= 1.0:
        raise ValueError(f"invalid decision/confidence: {dec!r}, {conf!r}")
    return conf if dec == "INCLUDE" else 1 - conf


def load_reviews(path, cols):
    try:
        rid, crit, title, abs_, lab = cols.split(",")
    except ValueError as exc:
        raise ValueError("--cols must contain review_id,criteria,title,abstract,label") from exc
    reviews = {}
    with open(path, encoding="utf-8", errors="replace", newline="") as f:
        reader = csv.DictReader(f)
        missing = {c for c in (rid, crit, title, abs_, lab) if c not in (reader.fieldnames or [])}
        if missing:
            raise ValueError(f"input is missing required columns: {sorted(missing)}")
        for row_number, r in enumerate(reader, start=2):
            review_id = (r.get(rid) or "").strip()
            if not review_id:
                raise ValueError(f"empty review id at row {row_number}")
            label = (r.get(lab) or "").strip()
            if label not in LABELS:
                raise ValueError(f"invalid binary label {label!r} at row {row_number}")
            criteria = r.get(crit) or ""
            d = reviews.setdefault(review_id, {"criteria": criteria, "rows": []})
            if d["criteria"] != criteria:
                raise ValueError(f"review {review_id!r} has inconsistent eligibility criteria (row {row_number})")
            d["rows"].append((r.get(title) or "", r.get(abs_) or "", LABELS[label]))
    return reviews


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--provider", required=True, choices=list(ENDPOINTS))
    ap.add_argument("--input", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--cols", default="review_id,criteria,title,abstract,label")
    ap.add_argument("--audit", default=None, help="failure audit JSON (default: OUT.audit.json)")
    ap.add_argument("--allow-failures", action="store_true",
                    help="exit 0 even if some calls failed; failed rows still carry score null and are listed")
    a = ap.parse_args()
    reviews = load_reviews(a.input, a.cols)
    res, failures, reasons = {}, [], Counter()
    for k, d in reviews.items():
        labels, scores, failed = [], [], []
        for index, (t, ab, l) in enumerate(d["rows"]):
            result = call(a.provider, d["criteria"], t, ab)
            labels.append(l)
            if "error" in result:
                scores.append(None); failed.append(index)
                failures.append({"review_id": k, "row_index": index, "label": l, "error": result["error"]})
                reasons[result["error"].split(":", 1)[0]] += 1
            else:
                scores.append(rank_score(result["decision"], result["confidence"]))
        res[k] = {"labels": labels, "score": scores, "failed_rows": failed}
    with open(a.out, "w", encoding="utf-8") as handle:
        json.dump(res, handle)
    audit_path = a.audit or f"{a.out}.audit.json"
    n_calls = sum(len(d["rows"]) for d in reviews.values())
    audit = {"provider": a.provider, "model": ENDPOINTS[a.provider][1], "calls": n_calls,
             "failed_calls": len(failures), "failed_positive_calls": sum(f["label"] == 1 for f in failures),
             "failures_by_reason": dict(reasons), "failures": failures}
    with open(audit_path, "w", encoding="utf-8") as handle:
        json.dump(audit, handle, indent=2)
    print(f"scored {len(res)} reviews -> {a.out}; {len(failures)}/{n_calls} calls failed (audit: {audit_path})")
    if failures and not a.allow_failures:
        raise SystemExit("some calls failed; evaluate.py rejects null scores. Re-run them, or pass --allow-failures "
                         "and report the failed rows explicitly")


if __name__ == "__main__":
    main()
