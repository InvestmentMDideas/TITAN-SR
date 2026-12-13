"""Fine-tune one biomedical BERT checkpoint with the TITAN-SR recipe.

Input format per citation: [CLS] eligibility_criteria [SEP] "title. abstract" [SEP], truncated to 512 tokens,
[CLS] -> single linear head -> sigmoid score.
Recipe: 10:1 false-negative-weighted BCE loss + class-balanced WeightedRandomSampler; AdamW lr 2e-5,
effective batch size 128 (per-device 64 x grad-accum 2); up to 10 epochs with early stopping on validation AUC.

Notes on interpretation:
- Early stopping uses AUC pooled across all validation citations. The evaluation reports the median of
  per-review AUCs and fixed-recall specificity, so the selected epoch need not be the one that maximises
  those review-level metrics.
- Class-balanced sampling and a positive-weighted loss together shift the effective class weighting. The
  sigmoid output is a ranking score; it is not calibrated to the natural inclusion prevalence of a screening
  set unless it is separately recalibrated.

Inputs are validated: required columns must be present, every label must be 0 or 1, and by default the
training and validation files must not share a review or a (review, citation) pair.
"""
import argparse, csv
import numpy as np, torch
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from sklearn.metrics import roc_auc_score
csv.field_size_limit(10**9)
LABELS = {"0": 0, "1": 1, "0.0": 0, "1.0": 1}
REVIEW_COLUMNS = ("split_assignment_id", "review_id")


def load(path, cmap):
    """Return (rows, (review_column, review_ids), citation_keys); any malformed row raises."""
    rows, reviews, keys = [], set(), set()
    with open(path, encoding="utf-8", errors="replace", newline="") as f:
        reader = csv.DictReader(f)
        fields = reader.fieldnames or []
        missing = [cmap[k] for k in ("criteria", "title", "abstract", "label") if cmap[k] not in fields]
        if missing:
            raise ValueError(f"{path} is missing required columns: {missing}")
        review_col = next((c for c in REVIEW_COLUMNS if c in fields), None)
        key_col = "candidate_pmid" if "candidate_pmid" in fields else None
        for row_number, r in enumerate(reader, start=2):
            lab = (r.get(cmap["label"]) or "").strip()
            if lab not in LABELS:
                raise ValueError(f"{path} row {row_number}: invalid binary label {lab!r}")
            title, abstract = r.get(cmap["title"]) or "", r.get(cmap["abstract"]) or ""
            if not (title.strip() or abstract.strip()):
                raise ValueError(f"{path} row {row_number}: no title or abstract text")
            rows.append((r.get(cmap["criteria"]) or "", f"{title}. {abstract}".strip(), LABELS[lab]))
            if review_col:
                review = (r.get(review_col) or "").strip()
                reviews.add(review)
                if key_col and (r.get(key_col) or "").strip():
                    keys.add((review, r[key_col].strip()))
    if not rows:
        raise ValueError(f"{path} contains no rows")
    return rows, (review_col, reviews), keys


def check_disjoint(train_meta, val_meta, train_keys, val_keys):
    (train_col, train_reviews), (val_col, val_reviews) = train_meta, val_meta
    if not train_col or not val_col or train_col != val_col:
        raise ValueError("cannot verify that training and validation are disjoint: both files need the same "
                         "review_id or split_assignment_id column (pass --allow-split-overlap to skip the check)")
    shared_reviews = train_reviews & val_reviews
    shared_keys = train_keys & val_keys
    if shared_reviews or shared_keys:
        raise ValueError(f"training and validation overlap: {len(shared_reviews)} reviews, {len(shared_keys)} "
                         f"review/citation pairs (examples {sorted(shared_reviews)[:3]}); materialize the split "
                         "with src/materialize_splits.py, or pass --allow-split-overlap deliberately")


class DS(Dataset):
    def __init__(s, rows, tok, maxlen): s.r, s.tok, s.maxlen = rows, tok, maxlen
    def __len__(s): return len(s.r)
    def __getitem__(s, i):
        c, t, l = s.r[i]
        e = s.tok(c, t, truncation=True, max_length=s.maxlen, padding="max_length", return_tensors="pt")
        return {k: v.squeeze(0) for k, v in e.items()}, torch.tensor(float(l))


def accumulation_groups(n_batches, grad_accum):
    """For each batch index: (loss divisor, whether the optimizer steps after it).

    The final group of an epoch may be shorter than ``grad_accum``; it still
    steps, and its loss is averaged over its own size so no gradients are lost.
    """
    plan = []
    for i in range(n_batches):
        group_start = (i // grad_accum) * grad_accum
        plan.append((min(grad_accum, n_batches - group_start), (i + 1) % grad_accum == 0 or i + 1 == n_batches))
    return plan


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True, help="HF model id, e.g. microsoft/BiomedNLP-PubMedBERT-base-uncased-abstract-fulltext")
    ap.add_argument("--train", required=True); ap.add_argument("--val", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--maxlen", type=int, default=512); ap.add_argument("--per_device_bs", type=int, default=64)
    ap.add_argument("--grad_accum", type=int, default=2); ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--max_epochs", type=int, default=10); ap.add_argument("--patience", type=int, default=3)
    ap.add_argument("--pos_weight", type=float, default=10.0); ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--cols", default="criteria,title,abstract,label")
    ap.add_argument("--allow-split-overlap", action="store_true",
                    help="skip the check that training and validation share no review or review/citation pair")
    a = ap.parse_args()
    if a.per_device_bs < 1 or a.grad_accum < 1:
        ap.error("--per_device_bs and --grad_accum must be positive")
    torch.manual_seed(a.seed); np.random.seed(a.seed)
    cc = a.cols.split(",")
    if len(cc) != 4:
        ap.error("--cols must contain criteria,title,abstract,label")
    cmap = dict(criteria=cc[0], title=cc[1], abstract=cc[2], label=cc[3])
    TR, tr_meta, tr_keys = load(a.train, cmap)
    VL, vl_meta, vl_keys = load(a.val, cmap)
    if not a.allow_split_overlap:
        check_disjoint(tr_meta, vl_meta, tr_keys, vl_keys)
    if len({l for _, _, l in VL}) < 2:
        raise ValueError("validation data must contain both classes to compute AUC")
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    tok = AutoTokenizer.from_pretrained(a.base)
    model = AutoModelForSequenceClassification.from_pretrained(a.base, num_labels=1).to(dev)
    labels = np.array([l for _, _, l in TR])
    cw = np.where(labels == 1, 1.0 / max(labels.sum(), 1), 1.0 / max((labels == 0).sum(), 1))
    sampler = WeightedRandomSampler(torch.tensor(cw, dtype=torch.double), len(cw), replacement=True)
    dl = DataLoader(DS(TR, tok, a.maxlen), batch_size=a.per_device_bs, sampler=sampler, num_workers=4)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=0.01)
    lossf = torch.nn.BCEWithLogitsLoss(pos_weight=torch.tensor([a.pos_weight]).to(dev))
    scaler = torch.amp.GradScaler("cuda") if dev == "cuda" else None
    plan = accumulation_groups(len(dl), a.grad_accum)
    total = a.max_epochs * sum(step for _, step in plan)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, s / max(1, int(0.1 * total))))
    best_auc, best_state, since = -1, None, 0
    for ep in range(a.max_epochs):
        model.train(); opt.zero_grad()
        for i, (x, y) in enumerate(dl):
            divisor, step_now = plan[i]
            x = {k: v.to(dev) for k, v in x.items()}; y = y.to(dev)
            with torch.amp.autocast("cuda", enabled=dev == "cuda"):
                logit = model(**x).logits.squeeze(-1); loss = lossf(logit, y) / divisor
            (scaler.scale(loss).backward() if scaler else loss.backward())
            if step_now:
                stepped = True
                if scaler:
                    scale_before = scaler.get_scale()
                    scaler.step(opt); scaler.update()
                    # GradScaler lowers the scale only when it skipped a step on non-finite gradients.
                    stepped = scaler.get_scale() >= scale_before
                else:
                    opt.step()
                if stepped:
                    sched.step()
                opt.zero_grad()
        # validation AUC
        model.eval(); vs, vy = [], []
        with torch.no_grad():
            for x, y in DataLoader(DS(VL, tok, a.maxlen), batch_size=128):
                x = {k: v.to(dev) for k, v in x.items()}
                vs += torch.sigmoid(model(**x).logits.squeeze(-1)).float().cpu().tolist(); vy += y.tolist()
        auc = roc_auc_score(vy, vs)
        print(f"epoch {ep} val_auc {auc:.4f}", flush=True)
        if auc > best_auc:
            best_auc, since = auc, 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            since += 1
            if since >= a.patience: break
    if best_state: model.load_state_dict(best_state)
    model.save_pretrained(a.out); tok.save_pretrained(a.out)
    print(f"saved {a.out} (best val AUC {best_auc:.4f})")


if __name__ == "__main__":
    main()
