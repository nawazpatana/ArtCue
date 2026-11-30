"""
Week 2, step 5: frozen-encoder features and linear emotion probes.

What it does
  1. Extracts L2-normalised image features for all 20,000 artworks with each frozen
     encoder (CLIP ViT-B/32, CLIP ViT-L/14 at 224 px, SigLIP 2 so400m/384). Images are
     prepared exactly as in steps 06-07: longest side 512, padded to a square.
  2. Builds a soft emotion distribution per artwork from its kept annotations
     (keep == True, all nine emotions, canonical order).
  3. Trains one linear probe per encoder on the train split with soft cross-entropy,
     choosing weight decay on the val split, and reports test metrics.

Inputs
  data/processed/artworks.csv, data/processed/annotations_clean.csv, the images in each row's image_path.
Outputs
  results/features/<encoder>.npz   (artwork_id, split, features)
  results/probes/<encoder>.pt      (weight, bias, metadata)
  results/probe_metrics.csv        (accuracy and macro-F1 against the majority emotion,
                                soft cross-entropy, per encoder and split)

Example
  python scripts/05_train_probes.py                     # all encoders, all artworks
  python scripts/05_train_probes.py --limit 300         # smoke test: 300 artworks per split
  python scripts/05_train_probes.py --encoders clip_b32
"""
import argparse
import os
import time

import numpy as np
import pandas as pd

from artcue import common as C
from artcue import paths


def soft_targets(ann: pd.DataFrame, ids: list[str]) -> np.ndarray:
    a = ann[ann["keep"]]
    counts = (a.groupby(["artwork_id", "emotion"]).size().unstack(fill_value=0)
              .reindex(columns=C.EMOTIONS, fill_value=0).reindex(ids, fill_value=0))
    c = counts.to_numpy(np.float64)
    bad = c.sum(1) == 0
    if bad.any():
        raise SystemExit(f"{bad.sum()} artworks have no kept annotations, e.g. {np.array(ids)[bad][:3]}")
    return (c / c.sum(1, keepdims=True)).astype(np.float32)


def extract(enc, art: pd.DataFrame, batch: int) -> np.ndarray:
    feats = []
    t0 = time.time()
    for i in range(0, len(art), batch):
        arrays = [C.load_work_image(p) for p in art["image_path"].iloc[i:i + batch]]
        feats.append(C.encode_arrays(enc, arrays, batch=batch))
        if (i // batch) % 20 == 0:
            print(f"  {enc.name}: {i + len(arrays)}/{len(art)} images, {time.time() - t0:.0f}s", flush=True)
    return np.concatenate(feats)


def train_probe(Xtr, Ytr, Xva, Yva, wd: float, epochs: int, device: str, seed: int):
    import torch
    torch.manual_seed(seed)
    Xtr_t, Ytr_t = torch.tensor(Xtr, device=device), torch.tensor(Ytr, device=device)
    Xva_t, Yva_t = torch.tensor(Xva, device=device), torch.tensor(Yva, device=device)
    lin = torch.nn.Linear(Xtr.shape[1], len(C.EMOTIONS)).to(device)
    opt = torch.optim.AdamW(lin.parameters(), lr=1e-3, weight_decay=wd)
    # features are unit-norm, so scale logits; the scale is learned through the weights
    soft_ce = lambda logits, y: -(y * torch.log_softmax(logits, -1)).sum(-1).mean()
    best, best_state, bad = float("inf"), None, 0
    g = torch.Generator(device="cpu").manual_seed(seed)
    for ep in range(epochs):
        lin.train()
        perm = torch.randperm(len(Xtr_t), generator=g).to(device)
        for i in range(0, len(perm), 512):
            idx = perm[i:i + 512]
            loss = soft_ce(lin(Xtr_t[idx] * 10), Ytr_t[idx])
            opt.zero_grad(); loss.backward(); opt.step()
        lin.eval()
        with torch.no_grad():
            v = soft_ce(lin(Xva_t * 10), Yva_t).item()
        if v < best - 1e-5:
            best, bad = v, 0
            best_state = {k: t.detach().clone() for k, t in lin.state_dict().items()}
        else:
            bad += 1
            if bad >= 15:
                break
    # fold the x10 input scale into the weights so inference is just X @ W + b
    best_state["weight"] = best_state["weight"] * 10
    return best_state, best, ep + 1


def metrics(P: np.ndarray, Y: np.ndarray) -> dict:
    from sklearn.metrics import accuracy_score, f1_score
    yt, yp = Y.argmax(1), P.argmax(1)
    return {"accuracy": accuracy_score(yt, yp),
            "macro_f1": f1_score(yt, yp, average="macro", labels=list(range(len(C.EMOTIONS))), zero_division=0),
            "soft_ce": float(-(Y * np.log(np.clip(P, 1e-12, 1))).sum(1).mean())}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--encoders", nargs="+", default=list(C.ENCODERS))
    ap.add_argument("--limit", type=int, default=None, help="artworks per split (smoke test)")
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--epochs", type=int, default=300)
    ap.add_argument("--weight-decays", nargs="+", type=float, default=[0.0, 1e-4, 1e-3, 1e-2, 1e-1])
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--reuse-features", action="store_true", help="skip extraction if the .npz exists")
    args = ap.parse_args()
    C.set_seed()

    art = pd.read_csv(paths.ARTWORKS)
    art = art[~art["drop_artwork"]]
    if args.limit:
        art = pd.concat([art[art.split == s].sample(min(args.limit, (art.split == s).sum()), random_state=C.SEED)
                         for s in C.SPLIT_ORDER])
    art = art.sort_values(["split", "artwork_id"]).reset_index(drop=True)
    ann = pd.read_csv(paths.ANNOTATIONS, usecols=["artwork_id", "emotion", "keep"])
    Y = soft_targets(ann, art["artwork_id"].tolist())
    print(f"{len(art)} artworks: " + ", ".join(f"{s} {(art.split == s).sum()}" for s in C.SPLIT_ORDER))

    os.makedirs(paths.FEATURES_DIR, exist_ok=True); os.makedirs(paths.PROBES_DIR, exist_ok=True)
    suffix = f"_limit{args.limit}" if args.limit else ""
    rows = []
    for name in args.encoders:
        fpath = os.path.join(paths.FEATURES_DIR, f"{name}{suffix}.npz")
        if args.reuse_features and os.path.exists(fpath):
            z = np.load(fpath, allow_pickle=True)
            assert list(z["artwork_id"]) == art["artwork_id"].tolist(), "feature file does not match artworks"
            X = z["features"]
        else:
            enc = C.load_encoder(name, args.device)
            t0 = time.time()
            X = extract(enc, art, args.batch)
            print(f"{name}: features {X.shape} in {time.time() - t0:.0f}s")
            np.savez_compressed(fpath, artwork_id=art["artwork_id"].to_numpy(), split=art["split"].to_numpy(), features=X)
            del enc
        m = {s: (art.split == s).to_numpy() for s in C.SPLIT_ORDER}
        best = None
        for wd in args.weight_decays:
            state, vloss, ep = train_probe(X[m["train"]], Y[m["train"]], X[m["val"]], Y[m["val"]],
                                           wd, args.epochs, args.device, C.SEED)
            print(f"  {name} wd={wd:g}: val soft-CE {vloss:.4f} ({ep} epochs)")
            if best is None or vloss < best[1]:
                best = (wd, vloss, state, ep)
        wd, vloss, state, ep = best
        W, b = state["weight"].cpu().numpy().T, state["bias"].cpu().numpy()
        meta = {"encoder": name, "hf_id": C.ENCODERS[name], "weight_decay": wd, "epochs": ep,
                "val_soft_ce": vloss, "emotions": C.EMOTIONS, "work_res": C.WORK_RES, "pad_rgb": C.PAD_RGB,
                "n_train": int(m["train"].sum()), "limit": args.limit}
        import torch
        torch.save({"weight": state["weight"].cpu(), "bias": state["bias"].cpu(), "meta": meta},
                   os.path.join(paths.PROBES_DIR, f"{name}{suffix}.pt"))
        for s in C.SPLIT_ORDER:
            P = C.probe_probs(X[m[s]], W, b)
            rows.append({"encoder": name, "split": s, "n_artworks": int(m[s].sum()), "weight_decay": wd,
                         **{k: round(v, 4) for k, v in metrics(P, Y[m[s]]).items()}})
        # chance baselines for context: always predicting the train-set mean distribution
        prior = Y[m["train"]].mean(0, keepdims=True)
        rows.append({"encoder": "prior_baseline", "split": "test", "n_artworks": int(m["test"].sum()), "weight_decay": None,
                     **{k: round(v, 4) for k, v in metrics(np.repeat(prior, m["test"].sum(), 0), Y[m["test"]]).items()}})
    res = pd.DataFrame(rows).drop_duplicates()
    res.to_csv(os.path.join(paths.RESULTS, f"probe_metrics{suffix}.csv"), index=False)
    print(res.to_string(index=False))


if __name__ == "__main__":
    main()
