"""
Mappa t-SNE delle immagini
==========================

IMMAGINI -> EMBEDDING NUMERICI -> t-SNE -> MAPPA VISIVA

1. Legge 02_database/database_immagini.csv: l'ordine delle righe è l'ordine dei punti.
2. Apre ogni file indicato nella colonna "filename" dentro la cartella 01_immagini/.
3. Trasforma ogni immagine in un vettore numerico (embedding):
   - metodo "clip" (predefinito, usato da GitHub Actions): modello CLIP ViT-B/32,
     un vettore di 512 numeri che descrive il contenuto visivo dell'immagine;
   - metodo "semplice": colori, orientamento dei contorni e forma generale
     (serve solo come prova, quando CLIP non è disponibile).
4. Riduce i vettori a 2 dimensioni con t-SNE.
5. Scrive:
   - 05_mappa/tsne.json            -> letto dalla pagina index.html
   - 05_mappa/tsne_coordinate.csv     -> id, filename, x, y (mappa 2D)
   - 05_mappa/tsne_coordinate_3d.csv  -> id, filename, x, y, z (mappa 3D)
   - 05_mappa/embedding.csv        -> i vettori numerici, una riga per immagine

Uso:
    python script/tsne.py                 # CLIP
    python script/tsne.py --metodo semplice
    python script/tsne.py --da-embedding  # rifà solo il t-SNE con gli embedding già salvati
"""
import argparse
import csv
import json
import os
import sys
from datetime import datetime, timezone

import numpy as np
from PIL import Image
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE

RADICE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CSV_DB = os.path.join(RADICE, "02_database", "database_immagini.csv")
USCITA = os.path.join(RADICE, "05_mappa")
CARTELLA_IMG = os.path.join(RADICE, "01_immagini")
SEME = 42          # stesso seme = stessa mappa a ogni esecuzione
VICINI = 6         # immagini più simili mostrate nella scheda


def leggi_database():
    with open(CSV_DB, encoding="utf-8-sig", newline="") as f:
        righe = list(csv.DictReader(f))
    if not righe:
        sys.exit("Il database è vuoto.")
    ids = [r["id"] for r in righe]
    if len(set(ids)) != len(ids):
        sys.exit("Ci sono id ripetuti nel database: ogni id deve essere unico.")
    mancanti = [r["filename"] for r in righe if not os.path.exists(os.path.join(CARTELLA_IMG, r["filename"]))]
    if mancanti:
        sys.exit("Questi file del database non sono nella cartella 01_immagini/: " + ", ".join(mancanti))
    return righe


def apri(nome):
    return Image.open(os.path.join(CARTELLA_IMG, nome)).convert("RGB")


# ---------- embedding CLIP ----------
def embedding_clip(righe):
    import torch
    from transformers import CLIPModel, CLIPProcessor

    nome_modello = "openai/clip-vit-base-patch32"
    modello = CLIPModel.from_pretrained(nome_modello).eval()
    processore = CLIPProcessor.from_pretrained(nome_modello)
    vettori = []
    for i in range(0, len(righe), 16):
        blocco = [apri(r["filename"]) for r in righe[i:i + 16]]
        with torch.no_grad():
            ingresso = processore(images=blocco, return_tensors="pt")
            v = modello.get_image_features(**ingresso)
        vettori.append(v.cpu().numpy())
        print(f"  embedding {min(i + 16, len(righe))}/{len(righe)}")
    return np.concatenate(vettori).astype("float32"), nome_modello


# ---------- embedding semplice (solo prova) ----------
def embedding_semplice(righe):
    vettori = []
    for r in righe:
        im = apri(r["filename"]).resize((96, 96), Image.BILINEAR)
        hsv = np.asarray(im.convert("HSV"), dtype="float32") / 255.0
        ist_colore, _ = np.histogramdd(hsv.reshape(-1, 3), bins=(8, 4, 4), range=((0, 1), (0, 1), (0, 1)))
        ist_colore = ist_colore.ravel() / ist_colore.sum()
        g = np.asarray(im.convert("L"), dtype="float32") / 255.0
        gx = np.zeros_like(g); gy = np.zeros_like(g)
        gx[:, 1:-1] = g[:, 2:] - g[:, :-2]
        gy[1:-1, :] = g[2:, :] - g[:-2, :]
        mod = np.hypot(gx, gy); ang = (np.arctan2(gy, gx) % np.pi) / np.pi
        contorni = []
        for cy in range(4):
            for cx in range(4):
                sl = (slice(cy * 24, cy * 24 + 24), slice(cx * 24, cx * 24 + 24))
                h, _ = np.histogram(ang[sl], bins=8, range=(0, 1), weights=mod[sl])
                contorni.append(h / (h.sum() + 1e-6))
        forma = np.asarray(im.convert("L").resize((8, 8)), dtype="float32").ravel() / 255.0
        vettori.append(np.concatenate([ist_colore * 3, np.concatenate(contorni), forma - forma.mean()]))
    return np.asarray(vettori, dtype="float32"), "colore + contorni (prova)"


def leggi_embedding(righe):
    """Rilegge gli embedding già calcolati (05_mappa/embedding.csv), nello stesso ordine del database."""
    percorso = os.path.join(USCITA, "embedding.csv")
    with open(percorso, encoding="utf-8", newline="") as f:
        righe_csv = list(csv.reader(f))
    modello = "openai/clip-vit-base-patch32"
    if righe_csv and righe_csv[0] and righe_csv[0][0].startswith("# modello:"):
        modello = righe_csv[0][0].split(":", 1)[1].strip()
        righe_csv = righe_csv[1:]
    vettori = {r[0]: np.array(r[1:], dtype="float32") for r in righe_csv[1:]}
    mancanti = [r["id"] for r in righe if r["id"] not in vettori]
    if mancanti:
        sys.exit("Mancano gli embedding di: " + ", ".join(mancanti) + ". Ricalcola senza --da-embedding.")
    return np.stack([vettori[r["id"]] for r in righe]), modello


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--metodo", choices=["clip", "semplice"], default="clip")
    p.add_argument("--da-embedding", action="store_true",
                   help="riusa 05_mappa/embedding.csv invece di ricalcolare gli embedding")
    args = p.parse_args()

    righe = leggi_database()
    print(f"{len(righe)} immagini nel database")
    if args.da_embedding:
        X, modello = leggi_embedding(righe)
        args.metodo = "clip" if modello.startswith("openai/") else args.metodo
    elif args.metodo == "clip":
        X, modello = embedding_clip(righe)
    else:
        X, modello = embedding_semplice(righe)

    # vettori normalizzati: conta la direzione (il "tipo" di immagine), non la lunghezza
    Xn = X / (np.linalg.norm(X, axis=1, keepdims=True) + 1e-9)

    # immagini più simili (similarità del coseno sugli embedding, non sulla mappa)
    sim = Xn @ Xn.T
    np.fill_diagonal(sim, -np.inf)
    vicini = np.argsort(-sim, axis=1)[:, :VICINI]

    # PCA a 50 dimensioni e poi t-SNE a 2
    comp = min(50, Xn.shape[0] - 1, Xn.shape[1])
    Xp = PCA(n_components=comp, random_state=SEME).fit_transform(Xn)
    perplessita = float(min(30, max(5, (len(righe) - 1) // 3)))
    Y = TSNE(n_components=2, perplexity=perplessita, init="pca", learning_rate="auto",
             metric="cosine", random_state=SEME, max_iter=2000).fit_transform(Xp)

    # coordinate tra 0 e 1
    Y = (Y - Y.min(axis=0)) / (Y.max(axis=0) - Y.min(axis=0))

    # stessa mappa in 3 dimensioni (per la vista 3D): centrata e scalata tra -1 e 1, proporzioni conservate
    Z = TSNE(n_components=3, perplexity=perplessita, init="pca", learning_rate="auto",
             metric="cosine", random_state=SEME, max_iter=2000).fit_transform(Xp)
    Z = Z - (Z.max(axis=0) + Z.min(axis=0)) / 2
    Z = Z / np.abs(Z).max()

    campi = [c for c in righe[0].keys()]
    punti = []
    for i, r in enumerate(righe):
        punto = {c: r[c] for c in campi}
        punto["x"] = round(float(Y[i, 0]), 5)
        punto["y"] = round(float(Y[i, 1]), 5)
        punto["x3"], punto["y3"], punto["z3"] = (round(float(v), 5) for v in Z[i])
        punto["vicini"] = [righe[j]["id"] for j in vicini[i]]
        punto["somiglianza"] = [round(float(sim[i, j]), 3) for j in vicini[i]]
        punti.append(punto)

    uscita = {
        "metodo": args.metodo,
        "modello": modello,
        "perplessita": perplessita,
        "seme": SEME,
        "generato": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
        "punti": punti,
    }
    with open(os.path.join(USCITA, "tsne.json"), "w", encoding="utf-8") as f:
        json.dump(uscita, f, ensure_ascii=False, indent=1)
    with open(os.path.join(USCITA, "tsne_coordinate.csv"), "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["id", "filename", "x", "y"])
        for pt in punti:
            w.writerow([pt["id"], pt["filename"], pt["x"], pt["y"]])
    with open(os.path.join(USCITA, "tsne_coordinate_3d.csv"), "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["id", "filename", "x", "y", "z"])
        for pt in punti:
            w.writerow([pt["id"], pt["filename"], pt["x3"], pt["y3"], pt["z3"]])
    with open(os.path.join(USCITA, "embedding.csv"), "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["# modello: " + modello])
        w.writerow(["id"] + [f"d{k}" for k in range(X.shape[1])])
        for r, v in zip(righe, X):
            w.writerow([r["id"]] + [f"{x:.6f}" for x in v])
    print("Fatto: 05_mappa/tsne.json, tsne_coordinate.csv, tsne_coordinate_3d.csv, embedding.csv")


if __name__ == "__main__":
    main()
