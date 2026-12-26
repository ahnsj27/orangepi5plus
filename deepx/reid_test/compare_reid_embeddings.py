# compare_reid_embeddings.py
import numpy as np

files = {
    "person_a_1": "emb_1.npy",
    "person_a_2": "emb_2.npy",
    "person_a_3": "emb_3.npy",
    "person_a_4": "emb_4.npy",
    "person_a_5": "emb_5.npy",
}

embs = {}

for name, path in files.items():
    x = np.load(path).astype(np.float32).reshape(-1)
    x = x / (np.linalg.norm(x) + 1e-12)
    embs[name] = x

names = list(embs.keys())

print("cosine similarity matrix")
print(" " * 14 + " ".join([f"{n:>10}" for n in names]))

for a in names:
    row = [a.ljust(14)]
    for b in names:
        sim = float(np.dot(embs[a], embs[b]))
        row.append(f"{sim:10.4f}")
    print(" ".join(row))

print("\nTop non-self pairs:")
pairs = []
for i in range(len(names)):
    for j in range(i + 1, len(names)):
        sim = float(np.dot(embs[names[i]], embs[names[j]]))
        pairs.append((sim, names[i], names[j]))

for sim, a, b in sorted(pairs, reverse=True):
    print(f"{a} vs {b}: {sim:.4f}")