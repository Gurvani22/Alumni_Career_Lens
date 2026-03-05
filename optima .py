# find_optimal_clusters.py   ← Naya file bana le
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sentence_transformers import SentenceTransformer
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
import joblib
import os

# Load your latest CSV
df = pd.read_csv("processed_alumni.csv") 
df = df.loc[:, ~df.columns.str.contains('^Unnamed')].copy()

# Build profile text (same as training)
text_cols = ["Degree","Clubs/Societies","Skills (Top 5)","Certifications (Top)",
             "First Internship","Current Company","Current Role","Industry","Notes"]
df["profile"] = df[text_cols].fillna("").astype(str).agg(" ".join, axis=1)

print("Loading embedding model...")
model = SentenceTransformer("all-MiniLM-L6-v2")
embeddings = model.encode(df["profile"].tolist(), show_progress_bar=True, batch_size=32)

# Method 1: Elbow Method
print("Running Elbow Method...")
inertias = []
silhouette_scores = []
K = range(4, 15)  # 4 se 14 tak check kar rahe hain

for k in K:
    kmeans = KMeans(n_clusters=k, random_state=42, n_init=20)
    kmeans.fit(embeddings)
    inertias.append(kmeans.inertia_)
    if k > 1:
        score = silhouette_score(embeddings, kmeans.labels_)
        silhouette_scores.append(score)
        print(f"k={k} → Inertia: {kmeans.inertia_:.2f} | Silhouette: {score:.4f}")
    else:
        silhouette_scores.append(0)

# Plot Elbow Curve
plt.figure(figsize=(12,5))

plt.subplot(1,2,1)
plt.plot(K, inertias, 'bo-')
plt.title("Elbow Method")
plt.xlabel("Number of Clusters (k)")
plt.ylabel("Inertia")
plt.grid(True)

plt.subplot(1,2,2)
plt.plot(K, silhouette_scores, 'ro-')
plt.title("Silhouette Score")
plt.xlabel("Number of Clusters (k)")
plt.ylabel("Silhouette Score")
plt.grid(True)

plt.tight_layout()
plt.savefig("optimal_clusters_plot.png", dpi=200)
plt.show()

# Best k recommendation
best_k_elbow = K[np.argmin(np.diff(inertias))]  # where slope flattens
best_k_sil = K[np.argmax(silhouette_scores)]

print("\n" + "="*50)
print(f"Recommended number of clusters (Elbow): {best_k_elbow}")
print(f"Recommended number of clusters (Silhouette): {best_k_sil}")
print(f"MY FINAL SUGGESTION → Use k = {best_k_sil} (higher silhouette = better separation)")
print("="*50)