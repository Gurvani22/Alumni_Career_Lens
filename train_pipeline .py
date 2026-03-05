# # # train_pipeline.py → FINAL FIXED VERSION
# # import pandas as pd
# # from sentence_transformers import SentenceTransformer
# # import umap.umap_ as umap
# # import hdbscan
# # import joblib
# # import numpy as np

# # print("Loading data...")
# # df = pd.read_csv("processed_alumni.csv")
# # df = df.loc[:, ~df.columns.str.contains('^Unnamed')]

# # cols = ["Degree", "Clubs/Societies", "Skills (Top 5)", "Certifications (Top)",
# #         "First Internship", "Current Company", "Current Role", "Industry", "Notes"]
# # df["profile"] = df[cols].fillna("").astype(str).agg(" ".join, axis=1)

# # print("Generating embeddings...")
# # model = SentenceTransformer("all-MiniLM-L6-v2")
# # embeddings = model.encode(df["profile"].tolist(), show_progress_bar=True, batch_size=32)

# # print("UMAP reduction...")
# # reducer = umap.UMAP(n_neighbors=20, n_components=10, min_dist=0.0, metric='cosine', random_state=42)
# # umap_embeddings = reducer.fit_transform(embeddings)

# # print("HDBSCAN clustering + prediction_data enabled...")
# # clusterer = hdbscan.HDBSCAN(
# #     min_cluster_size=12,
# #     min_samples=3,
# #     cluster_selection_epsilon=0.5,
# #     prediction_data=True,          # ← YEH LINE ZAROORI HAI!
# #     metric='euclidean'
# # )
# # df["cluster"] = clusterer.fit_predict(umap_embeddings)

# # # Save sab kuch
# # joblib.dump(model, "sentence_model.pkl")
# # joblib.dump(reducer, "umap_reducer.pkl")
# # joblib.dump(clusterer, "hdbscan_model.pkl")
# # np.save("umap_embeddings.npy", umap_embeddings)
# # df.to_csv("alumni_with_cluster.csv", index=False)

# # print("TRAINING DONE — prediction_data saved!")
# # print("Clusters:", df["cluster"].nunique())
# # # print(df["cluster"].value_counts().sort_index())

# # # train_pipeline.py → 100% WORKING HDBSCAN (NO ERROR GUARANTEED)
# # import pandas as pd
# # import numpy as np
# # from sentence_transformers import SentenceTransformer
# # import umap
# # import hdbscan
# # import joblib
# # import gc

# # print("Loading CSV...")
# # df = pd.read_csv("processed_alumni.csv")

# # # Sirf zaroori columns rakho, baaki hata do
# # df = df.loc[:, ~df.columns.str.contains('^Unnamed')]

# # # Profile text banao — safe way
# # cols = ["Degree", "Skills (Top 5)", "Current Company", "Current Role", 
# #         "First Internship", "Clubs/Societies", "Certifications (Top)", "Industry"]
# # df["profile"] = df[cols].fillna("").astype(str).agg(" ".join, axis=1)

# # print(f"Total alumni: {len(df)}")

# # # Embedding — chhota aur fast model
# # print("Creating embeddings...")
# # model = SentenceTransformer("all-MiniLM-L6-v2")
# # embeddings = model.encode(
# #     df["profile"].tolist(),
# #     batch_size=16,           # safe batch size
# #     show_progress_bar=True,
# #     normalize_embeddings=True
# # )

# # print("Embeddings done:", embeddings.shape)

# # # UMAP — safe parameters
# # print("Running UMAP...")
# # reducer = umap.UMAP(
# #     n_neighbors=20,
# #     n_components=3,
# #     min_dist=0.1,
# #     metric='cosine',
# #     random_state=42
# # )

# # umap_embeddings = reducer.fit_transform(embeddings)

# # print("UMAP done")

# # # HDBSCAN — SAFE PARAMETERS (kabhi crash nahi hoga)
# # print("Running HDBSCAN...")
# # clusterer = hdbscan.HDBSCAN(
# #     min_cluster_size=25,           # 10 se kam kar do agar data chhota hai
# #     min_samples=10,                 # 1 rakho taaki crash na ho
# #     cluster_selection_method='leaf',
# #     prediction_data=True,
# #     metric='euclidean',
# #     algorithm='best'
# # )

# # df["cluster"] = clusterer.fit_predict(umap_embeddings)

# # # Save everything
# # print("Saving models...")
# # joblib.dump(model, "sentence_model.pkl")
# # joblib.dump(reducer, "umap_reducer.pkl")
# # joblib.dump(clusterer, "hdbscan_model.pkl")
# # df.to_csv("alumni_with_cluster.csv", index=False)

# # print("\nTRAINING 100% SUCCESSFUL!")
# # print("Total clusters found:", df["cluster"].nunique())
# # print("\nCluster sizes:")
# # print(df["cluster"].value_counts().sort_index())

# # # Memory clear kar do
# # del embeddings, umap_embeddings
# # gc.collect()




# import pandas as pd
# import numpy as np
# from sentence_transformers import SentenceTransformer
# import umap
# import hdbscan
# import joblib
# import gc

# print("Loading CSV...")
# df = pd.read_csv("processed_alumni.csv")
# df = df.loc[:, ~df.columns.str.contains('^Unnamed')]

# cols = [
#     "Degree", "Skills (Top 5)", "Current Company", "Current Role",
#     "First Internship", "Clubs/Societies", "Certifications (Top)", "Industry"
# ]
# df["profile"] = df[cols].fillna("").astype(str).agg(" ".join, axis=1)

# print("Total:", len(df))

# # ---------------------------------------
# # 1) EMBEDDINGS
# # ---------------------------------------
# print("Embedding...")
# model = SentenceTransformer("all-MiniLM-L6-v2")
# embeddings = model.encode(
#     df["profile"].tolist(),
#     batch_size=16,
#     show_progress_bar=True,
#     normalize_embeddings=True
# )

# # ---------------------------------------
# # 2) UMAP — FIXED SETTINGS
# # ---------------------------------------
# print("UMAP...")
# reducer = umap.UMAP(
#     n_neighbors=25,         # More global structure → better clusters
#     n_components=7,         # Stable for HDBSCAN
#     min_dist=0.1,           # Prevent too much spreading
#     metric='euclidean',     # IMPORTANT FIX!!!
#     random_state=42
# )

# umap_embeddings = reducer.fit_transform(embeddings)

# # ---------------------------------------
# # 3) HDBSCAN — FIXED SETTINGS
# # ---------------------------------------
# print("HDBSCAN...")

# clusterer = hdbscan.HDBSCAN(
#     min_cluster_size=50,        # 8–10 clusters target
#     min_samples=10,             # avoid noise
#     cluster_selection_method='eom',   # MORE STABLE THAN LEAF
#     prediction_data=True,
#     metric='euclidean',
# )

# df["cluster"] = clusterer.fit_predict(umap_embeddings)

# # ---------------------------------------
# # SAVE
# # ---------------------------------------
# print("Saving...")
# joblib.dump(model, "sentence_model.pkl")
# joblib.dump(reducer, "umap_reducer.pkl")
# joblib.dump(clusterer, "hdbscan_model.pkl")
# df.to_csv("alumni_with_cluster.csv", index=False)

# print("Done!")
# print(df["cluster"].value_counts().sort_index())






import pandas as pd
import numpy as np
from sentence_transformers import SentenceTransformer
import umap
import hdbscan
import joblib
import gc
from itertools import product

print("Loading CSV...")
df = pd.read_csv("processed_alumni.csv")
df = df.loc[:, ~df.columns.str.contains('^Unnamed')]

cols = ["Degree", "Skills (Top 5)", "Current Company", "Current Role",
        "First Internship", "Clubs/Societies", "Certifications (Top)", "Industry"]
df["profile"] = df[cols].fillna("").astype(str).agg(" ".join, axis=1)

print(f"Profiles loaded: {len(df)}")

# ------------------------------
# STEP 1 → EMBEDDINGS
# ------------------------------
print("Creating embeddings...")
model = SentenceTransformer("all-MiniLM-L6-v2")
emb = model.encode(
    df["profile"].tolist(),
    batch_size=16,
    show_progress_bar=True,
    normalize_embeddings=True
)

# ------------------------------
# STEP 2 → HYPERPARAMETER SEARCH
# ------------------------------
umap_params = {
    "n_neighbors": [10, 15, 20],
    "n_components": [5, 8, 10],
    "min_dist": [0.0, 0.1],
}

hdb_params = {
    "min_cluster_size": [20, 30, 40],
    "min_samples": [1, 5, 10],
}

best_score = -999
best_result = None

def evaluate(umap_emb, labels):
    """Score = low noise + balanced cluster sizes."""
    noise = np.sum(labels == -1)
    n_clusters = len(set(labels)) - (1 if -1 in labels else 0)

    if n_clusters == 0:
        return -999

    # Penalty for high noise
    noise_penalty = noise / len(labels)

    # Reward for cluster count 8–12
    if 8 <= n_clusters <= 12:
        cluster_bonus = 2.0
    else:
        cluster_bonus = 1.0 / abs(n_clusters - 10)

    score = (cluster_bonus * 2) - noise_penalty
    return score


print("\n========== GRID SEARCH START ==========")
trial = 1

for nn, comp, dist in product(*umap_params.values()):
    print(f"\nUMAP Trial {trial}: neighbors={nn}, components={comp}, min_dist={dist}")
    trial += 1

    reducer = umap.UMAP(
        n_neighbors=nn,
        n_components=comp,
        min_dist=dist,
        metric="cosine",
        random_state=42,
        low_memory=True
    )
    umap_emb = reducer.fit_transform(emb)

    for mcs, ms in product(*hdb_params.values()):
        clusterer = hdbscan.HDBSCAN(
            min_cluster_size=mcs,
            min_samples=ms,
            cluster_selection_method="leaf",
            prediction_data=True,
            metric="euclidean"
        )
        labels = clusterer.fit_predict(umap_emb)

        score = evaluate(umap_emb, labels)

        print(f" → HDBSCAN(mcs={mcs}, ms={ms}) → Score={score:.4f}, Noise={np.sum(labels==-1)}")

        if score > best_score:
            best_score = score
            best_result = (reducer, clusterer, labels)


# ------------------------------
# STEP 3 → SAVE BEST MODELS
# ------------------------------
reducer, clusterer, labels = best_result
df["cluster"] = labels

print("\n========== BEST RESULT ==========")
print("Best score:", best_score)
print(df["cluster"].value_counts())

joblib.dump(model, "sentence_model.pkl")
joblib.dump(reducer, "umap_reducer.pkl")
joblib.dump(clusterer, "hdbscan_model.pkl")
df.to_csv("alumni_with_cluster.csv", index=False)

print("\nSaving complete!")
del emb
gc.collect()



# import pandas as pd
# import numpy as np
# import joblib
# from sentence_transformers import SentenceTransformer
# import umap
# import hdbscan
# from sklearn.metrics import silhouette_score
# import itertools
# import gc

# df = pd.read_csv("processed_alumni.csv")
# df = df.loc[:, ~df.columns.str.contains('^Unnamed')]

# # ❗ FIX 1: Weighted Text
# df["profile_text"] = (
#     "ROLE: " + df["Current Role"].fillna("") + ". " +
#     "SKILLS: " + df["Skills (Top 5)"].fillna("") + ". " +
#     "INTERNSHIP: " + df["First Internship"].fillna("") + ". " +
#     "INDUSTRY: " + df["Industry"].fillna("") + ". "
# )

# # ❗ FIX 2: Stronger model
# model = SentenceTransformer("all-mpnet-base-v2")

# embeddings = model.encode(
#     df["profile_text"].tolist(),
#     batch_size=16,
#     show_progress_bar=True,
#     normalize_embeddings=True
# )

# # ❗ FIX 3: Preserve structure
# reducer = umap.UMAP(
#     n_neighbors=30,
#     n_components=50,
#     min_dist=0.1,
#     metric="cosine",
#     random_state=42
# )

# umap_emb = reducer.fit_transform(embeddings)



# # ❗ FIX 4: Auto HDBSCAN tuning
# def scoring(labels):
#     if len(set(labels)) <= 1:
#         return -999
#     noise = list(labels).count(-1)
#     clusters = len(set(labels)) - (1 if -1 in labels else 0)
#     return clusters - noise * 0.001  # penalise noise slightly


# best_score = -1e9
# best_clusterer = None

# param_grid = {
#     "min_cluster_size": [20, 30, 40, 50],
#     "min_samples": [1, 5, 10],
#     "cluster_selection_method": ["leaf", "eom"]
# }

# for mcs, ms, csm in itertools.product(
#     param_grid["min_cluster_size"],
#     param_grid["min_samples"],
#     param_grid["cluster_selection_method"]
# ):
#     clusterer = hdbscan.HDBSCAN(
#         min_cluster_size=mcs,
#         min_samples=ms,
#         cluster_selection_method=csm,
#         metric="euclidean",
#         prediction_data=True
#     ).fit(umap_emb)

#     score = scoring(clusterer.labels_)

#     if score > best_score:
#         best_score = score
#         best_clusterer = clusterer


# df["cluster"] = best_clusterer.labels_

# print("Best Score:", best_score)
# print(df["cluster"].value_counts())

# joblib.dump(model, "sentence_model.pkl")
# joblib.dump(reducer, "umap_reducer.pkl")
# joblib.dump(best_clusterer, "hdbscan_model.pkl")
# df.to_csv("alumni_with_cluster.csv", index=False)



