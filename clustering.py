from dataloading import load_data
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
from scipy.cluster.hierarchy import linkage, dendrogram, fcluster
from sklearn.metrics import silhouette_score
import numpy as np
import pandas as pd

X_scaled, df, X_pca = load_data()
linkage_matrix = linkage(X_scaled, method='ward')

clusters = fcluster(linkage_matrix, t=2, criterion='maxclust')
df['cluster'] = clusters

score = silhouette_score(X_scaled, clusters)
print("Silhouette score:", score)

print(pd.crosstab(df['cluster'], df['label'], normalize='index'))

#PCA visualization section
# plt.scatter(X_pca[:,0], X_pca[:,1], c=clusters, alpha=0.7)
# plt.title("Hierarchical Clustering on PCA")
# plt.show()


def kmeans_clustering(n_clusters=2, plot=True):
    X_scaled, df, X_pca = load_data(plot=False)
    kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init='auto')
    labels = kmeans.fit_predict(X_scaled)

    inertia = kmeans.inertia_
    sil_score = None
    if n_clusters > 1:
        sil_score = silhouette_score(X_scaled, labels)

    print(f"K={n_clusters} inertia={inertia:.2f} silhouette={sil_score:.4f}" if sil_score is not None else f"K={n_clusters} inertia={inertia:.2f}")

    if plot:
        plt.figure(figsize=(8, 6))
        plt.scatter(X_pca[:, 0], X_pca[:, 1], c=labels, cmap='tab10', alpha=0.7)
        plt.xlabel("PC1")
        plt.ylabel("PC2")
        plt.title(f"KMeans clustering (k={n_clusters})")
        plt.colorbar(label='Cluster')
        plt.grid(True)
        plt.show()

    return kmeans, labels


def elbow_and_silhouette(k_range=range(2, 11)):
    X_scaled, df, X_pca = load_data(plot=False)
    inertias = []
    silhouettes = []
    ks = list(k_range)
    for k in ks:
        km = KMeans(n_clusters=k, random_state=42, n_init='auto').fit(X_scaled)
        inertias.append(km.inertia_)
        silhouettes.append(silhouette_score(X_scaled, km.labels_))

    fig, ax1 = plt.subplots(figsize=(8, 4))
    ax1.plot(ks, inertias, '-o', label='Inertia', color="red")
    ax1.set_xlabel('k')
    ax1.set_ylabel('Inertia', color="red")

    ax2 = ax1.twinx()
    ax2.plot(ks, silhouettes, '-o', color='blue', label='Silhouette')
    ax2.set_ylabel('Silhouette', color='blue')

    #plt.title('Elbow (inertia) and Silhouette scores by k')
    #fig.tight_layout()
    #plt.show()

    return inertias, silhouettes


if __name__ == "__main__":
    elbow_and_silhouette()
    kmeans_clustering(2)
    kmeans_clustering(3)

#Hierarchical clustering section
sample_idx = np.random.choice(len(X_scaled), 50, replace=False)

Z_sample = linkage(X_scaled[sample_idx], method='ward')

sample_labels = df.iloc[sample_idx]['label']

leaf_labels = [
    "K" if label == 1 else "N"
    for label in sample_labels
]

plt.figure(figsize=(12,5))

dendrogram(
    Z_sample,
    labels=leaf_labels,
    leaf_rotation=90
)

plt.title("Hierarchical Clustering Dendrogram")
plt.xlabel("Proteins")
plt.ylabel("Distance")

plt.show()