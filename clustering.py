import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from dataloading import load_data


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
    ax1.plot(ks, inertias, '-o', label='Inertia')
    ax1.set_xlabel('k')
    ax1.set_ylabel('Inertia')

    ax2 = ax1.twinx()
    ax2.plot(ks, silhouettes, '-o', color='C1', label='Silhouette')
    ax2.set_ylabel('Silhouette')

    plt.title('Elbow (inertia) and Silhouette scores by k')
    fig.tight_layout()
    plt.show()

    return inertias, silhouettes


if __name__ == "__main__":
    elbow_and_silhouette()
    kmeans_clustering(2)
    kmeans_clustering(3)
