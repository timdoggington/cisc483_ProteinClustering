aa_list = "ACDEFGHIKLMNPQRSTVWY"
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
import matplotlib.pyplot as plt


valid_aa = set("ACDEFGHIKLMNPQRSTVWY")
aa_list = "ACDEFGHIKLMNPQRSTVWY"


def clean_sequence(seq):
    return ''.join([aa for aa in seq if aa in valid_aa])


def aa_composition(seq):
    seq_len = len(seq)
    if seq_len == 0:
        return [0] * 20
    return [seq.count(aa) / seq_len for aa in aa_list]


def load_data(plot=False):
    kinase_df = pd.read_csv("data/kinase_protein_data.tsv.gz", sep="\t", compression="gzip")
    nonkinase_df = pd.read_csv("data/nonkinase_protein_data.tsv.gz", sep="\t", compression="gzip")

    non_kinase_sample = nonkinase_df.sample(n=len(kinase_df), random_state=42)

    df = pd.concat([kinase_df, non_kinase_sample], ignore_index=True)
    df['label'] = [1] * len(kinase_df) + [0] * len(non_kinase_sample)

    df = df.sample(frac=1, random_state=42).reset_index(drop=True)

    df['Sequence'] = df['Sequence'].astype(str).apply(clean_sequence)
    df = df[df['Sequence'].str.len() > 0]

    X = np.array([aa_composition(seq) for seq in df['Sequence']])
    lengths = df['Sequence'].apply(len).values.reshape(-1, 1)

    scaler = StandardScaler()
    lengths_scaled = scaler.fit_transform(lengths)

    X = np.hstack([X, lengths_scaled])

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    pca = PCA(n_components=2)
    X_pca = pca.fit_transform(X_scaled)

    if plot:
        plt.figure(figsize=(8, 6))
        scatter = plt.scatter(
            X_pca[:, 0],
            X_pca[:, 1],
            c=df['label'],
            alpha=0.7,
            cmap='viridis'
        )

        plt.xlabel("PC1")
        plt.ylabel("PC2")
        print("Explained variance ratio:",
            pca.explained_variance_ratio_)
        print("Total variance explained:",
            np.sum(pca.explained_variance_ratio_))
        plt.title("PCA of Protein Features")
        plt.legend(handles=scatter.legend_elements()[0], labels=["Non-kinase", "Kinase"])
        plt.grid(True)
        plt.show()

    return X_scaled, df, X_pca


if __name__ == "__main__":
    load_data(plot=True)

