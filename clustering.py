# clustering.py
import numpy as np
from sklearn.cluster import MiniBatchKMeans
from scipy.cluster.hierarchy import linkage

class HierarchicalClusterer:
    def __init__(self, n_clusters=7):
        self.n_clusters = n_clusters
        self.labels = None
        self.sample_linked = None

    def fit(self, X_scaled):
        print(f"\n{'='*80}")
        print("HIERARCHICAL CLUSTERING (FINAL STEP)")
        print(f"{'='*80}")
        print(f"   → Running clustering on {self.n_clusters} clusters...")

        # MiniBatchKMeans على جميع البيانات
        kmeans = MiniBatchKMeans(
            n_clusters=self.n_clusters,
            batch_size=1000,
            random_state=42,
            max_iter=500
        )
        self.labels = kmeans.fit_predict(X_scaled)

        # عينة للـ dendrogram
        np.random.seed(42)
        sample_idx = np.random.choice(len(X_scaled), size=min(8000, len(X_scaled)), replace=False)
        X_sample = X_scaled[sample_idx]
        self.sample_linked = linkage(X_sample, method='ward')

        print(f"   → Clustering complete! Found {len(np.unique(self.labels))} clusters")
        return self
