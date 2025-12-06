# dimensionality_reduction.py
import umap
import numpy as np

class UMAPReducer:
    def __init__(self, n_neighbors=30, min_dist=0.1, random_state=42):
        """تم تعديل n_neighbors من 50 إلى 30 لأن البيانات الآن أنظف بعد اختيار الميزات"""
        self.reducer = umap.UMAP(
            n_neighbors=n_neighbors,
            min_dist=min_dist,
            n_components=2,
            metric='euclidean',
            random_state=random_state,
            low_memory=False,
            verbose=True
        )

    def fit_transform(self, X_scaled):
        print(f"\n{'='*80}")
        print("APPLYING CHOSEN ALGORITHM: UMAP (AFTER ALL BASIC STEPS)")
        print(f"{'='*80}")
        print("   → Running UMAP on CLEAN, FILTERED data...")
        embedding = self.reducer.fit_transform(X_scaled)
        print("   → UMAP complete!")
        return embedding
