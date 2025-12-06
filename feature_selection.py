# feature_selection.py
import numpy as np
from sklearn.ensemble import RandomForestRegressor

class FeatureSelector:
    def __init__(self, method='random_forest', k=50):
        """
        Feature selection class using various methods
        Args:
            method (str): Method to use ('random_forest' or 'f_regression')
            k (int): Number of top features to select
        """
        self.method = method
        self.k = k
        self.selected_features = None
        self.selected_indices = None

    def select_features(self, X, y, feature_names):
        """
        Select the most important features using the specified method

        Args:
            X (numpy.ndarray): Feature matrix
            y (numpy.ndarray): Target variable
            feature_names (list): List of all feature names

        Returns:
            tuple: (selected_indices, selected_feature_names)
        """
        print(f"\n{'='*80}")
        print(f"FEATURE SELECTION ALGORITHM: {self.method.upper()} (REQUIRED STEP BEFORE UMAP)")
        print(f"{'='*80}")

        if self.method == 'random_forest':
            print("   → Training Random Forest model to identify important features...")
            # التأكد من أن y لا يحتوي على قيم NaN
            if np.isnan(y).any():
                print("   ⚠️ WARNING: Target variable contains NaN values. Filling with median...")
                y = np.nan_to_num(y, nan=np.nanmedian(y))

            # التأكد من أن X لا يحتوي على قيم NaN
            if np.isnan(X).any():
                print("   ⚠️ WARNING: Feature matrix contains NaN values. Filling with column medians...")
                X = np.nan_to_num(X, nan=np.nanmedian(X, axis=0))

            model = RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1)
            model.fit(X, y)
            importances = model.feature_importances_

            # اختيار أهم k ميزة
            self.selected_indices = np.argsort(importances)[::-1][:self.k]
            self.selected_features = [feature_names[i] for i in self.selected_indices]

            # عرض أهم 10 ميزات
            print(f"   → Selected {len(self.selected_features)} most important features:")
            for i, idx in enumerate(self.selected_indices[:10], 1):
                print(f"      {i}. {feature_names[idx]}: {importances[idx]:.4f}")

        return self.selected_indices, self.selected_features
