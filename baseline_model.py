# baseline_model.py
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.model_selection import train_test_split

class BaselineModel:
    def __init__(self):
        self.model = None
        self.metrics = {}

    def train_and_evaluate(self, X, y, feature_names=None, selected_indices=None):
        """بناء نموذج أولي مع معالجة الأسماء بشكل صحيح"""
        print(f"\n{'='*80}")
        print("STEP 6: BASELINE MODEL (REQUIRED BY INSTRUCTOR BEFORE COMPLEX ALGORITHMS)")
        print(f"{'='*80}")

        # تقسيم البيانات
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42
        )

        # التأكد من خلو البيانات من القيم المفقودة
        if np.isnan(X_train).any() or np.isnan(y_train).any():
            print("   ⚠️ WARNING: NaN values detected in training data. Cleaning...")
            mask = ~np.isnan(X_train).any(axis=1) & ~np.isnan(y_train)
            X_train = X_train[mask]
            y_train = y_train[mask]

        # بناء النموذج الخطي
        self.model = LinearRegression()
        print("   → Training Linear Regression baseline model...")
        self.model.fit(X_train, y_train)

        # التقييم
        y_pred = self.model.predict(X_test)
        mse = mean_squared_error(y_test, y_pred)
        r2 = r2_score(y_test, y_pred)
        rmse = np.sqrt(mse)

        self.metrics = {'MSE': mse, 'R²': r2, 'RMSE': rmse}

        print("   → BASELINE MODEL RESULTS:")
        print(f"      MSE: {mse:.2f}")
        print(f"      R²: {r2:.3f}")
        print(f"      RMSE: {rmse:.2f}")

        # تحديد أهم العوامل
        if feature_names is not None and selected_indices is not None:
            # استخدام الأسماء المختارة فقط
            selected_feature_names = [feature_names[i] for i in selected_indices]
            coefficients = pd.DataFrame({
                'Feature': selected_feature_names,
                'Coefficient': self.model.coef_
            }).sort_values('Coefficient', key=abs, ascending=False)
        else:
            # استخدام أسماء افتراضية
            coefficients = pd.DataFrame({
                'Feature': [f"feature_{i}" for i in range(len(self.model.coef_))],
                'Coefficient': self.model.coef_
            }).sort_values('Coefficient', key=abs, ascending=False)

        print("\n   → TOP 10 MOST INFLUENTIAL FACTORS (from baseline model):")
        print(coefficients.head(10).to_string(index=False))

        # التحقق من جودة البيانات
        if r2 < 0.3:
            print("   ⚠️ WARNING: Low predictive power (R² < 0.3). Data may need further cleaning.")
        else:
            print("   ✓ Good predictive power. Proceeding to complex algorithms.")

        # حفظ النتائج
        coefficients.head(20).to_csv('baseline_coefficients.csv', index=False)
        print("   → Baseline coefficients saved to 'baseline_coefficients.csv'")

        return self.model, self.metrics
