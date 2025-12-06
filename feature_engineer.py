# feature_engineer.py
import pandas as pd
import numpy as np

class MortalityFeatureEngineer:
    def __init__(self, df: pd.DataFrame):
        self.df = df.copy()

    def handle_missing_values(self):
        """معالجة القيم المفقودة - خطوة أساسية قبل أي خوارزمية"""
        print(f"\n{'='*80}")
        print("MISSING VALUES HANDLING (REQUIRED STEP)")
        print(f"{'='*80}")

        df_clean = self.df.copy()

        # معالجة القيم المفقودة في معدل الوفيات
        if 'RATE_PER_1000_N' in df_clean.columns:
            missing_count = df_clean['RATE_PER_1000_N'].isnull().sum()
            if missing_count > 0:
                print(f"   → Found {missing_count} missing values in RATE_PER_1000_N")

                # ملء بالوسيط لكل دولة وسنة
                print("   → Filling with country-year median...")
                df_clean['RATE_PER_1000_N'] = df_clean.groupby(['GEO_NAME_SHORT', 'DIM_TIME'])['RATE_PER_1000_N'].transform(
                    lambda x: x.fillna(x.median())
                )

                # إذا بقيت قيم مفقودة، نستخدم الوسيط العام
                remaining_missing = df_clean['RATE_PER_1000_N'].isnull().sum()
                if remaining_missing > 0:
                    global_median = df_clean['RATE_PER_1000_N'].median()
                    print(f"   → Filling remaining {remaining_missing} missing values with global median: {global_median:.2f}")
                    df_clean['RATE_PER_1000_N'] = df_clean['RATE_PER_1000_N'].fillna(global_median)

        # معالجة القيم المفقودة في المتغيرات الفئوية
        for col in ['GEO_NAME_SHORT', 'DIM_SEX', 'DIM_AGE']:
            if col in df_clean.columns and df_clean[col].isnull().sum() > 0:
                print(f"   → Filling missing {col} with 'UNKNOWN'")
                df_clean[col] = df_clean[col].fillna('UNKNOWN')

        return df_clean

    def handle_outliers(self, df_clean):
        """معالجة القيم الشاذة - خطوة أساسية قبل أي خوارزمية"""
        print(f"\n{'='*80}")
        print("OUTLIER HANDLING (REQUIRED STEP)")
        print(f"{'='*80}")

        if 'RATE_PER_1000_N' not in df_clean.columns:
            print("   → RATE_PER_1000_N column not found. Skipping outlier handling.")
            return df_clean

        y_before = df_clean['RATE_PER_1000_N'].copy()

        # استخدام IQR method
        Q1 = df_clean['RATE_PER_1000_N'].quantile(0.25)
        Q3 = df_clean['RATE_PER_1000_N'].quantile(0.75)
        IQR = Q3 - Q1

        lower_bound = Q1 - 1.5 * IQR
        upper_bound = Q3 + 3 * IQR

        # تحديد القيم الشاذة
        outliers_lower = df_clean['RATE_PER_1000_N'] < lower_bound
        outliers_upper = df_clean['RATE_PER_1000_N'] > upper_bound
        total_outliers = outliers_lower.sum() + outliers_upper.sum()

        print(f"   → Found {total_outliers} outlier records")
        print(f"   → IQR bounds: Lower={lower_bound:.2f}, Upper={upper_bound:.2f}")

        # التعامل مع القيم السالبة
        negative_values = df_clean['RATE_PER_1000_N'] < 0
        if negative_values.sum() > 0:
            print(f"   → Fixing {negative_values.sum()} negative values (setting to 0)")
            df_clean.loc[negative_values, 'RATE_PER_1000_N'] = 0

        # التعامل مع القيم العليا الشاذة جداً
        extreme_outliers = df_clean['RATE_PER_1000_N'] > 200
        if extreme_outliers.sum() > 0:
            print(f"   → Capping {extreme_outliers.sum()} extreme outliers at 200")
            df_clean.loc[extreme_outliers, 'RATE_PER_1000_N'] = 200

        return df_clean

    def create_features(self, clean_df):
        """هندسة الميزات بعد الخطوات الأساسية"""
        print(f"\n{'='*80}")
        print("FEATURE ENGINEERING (AFTER BASIC CLEANING STEPS)")
        print(f"{'='*80}")

        # الاحتفاظ بالأعمدة المهمة
        df_clean = clean_df[['DIM_TIME', 'GEO_NAME_SHORT', 'DIM_SEX', 'DIM_AGE', 'RATE_PER_1000_N']].copy()

        # تحويل السنة
        df_clean['year'] = df_clean['DIM_TIME'].astype(int)

        # One-hot encoding
        print("   → Applying one-hot encoding to categorical variables...")
        df_encoded = pd.get_dummies(
            df_clean,
            columns=['DIM_SEX', 'DIM_AGE', 'GEO_NAME_SHORT'],
            prefix=['sex', 'age', 'country'],
            dtype=float
        )

        # فصل المتغير المستهدف
        y = df_encoded['RATE_PER_1000_N'].values

        # تحضير الميزات
        feature_columns = [col for col in df_encoded.columns
                          if col not in ['DIM_TIME', 'RATE_PER_1000_N']]

        X = df_encoded[feature_columns].values.astype(float)

        # Metadata
        metadata = pd.DataFrame({
            'country': clean_df['GEO_NAME_SHORT'],
            'year'   : df_clean['year'],
            'u5mr'   : clean_df['RATE_PER_1000_N'].round(2)
        })

        print(f"   → Final feature matrix: {X.shape[0]} samples, {X.shape[1]} features")
        print(f"   → Target variable (RATE_PER_1000_N) ready for modeling")

        return X, y, metadata
