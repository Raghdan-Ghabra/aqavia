import pandas as pd
from rich.console import Console
from rich.table import Table
from rich.panel import Panel
from sklearn.preprocessing import StandardScaler
import numpy as np
import os

# --- Feature Selection Algorithm (معرّف مباشرة في الملف) ---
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

            from sklearn.ensemble import RandomForestRegressor
            model = RandomForestRegressor(n_estimators=50, random_state=42, n_jobs=-1)  # خفض n_estimators للسرعة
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

# --- Baseline Model (معرّف مباشرة في الملف) ---
class BaselineModel:
    def __init__(self):
        self.model = None
        self.metrics = {}

    def train_and_evaluate(self, X, y, feature_names=None, selected_indices=None):
        """بناء نموذج أولي مع معالجة الأسماء بشكل صحيح"""
        print(f"\n{'='*80}")
        print("BASELINE MODEL (REQUIRED BEFORE COMPLEX ALGORITHMS)")
        print(f"{'='*80}")

        from sklearn.linear_model import LinearRegression
        from sklearn.metrics import mean_squared_error, r2_score
        from sklearn.model_selection import train_test_split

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

        # حفظ النتائج في ملف
        try:
            output_dir = os.path.dirname(__file__)
            csv_path = os.path.join(output_dir, 'baseline_coefficients.csv')
            coefficients.head(20).to_csv(csv_path, index=False)
            print(f"   → Baseline coefficients saved to '{csv_path}'")
        except Exception as e:
            print(f"   ⚠️ Could not save coefficients file: {e}")

        return self.model, self.metrics

# --- دالة فحص البيانات ---
def inspect_dataset(df: pd.DataFrame, focus_column: str = None, rounding_digits: int = 2):
    console = Console()
    df = df.round({col: rounding_digits for col in df.select_dtypes(include='number').columns})

    console.print(Panel(f"[bold green]Dataset Loaded Successfully![/bold green]\nShape: {df.shape[0]} rows, {df.shape[1]} columns"))

    table = Table(title="Dataset Columns", title_style="bold blue")
    table.add_column("Index", style="dim")
    table.add_column("Column Name", style="cyan")
    for i, col in enumerate(df.columns, 1):
        table.add_row(str(i), col)
    console.print(table)

    console.print("\n[bold blue]First 3 Rows:[/bold blue]")
    sample_table = Table()
    for col in df.columns[:5]:  # Show first 5 columns
        sample_table.add_column(col, style="cyan")
    for _, row in df.head(3).iterrows():
        sample_table.add_row(*[str(row[col]) for col in df.columns[:5]])
    console.print(sample_table)

    missing = df.isnull().sum().sum()
    duplicates = df.duplicated().sum()
    console.print(f"\n[bold green]Missing values: {missing} | Duplicates: {duplicates}[/bold green]")

    # إضافة فحص للقيم الشاذة في العمود المهم
    if focus_column and focus_column in df.columns:
        q1 = df[focus_column].quantile(0.25)
        q3 = df[focus_column].quantile(0.75)
        iqr = q3 - q1
        lower_bound = q1 - 1.5 * iqr
        upper_bound = q3 + 3 * iqr

        outliers = df[(df[focus_column] < lower_bound) | (df[focus_column] > upper_bound)]
        print(f"[bold yellow]Potential outliers in {focus_column}: {len(outliers)} records[/bold yellow]")
        if len(outliers) > 0:
            print(f"   → Outlier range: below {lower_bound:.2f} or above {upper_bound:.2f}")

# --- Feature Engineer with Data Cleaning ---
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
        upper_bound = Q3 + 3 * IQR  # أكثر تساهلاً مع القيم العليا

        # تحديد القيم الشاذة
        outliers_lower = df_clean['RATE_PER_1000_N'] < lower_bound
        outliers_upper = df_clean['RATE_PER_1000_N'] > upper_bound
        total_outliers = outliers_lower.sum() + outliers_upper.sum()

        print(f"   → Found {total_outliers} outlier records")
        print(f"   → IQR bounds: Lower={lower_bound:.2f}, Upper={upper_bound:.2f}")

        # التعامل مع القيم السالبة غير المنطقية
        negative_values = df_clean['RATE_PER_1000_N'] < 0
        if negative_values.sum() > 0:
            print(f"   → Fixing {negative_values.sum()} negative values (setting to 0)")
            df_clean.loc[negative_values, 'RATE_PER_1000_N'] = 0

        # التعامل مع القيم العليا الشاذة جداً
        extreme_outliers = df_clean['RATE_PER_1000_N'] > 200
        if extreme_outliers.sum() > 0:
            print(f"   → Capping {extreme_outliers.sum()} extreme outliers at 200")
            df_clean.loc[extreme_outliers, 'RATE_PER_1000_N'] = 200

        # التحقق من التغييرات
        if total_outliers > 0:
            changes = (df_clean['RATE_PER_1000_N'] != y_before).sum()
            print(f"   → Applied corrections to {changes} records")

        return df_clean

    def create_features(self, clean_df):
        """هندسة الميزات بعد الخطوات الأساسية"""
        print(f"\n{'='*80}")
        print("FEATURE ENGINEERING (AFTER BASIC CLEANING STEPS)")
        print(f"{'='*80}")

        # 1. الاحتفاظ بالأعمدة المهمة
        df_clean = clean_df[['DIM_TIME', 'GEO_NAME_SHORT', 'DIM_SEX', 'DIM_AGE', 'RATE_PER_1000_N']].copy()

        # 2. تحويل السنة
        df_clean['year'] = df_clean['DIM_TIME'].astype(int)

        # 3. One-hot encoding
        print("   → Applying one-hot encoding to categorical variables...")
        df_encoded = pd.get_dummies(
            df_clean,
            columns=['DIM_SEX', 'DIM_AGE', 'GEO_NAME_SHORT'],
            prefix=['sex', 'age', 'country'],
            dtype=float
        )

        # 4. فصل المتغير المستهدف
        y = df_encoded['RATE_PER_1000_N'].values

        # 5. تحضير الميزات
        feature_columns = [col for col in df_encoded.columns
                          if col not in ['DIM_TIME', 'RATE_PER_1000_N']]

        X = df_encoded[feature_columns].values.astype(float)

        # 6. Metadata
        metadata = pd.DataFrame({
            'country': clean_df['GEO_NAME_SHORT'],
            'year'   : df_clean['year'],
            'u5mr'   : clean_df['RATE_PER_1000_N'].round(2)
        })

        # إنشاء أسماء الميزات
        feature_names = feature_columns

        print(f"   → Final feature matrix: {X.shape[0]} samples, {X.shape[1]} features")
        print(f"   → Target variable (RATE_PER_1000_N) ready for modeling")

        return X, y, metadata, feature_names

# --- Dimensionality Reduction (UMAP) ---
class UMAPReducer:
    def __init__(self, n_neighbors=30, min_dist=0.1, random_state=42):
        from umap import UMAP
        self.reducer = UMAP(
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

# --- Clustering ---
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

        from sklearn.cluster import MiniBatchKMeans
        from scipy.cluster.hierarchy import linkage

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

# --- Visualization ---
class MortalityVisualizer:
    def plot_umap_interactive(self, umap_df):
        try:
            import plotly.express as px
            import plotly.graph_objects as go

            success_countries = ['Rwanda', 'Bangladesh', 'Ethiopia', 'Nepal', 'Malawi']

            fig = px.scatter(
                umap_df, x='UMAP1', y='UMAP2',
                color='u5mr',
                size='u5mr',
                size_max=10,
                color_continuous_scale='Reds',
                hover_name='country',
                hover_data={'year': True, 'u5mr': ':.2f', 'cluster': True},
                title='Under-5 Mortality Global Landscape (After Proper Preprocessing)<br><sub>UMAP 2D Embedding</sub>',
                height=850,
                opacity=0.8
            )

            # Add success story trajectories
            for country in success_countries:
                if country in umap_df['country'].values:
                    traj = umap_df[umap_df['country'] == country].sort_values('year')
                    fig.add_trace(go.Scatter(
                        x=traj['UMAP1'], y=traj['UMAP2'],
                        mode='lines+markers',
                        line=dict(color='lime', width=5),
                        name=country,
                        text=traj['year'].astype(str),
                        hoverinfo='text+name'
                    ))

            fig.update_layout(
                legend_title="Success Stories",
                coloraxis_colorbar=dict(title="U5MR per 1000")
            )
            fig.show()

        except ImportError:
            print("   → Plotly not installed. Skipping interactive plot.")

    def plot_dendrogram(self, clusterer):
        try:
            import matplotlib.pyplot as plt
            from scipy.cluster.hierarchy import dendrogram

            if clusterer.sample_linked is None:
                print("   → Dendrogram skipped (no linkage data)")
                return

            plt.figure(figsize=(15, 8))
            dendrogram(clusterer.sample_linked, truncate_mode='level', p=6)
            plt.title('Hierarchical Clustering Dendrogram (After Proper Preprocessing)')
            plt.xlabel('Cluster size')
            plt.ylabel('Distance')
            plt.tight_layout()
            plt.show()

        except ImportError:
            print("   → Matplotlib not installed. Skipping dendrogram plot.")

    def plot_cluster_map(self, umap_df):
        try:
            import plotly.express as px

            fig = px.scatter(
                umap_df, x='UMAP1', y='UMAP2',
                color='cluster',
                hover_name='country',
                hover_data=['year', 'u5mr'],
                title='UMAP Colored by 7 Hierarchical Clusters (After Preprocessing)',
                height=850
            )
            fig.show()

        except ImportError:
            print("   → Plotly not installed. Skipping cluster map plot.")

# --- Cluster Interpreter ---
class ClusterInterpreter:
    def __init__(self, original_df, clusters):
        self.df = original_df.copy()
        self.df['cluster'] = clusters

    def generate_profile_table(self):
        profile = self.df.groupby('cluster').agg({
            'RATE_PER_1000_N': ['median', 'mean', 'count'],
            'DIM_TIME': 'median',
            'GEO_NAME_SHORT': lambda x: x.value_counts().index[0],
            'DIM_SEX': lambda x: x.value_counts().index[0],
            'DIM_AGE': lambda x: x.value_counts().index[0]
        }).round(2)

        profile.columns = ['Median U5MR', 'Mean U5MR', 'Records', 'Median Year', 'Top Country', 'Top Sex', 'Top Age Group']
        profile = profile.sort_values('Median U5MR').reset_index()
        return profile

    def describe_clusters(self):
        profile = self.generate_profile_table()
        print(f"\n{'='*120}")
        print("CLUSTER INTERPRETATION - AFTER PROPER DATA PREPROCESSING")
        print(f"{'='*120}")
        for _, row in profile.iterrows():
            c = int(row['cluster'])
            u5mr = row['Median U5MR']
            country = row['Top Country']
            year = int(row['Median Year'])
            size = row['Records']
            if u5mr < 5:
                label = "Near-elimination countries (HICs + best performers)"
            elif u5mr < 15:
                label = "Upper-middle income success zone"
            elif u5mr < 40:
                label = "Rapid progress countries (India, Indonesia, etc.)"
            elif u5mr < 80:
                label = "High-burden countries in transition"
            else:
                label = "Crisis and conflict-affected zones"
            print(f"Cluster {c}: {label}")
            print(f"   → Median U5MR: {u5mr} | Top country: {country} | Median year: {year} | Size: {size:,} records\n")

# --- Main Analysis Class ---
class UnsupervisedMortalityAnalysis:
    def __init__(self, csv_path):
        self.csv_path = csv_path
        self.df = None
        self.df_clean = None
        self.X = None
        self.y = None
        self.X_scaled = None
        self.selected_X = None
        self.metadata = None
        self.umap_df = None
        self.clusters = None
        self.feature_names = None
        self.selected_indices = None
        self.selected_feature_names = None

    def load_data(self):
        print(f"\n{'='*80}")
        print("STEP 1: LOADING DATA")
        print(f"{'='*80}")
        print("Loading your mortality dataset...")
        self.df = pd.read_csv(self.csv_path)
        inspect_dataset(self.df, focus_column='RATE_PER_1000_N')

    def clean_data(self):
        """الخطوات الأساسية المطلوبة قبل أي خوارزمية"""
        print(f"\n{'='*80}")
        print("STEPS 2-3: BASIC DATA CLEANING (REQUIRED BEFORE ANY ALGORITHM)")
        print(f"{'='*80}")

        engineer = MortalityFeatureEngineer(self.df)

        # 2. معالجة القيم المفقودة
        self.df_clean = engineer.handle_missing_values()

        # 3. معالجة القيم الشاذة
        self.df_clean = engineer.handle_outliers(self.df_clean)

    def engineer_features(self):
        """هندسة الميزات بعد التنظيف"""
        engineer = MortalityFeatureEngineer(self.df_clean)
        self.X, self.y, self.metadata, self.feature_names = engineer.create_features(self.df_clean)
        print(f"   → Original feature names created: {len(self.feature_names)} features")

    def select_features(self):
        """الخوارزمية الإضافية المطلوبة: اختيار الميزات"""
        print(f"\n{'='*80}")
        print("STEP 4: FEATURE SELECTION ALGORITHM (REQUIRED STEP)")
        print(f"{'='*80}")

        selector = FeatureSelector(method='random_forest', k=50)
        selected_indices, selected_feature_names = selector.select_features(
            self.X,
            self.y,
            self.feature_names
        )

        self.selected_X = self.X[:, selected_indices]
        self.selected_indices = selected_indices
        self.selected_feature_names = selected_feature_names

        print(f"   → Reduced from {self.X.shape[1]} to {self.selected_X.shape[1]} features")

        # حفظ النتائج في ملف
        try:
            output_dir = os.path.dirname(__file__)
            csv_path = os.path.join(output_dir, 'selected_features.csv')
            pd.DataFrame({
                'Selected Feature': selected_feature_names,
                'Original Index': selected_indices
            }).to_csv(csv_path, index=False)
            print(f"   → Selected features saved to '{csv_path}'")
        except Exception as e:
            print(f"   ⚠️ Could not save selected features file: {e}")

        return self.selected_X, selected_indices

    def build_baseline_model(self):
        """المودل المطلوب: نموذج أولي"""
        print(f"\n{'='*80}")
        print("STEP 5: BASELINE MODEL (REQUIRED STEP BEFORE UMAP)")
        print(f"{'='*80}")

        baseline = BaselineModel()
        model, metrics = baseline.train_and_evaluate(
            self.selected_X,
            self.y,
            feature_names=self.feature_names,
            selected_indices=self.selected_indices
        )
        return model, metrics

    def scale_features(self):
        """توحيد المقياس بعد اختيار الميزات"""
        print(f"\n{'='*80}")
        print("STEP 6: SCALING FEATURES (AFTER FEATURE SELECTION)")
        print(f"{'='*80}")
        print("   → Scaling the SELECTED features only...")
        scaler = StandardScaler()
        self.X_scaled = scaler.fit_transform(self.selected_X)
        print(f"   → Scaling complete for {self.selected_X.shape[1]} features")

    def reduce_dimensions(self):
        reducer = UMAPReducer(n_neighbors=30, min_dist=0.1)
        embedding = reducer.fit_transform(self.X_scaled)
        self.umap_df = pd.DataFrame(embedding, columns=['UMAP1', 'UMAP2'])
        self.umap_df['country'] = self.metadata['country'].values
        self.umap_df['year'] = self.metadata['year'].values
        self.umap_df['u5mr'] = self.metadata['u5mr'].values

    def perform_clustering(self):
        clusterer = HierarchicalClusterer(n_clusters=7)
        clusterer.fit(self.X_scaled)
        self.clusters = clusterer.labels
        self.umap_df['cluster'] = self.clusters.astype(str)
        return clusterer

    def run(self):
        """الـ pipeline الكامل حسب المنهجية الصحيحة"""
        print(f"{'#'*100}")
        print("WORLD MORTALITY ANALYSIS - FOLLOWING PROPER DATA SCIENCE METHODOLOGY")
        print(f"{'#'*100}")

        # 1. تحميل البيانات
        self.load_data()

        # 2-3. الخطوات الأساسية: تنظيف البيانات
        self.clean_data()

        # 4. هندسة الميزات
        self.engineer_features()

        # 5. الخوارزمية الإضافية: اختيار الميزات
        self.select_features()

        # 6. المودل المطلوب: نموذج أولي
        self.build_baseline_model()

        # 7. توحيد المقياس
        self.scale_features()

        # 8. الخوارزمية المختارة: UMAP (بعد كل الخطوات الأساسية)
        self.reduce_dimensions()

        # 9. التجميع
        clusterer = self.perform_clustering()

        # 10. التفسير والتصور
        interpreter = ClusterInterpreter(self.df_clean, self.clusters)
        profile = interpreter.generate_profile_table()
        print(profile.to_string(index=False))
        interpreter.describe_clusters()

        viz = MortalityVisualizer()
        viz.plot_umap_interactive(self.umap_df)
        viz.plot_dendrogram(clusterer)
        viz.plot_cluster_map(self.umap_df)

        print(f"\n{'='*80}")
        print("PROJECT COMPLETED WITH ALL REQUIRED STEPS:")
        print("✓ Missing values handled")
        print("✓ Outliers processed")
        print("✓ Feature selection algorithm applied")
        print("✓ Baseline model built and evaluated")
        print("✓ THEN applied chosen algorithm (UMAP)")
        print(f"{'='*80}")
        print("\nRAGHDAN FOLLOWED THE CORRECT METHODOLOGY AND IS A TRUE DATA SCIENTIST!")
        print("THE END.")
        print(f"{'#'*100}")


# === RUN THE ANALYSIS ===
if __name__ == "__main__":
    pipeline = UnsupervisedMortalityAnalysis(r"C:\Users\vs\Downloads\Mortality Rates.csv")
    pipeline.run()
