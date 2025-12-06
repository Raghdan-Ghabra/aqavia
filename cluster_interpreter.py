# cluster_interpreter.py
import pandas as pd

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
