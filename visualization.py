# visualization.py
import plotly.express as px
import plotly.graph_objects as go
import matplotlib.pyplot as plt
from scipy.cluster.hierarchy import dendrogram

class MortalityVisualizer:
    def plot_umap_interactive(self, umap_df, success_countries=None):
        if success_countries is None:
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

    def plot_dendrogram(self, clusterer):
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

    def plot_cluster_map(self, umap_df):
        fig = px.scatter(
            umap_df, x='UMAP1', y='UMAP2',
            color='cluster',
            hover_name='country',
            hover_data=['year', 'u5mr'],
            title='UMAP Colored by 7 Hierarchical Clusters (After Preprocessing)',
            height=850
        )
        fig.show()
