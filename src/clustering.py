from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
import pandas as pd

def evaluate_kmeans(scaled_df: pd.DataFrame, max_k = 10) -> tuple[range, list, list]:
    '''Tests multiple K-Means models to find the optimal number of clusters. Returns the inertias and silhouette scores for plotting.'''
    
    inertias = []
    silhouette_scores = []
    k_values = range(2, max_k + 1)
    
    for k in k_values:
        kmeans = KMeans(n_clusters = k, random_state = 42, n_init = 10)
        kmeans.fit(scaled_df)
        
        inertias.append(kmeans.inertia_)
        silhouette_scores.append(silhouette_score(scaled_df, kmeans.labels_))
        
    return k_values, inertias, silhouette_scores

def apply_kmeans(scaled_df: pd.DataFrame, original_index: str, optimal_k: int, output_filepath: str) -> tuple[pd.DataFrame, KMeans]:
    '''Fits the final K-Means model and saves the customer_id and cluster assignments to a CSV.'''
    
    #Fit the final model
    final_kmeans = KMeans(n_clusters=optimal_k, random_state=42, n_init=10)
    cluster_labels = final_kmeans.fit_predict(scaled_df)
    
    #Final dataframe with customer_id and cluster labels
    output_df = pd.DataFrame({'customer_id': original_index,'Cluster': cluster_labels})
    
    output_df.to_csv(output_filepath, index=False)
    
    print(f"Success! {len(output_df)} customers assigned to {optimal_k} clusters.")
    print(f"File saved to: {output_filepath}")
    
    return output_df, final_kmeans