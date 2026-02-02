import os
import pandas as pd
import networkx as nx
from src.graph.build_graph import build_fraud_graph
from src.data.load import load_expense_data

OUT_DIR = "graphs/graph_features"

def compute_graph_features(G: nx.Graph):
    # Centrality measures
    degree_centrality = nx.degree_centrality(G)
    betweenness = nx.betweenness_centrality(G, normalized=True)

    # Community detection (greedy modularity)
    communities = list(nx.algorithms.community.greedy_modularity_communities(G))
    community_map = {}
    for idx, comm in enumerate(communities):
        for node in comm:
            community_map[node] = idx

    records = []
    for node in G.nodes():
        records.append({
            "node": node,
            "node_type": G.nodes[node].get("node_type"),
            "degree_centrality": degree_centrality.get(node, 0.0),
            "betweenness": betweenness.get(node, 0.0),
            "community_id": community_map.get(node, -1)
        })

    return pd.DataFrame(records)


if __name__ == "__main__":
    os.makedirs(OUT_DIR, exist_ok=True)

    df = load_expense_data("data/raw/expenses.csv")
    G = build_fraud_graph(df)

    features_df = compute_graph_features(G)
    out_path = f"{OUT_DIR}/node_graph_features.csv"
    features_df.to_csv(out_path, index=False)

    print(f"Graph features saved to {out_path}")
    print(features_df.head())
