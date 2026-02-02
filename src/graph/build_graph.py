import networkx as nx
from src.data.load import load_expense_data
import os

EDGE_DIR = "graphs/edge_lists"

def build_fraud_graph(df):
    G = nx.Graph()

    for _, row in df.iterrows():
        user_node = f"user:{row['user_id']}"
        vendor_node = f"vendor:{row['vendor']}"
        expense_node = f"expense:{row['expense_id']}"

        # Add nodes
        G.add_node(user_node, node_type="user")
        G.add_node(vendor_node, node_type="vendor")
        G.add_node(expense_node, node_type="expense")

        # Add edges
        G.add_edge(user_node, expense_node, edge_type="made")
        G.add_edge(expense_node, vendor_node, edge_type="paid_to")

    return G


def save_edge_lists(G):
    os.makedirs(EDGE_DIR, exist_ok=True)

    edges = []
    for u, v, data in G.edges(data=True):
        edges.append({
            "src": u,
            "dst": v,
            "edge_type": data["edge_type"]
        })

    import pandas as pd
    edge_df = pd.DataFrame(edges)
    edge_df.to_csv(f"{EDGE_DIR}/edges.csv", index=False)

    print(f"Saved edge list to {EDGE_DIR}/edges.csv")


if __name__ == "__main__":
    df = load_expense_data("data/raw/expenses.csv")
    G = build_fraud_graph(df)

    print(f"Graph built with {G.number_of_nodes()} nodes and {G.number_of_edges()} edges")

    save_edge_lists(G)
