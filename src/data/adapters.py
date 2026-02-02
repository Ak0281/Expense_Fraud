import pandas as pd

def adapt_credit_card_dataset(df: pd.DataFrame) -> pd.DataFrame:
    """
    Adapts credit card fraud dataset to internal expense schema
    """

    adapted = pd.DataFrame()

    # Map fields
    adapted["expense_id"] = df.index
    adapted["amount"] = df["Amount"]

    # Since graph features don't exist, initialize safely
    graph_defaults = {
        "user_degree_centrality": 0.0,
        "vendor_degree_centrality": 0.0,
        "expense_degree_centrality": 0.0,
        "expense_betweenness": 0.0,
        "expense_community_id": -1,
    }

    for col, val in graph_defaults.items():
        adapted[col] = val

    return adapted
