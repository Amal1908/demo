import pandas as pd
import numpy as np
import networkx as nx


def create_product_graph(data):

    G = nx.Graph()

    # Add product nodes
    for _, row in data.iterrows():

        G.add_node(
            row['article_id'],
            product_group=row['product_group_name'],
            garment_group=row['garment_group_name']
        )

    # Connect each product to a limited number of
    # products in the same product group
    grouped = data.groupby('product_group_name')

    for group, products in grouped:

        product_ids = products['article_id'].tolist()

        max_neighbours = 5

        for i in range(len(product_ids)):

            for j in range(i + 1, min(i + max_neighbours + 1, len(product_ids))):

                G.add_edge(product_ids[i], product_ids[j])

    return G


def detect_graph_anomalies(G):

    anomaly_scores = {}

    # Calculate degree of each product node
    for node in G.nodes():

        degree = G.degree(node)

        anomaly_scores[node] = degree

    # Identify nodes with low connectivity
    anomalies = {
        node: 1 if degree == 1 else 0
        for node, degree in anomaly_scores.items()
    }

    return anomalies

def get_graph_summary(G, anomalies):

    total_nodes = G.number_of_nodes()
    total_edges = G.number_of_edges()

    anomaly_count = sum(anomalies.values())
    normal_count = total_nodes - anomaly_count

    print("\n--- Graph Analysis Summary ---")
    print("Total Product Nodes:", total_nodes)
    print("Total Connections:", total_edges)
    print("Normal Products:", normal_count)
    print("Graph Anomalies:", anomaly_count)

    return anomaly_count