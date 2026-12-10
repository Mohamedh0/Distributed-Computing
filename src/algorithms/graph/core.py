"""Core algorithms for undirected, unweighted graph processing."""

from __future__ import annotations

from collections import deque
from collections.abc import Hashable, Iterable, Mapping
from typing import TypeAlias

Node: TypeAlias = Hashable
Graph: TypeAlias = dict[Node, list[Node]]


def build_graph(
    edges: Iterable[tuple[Node, Node]],
    nodes: Iterable[Node] = (),
) -> Graph:
    """Build an undirected adjacency list, preserving isolated nodes."""
    graph: Graph = {node: [] for node in nodes}

    for left, right in edges:
        graph.setdefault(left, [])
        graph.setdefault(right, [])
        if right not in graph[left]:
            graph[left].append(right)
        if left not in graph[right]:
            graph[right].append(left)

    return graph


def breadth_first_search(
    graph: Mapping[Node, list[Node]],
    start: Node,
) -> tuple[list[Node], dict[Node, int]]:
    """Return visit order and hop distance for nodes reachable from start."""
    if start not in graph:
        return [], {}

    queue = deque([start])
    distance = {start: 0}
    order: list[Node] = []

    while queue:
        node = queue.popleft()
        order.append(node)
        for neighbor in graph.get(node, []):
            if neighbor not in distance:
                distance[neighbor] = distance[node] + 1
                queue.append(neighbor)

    return order, distance


def shortest_path(
    graph: Mapping[Node, list[Node]],
    start: Node,
    target: Node,
) -> list[Node] | None:
    """Return one shortest path in an unweighted graph, or None if unreachable."""
    if start not in graph or target not in graph:
        return None

    queue = deque([start])
    parent: dict[Node, Node | None] = {start: None}

    while queue:
        node = queue.popleft()
        if node == target:
            break
        for neighbor in graph.get(node, []):
            if neighbor not in parent:
                parent[neighbor] = node
                queue.append(neighbor)

    if target not in parent:
        return None

    path: list[Node] = []
    node: Node | None = target
    while node is not None:
        path.append(node)
        node = parent[node]
    path.reverse()
    return path


def degree_centrality(graph: Mapping[Node, list[Node]]) -> dict[Node, float]:
    """Return normalized degree (neighbors divided by the maximum possible)."""
    node_count = len(graph)
    if node_count <= 1:
        return {node: 0.0 for node in graph}
    return {
        node: len(graph.get(node, [])) / (node_count - 1)
        for node in graph
    }


def page_rank(
    graph: Mapping[Node, list[Node]],
    damping: float = 0.85,
    tolerance: float = 1e-8,
    max_iterations: int = 100,
) -> dict[Node, float]:
    """Compute PageRank iteratively, redistributing rank from isolated nodes."""
    nodes = list(graph)
    node_count = len(nodes)
    if node_count == 0:
        return {}
    if not 0.0 <= damping <= 1.0:
        raise ValueError("damping must be between 0 and 1.")
    if tolerance <= 0:
        raise ValueError("tolerance must be positive.")
    if max_iterations < 1:
        raise ValueError("max_iterations must be at least 1.")

    rank = {node: 1.0 / node_count for node in nodes}

    for _ in range(max_iterations):
        dangling_rank = sum(rank[node] for node in nodes if not graph.get(node, []))
        new_rank = {
            node: (1.0 - damping) / node_count
            + damping * dangling_rank / node_count
            for node in nodes
        }

        for source in nodes:
            neighbors = graph.get(source, [])
            if neighbors:
                contribution = damping * rank[source] / len(neighbors)
                for neighbor in neighbors:
                    new_rank[neighbor] += contribution

        largest_change = max(abs(new_rank[node] - rank[node]) for node in nodes)
        rank = new_rank
        if largest_change < tolerance:
            break

    return rank

def generate_random_graph(
    node_count: int,
    edge_count: int,
    random_seed: int = 42,
) -> Graph:
    """Generate a reproducible sparse undirected graph with integer node IDs."""
    import random

    if node_count < 0 or edge_count < 0:
        raise ValueError("node_count and edge_count must be non-negative.")
    maximum_edges = node_count * (node_count - 1) // 2
    if edge_count > maximum_edges:
        raise ValueError(
            f"edge_count ({edge_count}) exceeds the maximum ({maximum_edges}) "
            f"for {node_count} undirected nodes."
        )

    graph: Graph = {node: [] for node in range(node_count)}
    if edge_count == 0:
        return graph

    rng = random.Random(random_seed)
    edge_indices = rng.sample(range(maximum_edges), edge_count)

    # Map each sampled index to one pair in the upper triangle without building
    # a potentially huge list containing every possible edge.
    for edge_index in edge_indices:
        low, high = 0, node_count - 1
        while low < high:
            middle = (low + high) // 2
            row_start = middle * (2 * node_count - middle - 1) // 2
            if row_start <= edge_index:
                low = middle + 1
            else:
                high = middle

        left = low - 1
        left_row_start = left * (2 * node_count - left - 1) // 2
        right = left + 1 + (edge_index - left_row_start)
        graph[left].append(right)
        graph[right].append(left)

    return graph


def load_graph_from_csv(path: str) -> Graph:
    """Load an undirected edge list from a CSV with source,target columns.

    A header is optional. Without one, the first two columns are treated as
    the endpoint IDs. Additional columns are ignored.
    """
    import csv
    from itertools import chain

    with open(path, newline="", encoding="utf-8-sig") as stream:
        rows = csv.reader(stream)
        first = next(rows, None)
        if first is None:
            return {}

        normalized = [cell.strip().lower() for cell in first]
        if "source" in normalized and "target" in normalized:
            source_index = normalized.index("source")
            target_index = normalized.index("target")
            edge_rows = rows
        else:
            source_index, target_index = 0, 1
            edge_rows = chain((first,), rows)

        edges: list[tuple[str, str]] = []
        for row_number, row in enumerate(edge_rows, start=2):
            if not row or all(not cell.strip() for cell in row):
                continue
            if max(source_index, target_index) >= len(row):
                raise ValueError(f"CSV row {row_number} does not contain both node IDs.")
            edges.append((row[source_index].strip(), row[target_index].strip()))

    return build_graph(edges)
