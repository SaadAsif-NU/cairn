"""Graph algorithms, implemented from scratch over :class:`KnowledgeGraph`.

Three algorithms carry the retrieval story:

* **shortest_path** (breadth-first search) finds how two entities connect, which
  becomes the *reasoning path* returned with an answer.
* **pagerank** scores entity importance so that, among many matches, the
  central ones surface first.
* **communities** (greedy modularity, the Louvain local-moving phase) clusters
  the graph into topics, so retrieval can pull in a whole neighborhood of
  related context.

None of this uses networkx; the graph's adjacency index is walked directly.
Everything is deterministic: node processing follows insertion order and ties
break on the lowest id, so the same graph always yields the same result.
"""

from __future__ import annotations

from collections import deque

import numpy as np

from cairn.graph import KnowledgeGraph, Relation


def shortest_path(graph: KnowledgeGraph, source: str, target: str) -> list[str] | None:
    """Return the shortest entity path from ``source`` to ``target``.

    Breadth-first over the undirected adjacency. Returns the list of entity
    keys (inclusive of both ends), or ``None`` if they are not connected.
    """
    if source == target:
        return [source] if graph.has_entity(source) else None
    if not (graph.has_entity(source) and graph.has_entity(target)):
        return None

    predecessor: dict[str, str] = {source: source}
    queue: deque[str] = deque([source])
    while queue:
        node = queue.popleft()
        for neighbor in sorted(graph.neighbors(node)):
            if neighbor in predecessor:
                continue
            predecessor[neighbor] = node
            if neighbor == target:
                return _reconstruct(predecessor, source, target)
            queue.append(neighbor)
    return None


def path_relations(graph: KnowledgeGraph, path: list[str]) -> list[Relation]:
    """Return the connecting relation for each hop along ``path``.

    For each adjacent pair, the highest-weight relation between them is chosen,
    so the narrated path uses the best-supported edge.
    """
    relations: list[Relation] = []
    for a, b in zip(path, path[1:], strict=False):
        candidates = graph.relations_between(a, b)
        if candidates:
            relations.append(max(candidates, key=lambda r: r.weight))
    return relations


def pagerank(
    graph: KnowledgeGraph,
    damping: float = 0.85,
    max_iterations: int = 100,
    tolerance: float = 1e-8,
) -> dict[str, float]:
    """Weighted PageRank over the undirected graph via power iteration.

    Edge weights (relation strengths) bias the random walk toward
    better-supported connections. Dangling (isolated) entities redistribute
    their mass uniformly. Returns a key to score map that sums to 1.
    """
    keys = [e.key for e in graph.entities()]
    n = len(keys)
    if n == 0:
        return {}
    if n == 1:
        return {keys[0]: 1.0}

    index = {key: i for i, key in enumerate(keys)}
    weights = np.zeros((n, n), dtype=np.float64)
    for relation in graph.relations():
        i, j = index[relation.source], index[relation.target]
        w = float(relation.weight)
        weights[i, j] += w
        weights[j, i] += w  # undirected

    out_strength = weights.sum(axis=1)
    dangling = out_strength == 0.0
    # Column-stochastic transition matrix: column i is the distribution leaving i.
    safe = np.where(dangling, 1.0, out_strength)
    transition = (weights / safe[:, None]).T

    rank = np.full(n, 1.0 / n)
    teleport = (1.0 - damping) / n
    for _ in range(max_iterations):
        dangling_mass = damping * rank[dangling].sum() / n
        updated = teleport + dangling_mass + damping * (transition @ rank)
        if np.abs(updated - rank).sum() < tolerance:
            rank = updated
            break
        rank = updated

    rank = rank / rank.sum()
    return {key: float(rank[i]) for key, i in index.items()}


def communities(graph: KnowledgeGraph, max_iterations: int = 50) -> dict[str, int]:
    """Cluster entities into communities by greedy modularity optimization.

    This is the local-moving phase of the Louvain method: every entity starts
    in its own community, then each is repeatedly moved to the neighboring
    community that most increases modularity, until no move helps. Modularity
    rewards dense intra-community linkage over what random chance would give, so
    two triangles joined by a single bridge stay two communities where simpler
    label propagation would collapse them into one. Node order is fixed and ties
    break on the lowest community id, so the result is deterministic. Ids are
    renumbered by first appearance to be stable and contiguous.
    """
    keys = [e.key for e in graph.entities()]
    if not keys:
        return {}

    adjacency = _weighted_adjacency(graph, keys)
    strength = {key: sum(adjacency[key].values()) for key in keys}
    total = 0.5 * sum(strength.values())  # total edge weight m
    if total == 0.0:
        return _renumber(keys, {key: i for i, key in enumerate(keys)})

    community = {key: i for i, key in enumerate(keys)}
    community_strength = {i: strength[key] for i, key in enumerate(keys)}

    for _ in range(max_iterations):
        moved = False
        for key in keys:
            current = community[key]
            k_i = strength[key]
            # Detach the node from its community before scoring candidates.
            community_strength[current] -= k_i
            weight_to = _neighbor_community_weights(key, adjacency, community)
            target = _best_community(current, k_i, weight_to, community_strength, total)
            community[key] = target
            community_strength[target] += k_i
            if target != current:
                moved = True
        if not moved:
            break

    return _renumber(keys, community)


# ----------------------------------------------------------------------
# helpers
# ----------------------------------------------------------------------


def _reconstruct(predecessor: dict[str, str], source: str, target: str) -> list[str]:
    path = [target]
    while path[-1] != source:
        path.append(predecessor[path[-1]])
    path.reverse()
    return path


def _weighted_adjacency(graph: KnowledgeGraph, keys: list[str]) -> dict[str, dict[str, float]]:
    """Symmetric neighbor -> summed edge weight map for every entity."""
    adjacency: dict[str, dict[str, float]] = {key: {} for key in keys}
    for relation in graph.relations():
        w = float(relation.weight)
        adjacency[relation.source][relation.target] = (
            adjacency[relation.source].get(relation.target, 0.0) + w
        )
        adjacency[relation.target][relation.source] = (
            adjacency[relation.target].get(relation.source, 0.0) + w
        )
    return adjacency


def _neighbor_community_weights(
    key: str, adjacency: dict[str, dict[str, float]], community: dict[str, int]
) -> dict[int, float]:
    weights: dict[int, float] = {}
    for neighbor, weight in adjacency[key].items():
        c = community[neighbor]
        weights[c] = weights.get(c, 0.0) + weight
    return weights


def _best_community(
    current: int,
    k_i: float,
    weight_to: dict[int, float],
    community_strength: dict[int, float],
    total: float,
) -> int:
    """Pick the community maximizing modularity gain (ties -> lowest id).

    Gain of placing node i in community c is ``w_{i,c} - Sigma_tot(c) * k_i /
    (2m)``, the standard Louvain move criterion. Staying put is always a
    candidate (its gain uses the community with i already removed).
    """
    best_community = current
    best_gain = weight_to.get(current, 0.0) - community_strength[current] * k_i / (2.0 * total)
    for candidate in sorted(weight_to):
        gain = weight_to[candidate] - community_strength[candidate] * k_i / (2.0 * total)
        if gain > best_gain or (gain == best_gain and candidate < best_community):
            best_gain = gain
            best_community = candidate
    return best_community


def _renumber(keys: list[str], labels: dict[str, int]) -> dict[str, int]:
    remap: dict[int, int] = {}
    out: dict[str, int] = {}
    for key in keys:
        original = labels[key]
        if original not in remap:
            remap[original] = len(remap)
        out[key] = remap[original]
    return out
