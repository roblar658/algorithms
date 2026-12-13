import heapq

## Antatt orginal ide bak dijikstra algortime

# ---------------------------------------------------------
# 1. SVART BOKS: Umodifisert Prims algoritme
# ---------------------------------------------------------
def black_box_prim(edges, num_nodes):
    if not edges:
        return []

    adj = {i: [] for i in range(num_nodes)}
    for u, v, w in edges:
        adj[u].append((v, w))
        adj[v].append((u, w))

    start = edges[0][0]
    visited = {start}
    mst_edges = []
    pq = []

    for v, w in adj[start]:
        heapq.heappush(pq, (w, start, v))

    while pq and len(visited) < num_nodes:
        w, u, v = heapq.heappop(pq)
        if v in visited:
            continue
        visited.add(v)
        mst_edges.append((u, v, w))
        for nxt, nxt_w in adj[v]:
            if nxt not in visited:
                heapq.heappush(pq, (nxt_w, v, nxt))

    return mst_edges


# ---------------------------------------------------------
# 2. LØS DIJKSTRA VED HJELP AV BLACK_BOX_PRIM
# ---------------------------------------------------------
def dijkstra_via_prim(graph, start, num_nodes):
    dist = {i: float("inf") for i in range(num_nodes)}
    parent = {i: None for i in range(num_nodes)}
    dist[start] = 0
    visited = {start}

    while len(visited) < num_nodes:
        transformed_edges = []
        edge_lookup = {}

        for u in visited:
            for v, w in graph.get(u, []):
                if v not in visited:
                    effective_cost = dist[u] + w
                    if (0, v + 1) not in edge_lookup or effective_cost < edge_lookup[(0, v + 1)][0]:
                        edge_lookup[(0, v + 1)] = (effective_cost, u, v)

        if not edge_lookup:
            break

        for (su, sv), (eff_cost, orig_u, orig_v) in edge_lookup.items():
            transformed_edges.append((su, sv, eff_cost))

        mst = black_box_prim(transformed_edges, num_nodes + 1)

        _, chosen_sv, best_total_dist = mst[0]
        _, best_u, best_v = edge_lookup[(0, chosen_sv)]

        visited.add(best_v)
        dist[best_v] = best_total_dist
        parent[best_v] = best_u

    return dist, parent


# ---------------------------------------------------------
# 3. REFERANSE-DIJKSTRA (Fasit for verifisering)
# ---------------------------------------------------------
def reference_dijkstra(graph, start, num_nodes):
    dist = {i: float("inf") for i in range(num_nodes)}
    dist[start] = 0
    pq = [(0, start)]

    while pq:
        d, u = heapq.heappop(pq)
        if d > dist[u]:
            continue
        for v, w in graph.get(u, []):
            if dist[u] + w < dist[v]:
                dist[v] = dist[u] + w
                heapq.heappush(pq, (dist[v], v))

    return dist


# ---------------------------------------------------------
# 4. HJELPEFUNKSJON FOR STI-REKONSTRUKSJON
# ---------------------------------------------------------
def reconstruct_path(parent, target):
    path = []
    curr = target
    while curr is not None:
        path.append(curr)
        curr = parent[curr]
    return list(reversed(path))


# ---------------------------------------------------------
# 5. MAIN MED TESTSUITE
# ---------------------------------------------------------
def main():
    # Test 1: Trekantgrafen der MST != Korteste vei
    # A(0)->B(1)=10, B(1)->C(2)=2, A(0)->C(2)=11
    g1 = {
        0: [(1, 10), (2, 11)],
        1: [(0, 10), (2, 2)],
        2: [(0, 11), (1, 2)],
    }
    dist1, parent1 = dijkstra_via_prim(g1, start=0, num_nodes=3)
    expected1 = reference_dijkstra(g1, start=0, num_nodes=3)
    assert dist1 == expected1 == {0: 0, 1: 10, 2: 11}, f"Test 1 feilet: {dist1}"
    assert reconstruct_path(parent1, 2) == [0, 2], f"Feil sti i Test 1: {reconstruct_path(parent1, 2)}"
    print("Test 1 (Trekantgraf / MST vs SPT): OK ->", dist1)

    # Test 2: Større graf med flere omveier og sykluser (6 noder)
    g2 = {
        0: [(1, 7), (2, 9), (5, 14)],
        1: [(0, 7), (2, 10), (3, 15)],
        2: [(0, 9), (1, 10), (3, 11), (5, 2)],
        3: [(1, 15), (2, 11), (4, 6)],
        4: [(3, 6), (5, 9)],
        5: [(0, 14), (2, 2), (4, 9)],
    }
    dist2, parent2 = dijkstra_via_prim(g2, start=0, num_nodes=6)
    expected2 = reference_dijkstra(g2, start=0, num_nodes=6)
    assert dist2 == expected2 == {0: 0, 1: 7, 2: 9, 3: 20, 4: 20, 5: 11}, f"Test 2 feilet: {dist2}"
    assert reconstruct_path(parent2, 4) == [0, 2, 5, 4], f"Feil sti i Test 2: {reconstruct_path(parent2, 4)}"
    print("Test 2 (Klassisk 6-noders graf):   OK ->", dist2, "| Sti til 4:", reconstruct_path(parent2, 4))

    # Test 3: Usammenhengende graf (noder 3 og 4 er isolert fra 0-1-2)
    g3 = {
        0: [(1, 4)],
        1: [(0, 4), (2, 3)],
        2: [(1, 3)],
        3: [(4, 1)],
        4: [(3, 1)],
    }
    dist3, parent3 = dijkstra_via_prim(g3, start=0, num_nodes=5)
    expected3 = reference_dijkstra(g3, start=0, num_nodes=5)
    assert dist3 == expected3 == {0: 0, 1: 4, 2: 7, 3: float("inf"), 4: float("inf")}, f"Test 3 feilet: {dist3}"
    assert parent3[3] is None and parent3[4] is None
    print("Test 3 (Usammenhengende graf):     OK ->", dist3)

    # Test 4: Kanter med vekt 0 og parallelle/suboptimale kanter
    g4 = {
        0: [(1, 0), (2, 5)],
        1: [(0, 0), (2, 0), (3, 3)],
        2: [(0, 5), (1, 0), (3, 1)],
        3: [(1, 3), (2, 1)],
    }
    dist4, parent4 = dijkstra_via_prim(g4, start=0, num_nodes=4)
    expected4 = reference_dijkstra(g4, start=0, num_nodes=4)
    assert dist4 == expected4 == {0: 0, 1: 0, 2: 0, 3: 1}, f"Test 4 feilet: {dist4}"
    assert reconstruct_path(parent4, 3) == [0, 1, 2, 3]
    print("Test 4 (Nullvekter og omveier):    OK ->", dist4)

    # Test 5: Kanttilfelle med kun én node
    g5 = {0: []}
    dist5, parent5 = dijkstra_via_prim(g5, start=0, num_nodes=1)
    expected5 = reference_dijkstra(g5, start=0, num_nodes=1)
    assert dist5 == expected5 == {0: 0}
    assert reconstruct_path(parent5, 0) == [0]
    print("Test 5 (Én enkelt node):           OK ->", dist5)

    # Test 6: Ulike startnoder på samme graf (start = 3 i g2)
    dist6, parent6 = dijkstra_via_prim(g2, start=3, num_nodes=6)
    expected6 = reference_dijkstra(g2, start=3, num_nodes=6)
    assert dist6 == expected6, f"Test 6 feilet: {dist6}"
    print("Test 6 (Alternativ startnode=3):   OK ->", dist6)

    print("\nAlle tester bestått!")


if __name__ == "__main__":
    main()
