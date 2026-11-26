
# Ford-Fulkerson Algorithm using DFS

def dfs(residual, source, sink, visited, path):
    visited.add(source)

    if source == sink:
        return True

    for v in range(len(residual)):
        if v not in visited and residual[source][v] > 0:
            path.append((source, v))

            if dfs(residual, v, sink, visited, path):
                return True

            path.pop()

    return False


def ford_fulkerson(graph, source, sink):
    n = len(graph)

    # Create residual graph
    residual = [row[:] for row in graph]

    max_flow = 0
    path_number = 1

    while True:
        visited = set()
        path = []

        # Find an augmenting path using DFS
        if not dfs(residual, source, sink, visited, path):
            break

        # Find minimum residual capacity
        path_flow = min(
            residual[u][v] for u, v in path
        )

        # Update residual capacities
        for u, v in path:
            residual[u][v] -= path_flow
            residual[v][u] += path_flow

        max_flow += path_flow

        print("Augmenting Path", path_number, ":", end=" ")

        for u, v in path:
            print(nodes[u], end=" ")

        print(nodes[sink])
        print("Flow =", path_flow)
        print()

        path_number += 1

    return max_flow


# Vertices
nodes = ['S', 'A', 'B', 'C', 'D', 't']

# Capacity matrix
graph = [
    # S  A  B  C  D  t
    [ 0, 16, 13, 0, 0, 0],  # S
    [ 0,  0, 10, 12, 0, 0], # A
    [ 0,  4,  0, 0, 14, 0], # B
    [ 0,  0,  0, 0, 9, 20], # C
    [ 0,  0,  0, 7, 0, 4],  # D
    [ 0,  0,  0, 0, 0, 0]   # t
]

source = 0
sink = 5

result = ford_fulkerson(graph, source, sink)

print("Maximum Flow =", result)
