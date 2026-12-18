"""DBSCAN density clustering implemented from scratch.

DBSCAN groups points that are packed closely together and marks
points in low-density regions as noise.  Unlike k-means it does
not need the number of clusters in advance and it can discover
clusters of arbitrary shape.
"""

import math
from collections import deque


def euclidean(a, b):
    """Return the Euclidean distance between two equal-length points."""
    return math.sqrt(sum((x - y) ** 2 for x, y in zip(a, b)))


def region_query(points, index, eps):
    """Return indices of every point within eps of points[index]."""
    return [i for i, p in enumerate(points) if euclidean(points[index], p) <= eps]


def dbscan(points, eps=1.5, min_samples=3):
    """Cluster points with DBSCAN.

    Returns a list of labels, one per point.  Label -1 means noise,
    non-negative labels identify clusters in discovery order.
    """
    labels = [None] * len(points)
    cluster_id = 0
    for index in range(len(points)):
        if labels[index] is not None:
            continue
        neighbours = region_query(points, index, eps)
        if len(neighbours) < min_samples:
            labels[index] = -1  # noise for now; may become border later
            continue
        labels[index] = cluster_id
        queue = deque(neighbours)
        queued = set(neighbours)
        while queue:
            current = queue.popleft()
            if labels[current] == -1:
                labels[current] = cluster_id  # border point
            if labels[current] is not None:
                continue
            labels[current] = cluster_id
            current_neighbours = region_query(points, current, eps)
            if len(current_neighbours) >= min_samples:
                for nb in current_neighbours:
                    if nb not in queued:
                        queue.append(nb)
                        queued.add(nb)
        cluster_id += 1
    return labels


def summarise(points, labels):
    """Build a per-cluster summary: size, centroid and spread."""
    summary = {}
    for point, label in zip(points, labels):
        summary.setdefault(label, []).append(point)
    report = {}
    for label, members in sorted(summary.items()):
        dims = len(members[0])
        centroid = tuple(sum(m[d] for m in members) / len(members) for d in range(dims))
        spread = sum(euclidean(m, centroid) for m in members) / len(members)
        report[label] = {"size": len(members), "centroid": centroid, "spread": spread}
    return report


def ascii_scatter(points, labels, width=44, height=14):
    """Render a tiny ASCII scatter plot using cluster label digits."""
    xs = [p[0] for p in points]
    ys = [p[1] for p in points]
    grid = [[" "] * width for _ in range(height)]
    for (x, y), label in zip(points, labels):
        col = int((x - min(xs)) / (max(xs) - min(xs) or 1) * (width - 1))
        row = int((y - min(ys)) / (max(ys) - min(ys) or 1) * (height - 1))
        grid[height - 1 - row][col] = "." if label == -1 else str(label % 10)
    return "\n".join("".join(row) for row in grid)


def demo_points():
    """Two dense blobs plus scattered noise, generated deterministically."""
    points = []
    for i in range(12):
        points.append((1.0 + (i % 4) * 0.4, 1.0 + (i // 4) * 0.4))
    for i in range(12):
        points.append((7.0 + (i % 4) * 0.4, 6.0 + (i // 4) * 0.4))
    points.extend([(4.5, 9.5), (9.5, 1.0), (0.2, 8.0)])
    return points


def main():
    points = demo_points()
    labels = dbscan(points, eps=0.9, min_samples=3)
    print("DBSCAN Density Clustering Lab")
    print("=" * 40)
    for label, info in summarise(points, labels).items():
        name = "noise" if label == -1 else f"cluster {label}"
        cx, cy = info["centroid"]
        print(f"{name:10s} size={info['size']:2d} centroid=({cx:.2f}, {cy:.2f}) "
              f"avg spread={info['spread']:.2f}")
    print("\nASCII map (. = noise):")
    print(ascii_scatter(points, labels))


if __name__ == "__main__":
    main()
