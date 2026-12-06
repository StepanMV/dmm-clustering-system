"""Convert pyclustering index groups to the legacy label ordering."""


def clusters_to_labels(clusters):
    labels = [0] * sum(len(cluster) for cluster in clusters)
    for cluster_index, cluster in enumerate(clusters):
        for index in cluster:
            labels[index] = cluster_index
    return labels
