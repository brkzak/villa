"""Witnesses for Topograph's component graph loss in the ink loss (training.topology_losses, ``topograph``).

The reference (github.com/AlexanderHBerger/Topograph, MIT, ``losses/topograph.py`` and ``losses/utils.py``, its
pure-Python path, ``use_c=False``) is copied below as written, minus its C extension and multiprocessing, so a change
that drifts from the paper's code fails here. It needs networkx, which the reference uses and villa does not; without
it those comparisons are skipped and the hand-made cases below still run.
"""

from __future__ import annotations

import numpy as np
import pytest
import torch
import torch.nn.functional as F
from scipy.ndimage import label

from vesuvius.ink_detection.training.topology_losses import (
    topograph_critical_regions,
    topograph_loss,
    topology_loss,
)

# --- the reference, as written (losses/utils.py and losses/topograph.py) ---


def _ref_new_compute_diffs(paired_img_batch):
    h_diff = paired_img_batch[:, :-1, :] - paired_img_batch[:, 1:, :]
    v_diff = paired_img_batch[:, :, :-1] - paired_img_batch[:, :, 1:]
    h_diff = h_diff != 0
    v_diff = v_diff != 0
    return h_diff, v_diff


def _ref_new_compute_diag_diffs(paired_img_batch, th=11):
    weight = torch.tensor([[1, -1], [-1, 1]], device=paired_img_batch.device).unsqueeze(0).unsqueeze(0)
    diag_connections = F.conv2d(paired_img_batch.unsqueeze(1).float(), weight.float()).squeeze(1)
    diagr = diag_connections > th
    diagl = diag_connections < -th
    special_case_r = torch.logical_or(diag_connections == 7, diag_connections == 4)
    special_case_l = torch.logical_or(diag_connections == -7, diag_connections == -4)
    return diagr, diagl, special_case_r, special_case_l


def _ref_fill_adj_matr(adj_matrix, h_edges, v_edges):
    adj_matrix[h_edges[0], h_edges[1]] = True
    adj_matrix[h_edges[1], h_edges[0]] = True
    adj_matrix[v_edges[0], v_edges[1]] = True
    adj_matrix[v_edges[1], v_edges[0]] = True
    np.fill_diagonal(adj_matrix, False)
    return adj_matrix


def _ref_reverse_pairing(pairing):
    return {0: (0, 0), 1: (1, 0), 2: (0, 1), 3: (1, 1)}.get(pairing, (-1, -1))


def _ref_label_regions(pred, gt):
    paired_img = pred + 2 * gt
    masked_imgs = np.eye(4)[paired_img].transpose(2, 0, 1).astype(np.int32)
    cc_result = map(label, masked_imgs)
    all_labels = np.zeros(pred.shape, dtype=np.int32)
    label_counter = 0
    gt_labels = []
    pred_labels = []
    for inters_class, (labeled_regions, num_nodes) in enumerate(cc_result):
        all_labels += labeled_regions + (masked_imgs[inters_class] * label_counter)
        label_counter += num_nodes
        pred_class, gt_class = _ref_reverse_pairing(inters_class)
        pred_labels.append(np.zeros((num_nodes)) + pred_class)
        gt_labels.append(np.zeros((num_nodes)) + gt_class)
    pred_labels = np.concatenate(pred_labels)
    gt_labels = np.concatenate(gt_labels)
    if all_labels.max() > 0:
        all_labels -= 1
    return all_labels, pred_labels, gt_labels


def _ref_rag(labelled_regions, h_diff, v_diff, diagr, diagl, special_diagr, special_diagl):
    max_label = labelled_regions.max()
    h_edges = np.stack([labelled_regions[1:, :][h_diff], labelled_regions[:-1, :][h_diff]])
    v_edges = np.stack([labelled_regions[:, 1:][v_diff], labelled_regions[:, :-1][v_diff]])
    adj = np.zeros((max_label + 1, max_label + 1), dtype=bool)
    special_adj = np.zeros((max_label + 1, max_label + 1), dtype=bool)
    adj = _ref_fill_adj_matr(adj, h_edges, v_edges)
    dr_edges = np.stack([labelled_regions[:-1, :-1][diagr], labelled_regions[1:, 1:][diagr]])
    dl_edges = np.stack([labelled_regions[:-1, 1:][diagl], labelled_regions[1:, :-1][diagl]])
    special_dr_edges = np.stack([labelled_regions[:-1, :-1][special_diagr], labelled_regions[1:, 1:][special_diagr]])
    special_dl_edges = np.stack([labelled_regions[:-1, 1:][special_diagl], labelled_regions[1:, :-1][special_diagl]])
    adj = _ref_fill_adj_matr(adj, dr_edges, dl_edges)
    special_adj = _ref_fill_adj_matr(special_adj, special_dr_edges, special_dl_edges)
    return np.stack(np.nonzero(adj)), np.stack(np.nonzero(special_adj))


def _ref_contract_graph(graph):
    from scipy.cluster.hierarchy import DisjointSet

    nx = pytest.importorskip("networkx")
    same_nodes = DisjointSet(graph.nodes)
    for node in graph.nodes:
        if graph.nodes[node]["predicted_classes"] == 0 and graph.nodes[node]["gt_classes"] == 0:
            continue
        cur_node_cluster = same_nodes[node]
        for neighbor in graph[node]:
            if neighbor < node or graph[node][neighbor].get("special", False):
                continue
            if (
                graph.nodes[neighbor]["predicted_classes"] == graph.nodes[node]["predicted_classes"]
                and graph.nodes[neighbor]["gt_classes"] == graph.nodes[node]["gt_classes"]
            ):
                nbr_cluster = same_nodes[neighbor]
                if nbr_cluster != cur_node_cluster:
                    same_nodes.merge(cur_node_cluster, nbr_cluster)
    for cluster in same_nodes.subsets():
        if len(cluster) == 1:
            continue
        first_node = cluster.pop()
        graph.nodes[first_node]["contracted_nodes"] = cluster
        for node in cluster:
            nx.contracted_nodes(graph, first_node, node, self_loops=False, copy=False)
    return graph


def _ref_identify_clusters(graph):
    from scipy.cluster.hierarchy import DisjointSet

    pred_cluster = DisjointSet(graph.nodes)
    gt_cluster = DisjointSet(graph.nodes)
    for node in graph.nodes:
        if graph.nodes[node]["predicted_classes"] == 0 and graph.nodes[node]["gt_classes"] == 0:
            continue
        cur_pred_cluster = pred_cluster[node]
        cur_gt_cluster = gt_cluster[node]
        for neighbor in graph[node]:
            if neighbor < node:
                continue
            if graph.nodes[neighbor]["predicted_classes"] == 1 and graph.nodes[node]["predicted_classes"] == 1:
                pred_nbr_cluster = pred_cluster[neighbor]
                if pred_nbr_cluster != cur_pred_cluster:
                    pred_cluster.merge(cur_pred_cluster, pred_nbr_cluster)
            if graph.nodes[neighbor]["gt_classes"] == 1 and graph.nodes[node]["gt_classes"] == 1:
                gt_nbr_cluster = gt_cluster[neighbor]
                if gt_nbr_cluster != cur_gt_cluster:
                    gt_cluster.merge(cur_gt_cluster, gt_nbr_cluster)
    for cluster in pred_cluster.subsets():
        node = cluster.pop()
        root = pred_cluster[node]
        graph.nodes[node]["pred_cluster"] = root
        for node in cluster:
            graph.nodes[node]["pred_cluster"] = root
    for cluster in gt_cluster.subsets():
        node = cluster.pop()
        root = gt_cluster[node]
        graph.nodes[node]["gt_cluster"] = root
        for node in cluster:
            graph.nodes[node]["gt_cluster"] = root
    return graph


def _ref_create_graph(argmax_pred, argmax_gt, h_diff, v_diff, diagr, diagl, special_diagr, special_diagl):
    nx = pytest.importorskip("networkx")
    labelled_regions, predicted_classes, gt_classes = _ref_label_regions(argmax_pred, argmax_gt)
    edge_index, special_edge_index = _ref_rag(
        labelled_regions, h_diff, v_diff, diagr, diagl, special_diagr, special_diagl
    )
    graph = nx.Graph()
    graph.add_edges_from(edge_index.T)
    graph.add_edges_from(special_edge_index.T, special=True)
    for node in graph.nodes:
        graph.nodes[node]["predicted_classes"] = predicted_classes[node]
        graph.nodes[node]["gt_classes"] = gt_classes[node]
    graph = _ref_contract_graph(graph)
    graph = _ref_identify_clusters(graph)
    return graph, labelled_regions


def _ref_get_critical_nodes(graph):
    critical_nodes = []
    cluster_lengths = []
    for node in graph.nodes:
        if graph.nodes[node]["predicted_classes"] == graph.nodes[node]["gt_classes"]:
            continue
        fg_nbr_clusters = set()
        correct_bg_nbrs_count = 0
        counter_class_str = "gt_cluster" if graph.nodes[node]["predicted_classes"] == 1 else "pred_cluster"
        for nbr in list(graph[node]):
            if graph[node][nbr].get("special", False):
                continue
            nbr_gt_class = graph.nodes[nbr]["gt_classes"]
            if nbr_gt_class == 0 and graph.nodes[nbr]["predicted_classes"] == 0:
                correct_bg_nbrs_count += 1
                if correct_bg_nbrs_count > 1:
                    break
            else:
                fg_nbr_clusters.add(graph.nodes[nbr][counter_class_str])
        if correct_bg_nbrs_count != 1 or len(fg_nbr_clusters) != 1:
            critical_nodes.append(node)
            if "contracted_nodes" in graph.nodes[node]:
                critical_nodes += graph.nodes[node]["contracted_nodes"]
                cluster_lengths.append(len(graph.nodes[node]["contracted_nodes"]) + 1)
            else:
                cluster_lengths.append(1)
    return critical_nodes, cluster_lengths


def _ref_create_relabel_masks(critical_node_list, cluster_lengths, all_labels):
    region_error_infos = []
    i = 0
    cluster_counter = -1
    while i < len(critical_node_list):
        cluster_counter += 1
        node_set = [critical_node_list[i]]
        i += 1
        remaining_nodes_in_cluster = cluster_lengths[cluster_counter] - 1
        while remaining_nodes_in_cluster > 0:
            node_set.append(critical_node_list[i])
            i += 1
            remaining_nodes_in_cluster -= 1
        region_error_infos.append(np.nonzero(np.isin(all_labels, node_set)))
    return region_error_infos


def _ref_topograph(input_logits_2class, target_onehot):
    """``TopographLoss(softmax=True, include_background=False, eight_connectivity=True, aggregation=MEAN,
    thres_distr=NONE, use_c=False)`` forward, two classes (papyrus, ink)."""
    target = target_onehot.float()
    input = F.softmax(input_logits_2class, dim=1)
    num_classes = input.shape[1]
    skip_index = 1
    argmax_preds = torch.argmax(input, dim=1)
    argmax_gts = torch.argmax(target, dim=1)
    calls = []
    for class_index in range(skip_index, num_classes):
        bin_preds = torch.zeros_like(argmax_preds)
        bin_gts = torch.zeros_like(argmax_gts)
        bin_preds[argmax_preds == class_index] = 1
        bin_gts[argmax_gts == class_index] = 1
        paired_imgs = bin_preds + 2 * bin_gts
        diag_val_1, diag_val_2 = (-4, 16)
        paired_imgs[paired_imgs == 0] = diag_val_1
        paired_imgs[paired_imgs == 3] = diag_val_2
        h_diff, v_diff = _ref_new_compute_diffs(paired_imgs)
        diagr, diagl, sr, sl = _ref_new_compute_diag_diffs(paired_imgs, th=7)
        for i in range(input.shape[0]):
            calls.append((bin_preds[i].numpy(), bin_gts[i].numpy(), h_diff[i].numpy(), v_diff[i].numpy(),
                          diagr[i].numpy(), diagl[i].numpy(), sr[i].numpy(), sl[i].numpy(), i))
    g_loss = torch.tensor(0.0)
    regions = {}
    for args in calls:
        graph, labelled = _ref_create_graph(*args[:8])
        critical, lengths = _ref_get_critical_nodes(graph)
        infos = _ref_create_relabel_masks(critical, lengths, labelled)
        regions[args[8]] = infos
        for region_indices in infos:
            class_indices = argmax_preds[args[8], region_indices[0], region_indices[1]]
            nominator = input[args[8], class_indices, region_indices[0], region_indices[1]]
            g_loss = g_loss + nominator.mean()
    return g_loss / (input.shape[0] * (num_classes - skip_index)), regions


def _region_sets(critical: np.ndarray) -> set[frozenset]:
    """The critical regions of :func:`topograph_critical_regions` as sets of flat pixel indices."""
    return {frozenset(np.flatnonzero(critical == k).tolist()) for k in range(int(critical.max()) + 1)}


def _random_tile(rng: np.random.Generator, size: int = 24) -> tuple[np.ndarray, np.ndarray]:
    """A label of thick random strokes and a noisy prediction of it: many regions of all four classes."""
    label_map = np.zeros((size, size), dtype=bool)
    for _ in range(rng.integers(1, 4)):
        r, c = rng.integers(0, size, 2)
        label_map[max(r - 1, 0): r + 2, :] |= rng.random() < 0.5
        label_map[:, max(c - 1, 0): c + 2] |= rng.random() < 0.5
    flips = rng.random((size, size)) < rng.uniform(0.05, 0.3)
    return label_map ^ flips, label_map


# --- agreement with the reference ---


@pytest.mark.parametrize("seed", range(40))
def test_critical_regions_match_the_reference(seed):
    """The critical regions, pixel for pixel, are the reference's on random noisy tiles (all four classes, corners,
    special edges, contracted nodes): the graph rules are subtle, and a drift would train a different loss."""
    pytest.importorskip("networkx")
    rng = np.random.default_rng(seed)
    pred, label_map = _random_tile(rng)
    logits = torch.from_numpy(np.where(pred, 2.0, -2.0)).float()[None, None]
    two_class = torch.cat([torch.zeros_like(logits), logits], dim=1)
    onehot = torch.from_numpy(np.stack([~label_map, label_map]).astype(np.float32))[None]
    _, ref_regions = _ref_topograph(two_class, onehot)
    ref = {frozenset(np.ravel_multi_index(r, pred.shape).tolist()) for r in ref_regions[0]}
    ours = topograph_critical_regions(pred, label_map)
    assert (_region_sets(ours) if ours.max() >= 0 else set()) == ref


@pytest.mark.parametrize("seed", range(10))
def test_value_and_gradient_match_the_reference(seed):
    """The value and the gradient on the logits are the reference's (sigmoid of one logit = softmax of two)."""
    pytest.importorskip("networkx")
    rng = np.random.default_rng(100 + seed)
    pred, label_map = _random_tile(rng)
    raw = torch.from_numpy(rng.normal(0, 0.5, pred.shape) + np.where(pred, 1.0, -1.0)).float()[None, None]
    ours_logits = raw.clone().requires_grad_(True)
    ref_logits = raw.clone().requires_grad_(True)
    target = torch.from_numpy(label_map.astype(np.float32))[None, None]
    ours = topograph_loss(ours_logits, target)
    ref, _ = _ref_topograph(torch.cat([torch.zeros_like(ref_logits), ref_logits], dim=1),
                            torch.cat([1 - target, target], dim=1))
    ours.backward()
    ref.backward()
    assert torch.allclose(ours, ref, atol=1e-6)
    assert torch.allclose(ours_logits.grad, ref_logits.grad, atol=1e-7)


# --- hand-made cases (no networkx needed) ---


def _stroke() -> np.ndarray:
    """A 3-pixel-wide horizontal stroke across a 9 x 15 tile."""
    label_map = np.zeros((9, 15), dtype=bool)
    label_map[3:6, :] = True
    return label_map


def test_a_correct_prediction_has_no_critical_region():
    """Prediction = label: nothing is wrong, the term is 0."""
    label_map = _stroke()
    assert (topograph_critical_regions(label_map, label_map) == -1).all()


def test_a_bump_on_the_edge_is_not_critical_but_a_stray_blob_is():
    """A wrong pixel on a stroke's edge leaves the topology as it is (one ink and one papyrus neighbour); the same
    pixel apart from the stroke is a new component and is critical. This is what the term adds to BCE and Dice."""
    label_map = _stroke()
    bump = label_map.copy()
    bump[2, 7] = True
    assert (topograph_critical_regions(bump, label_map) == -1).all()
    blob = label_map.copy()
    blob[0, 7] = True
    critical = topograph_critical_regions(blob, label_map)
    assert critical[0, 7] == 0 and (critical >= 0).sum() == 1


def test_a_gap_that_breaks_the_stroke_is_critical_but_a_notch_is_not():
    """Missed ink across the whole stroke splits it in two (critical); missed ink on its edge does not."""
    label_map = _stroke()
    gap = label_map.copy()
    gap[3:6, 7] = False
    critical = topograph_critical_regions(gap, label_map)
    assert set(np.argwhere(critical >= 0)[:, 0]) == {3, 4, 5} and (critical[3:6, 7] == 0).all()
    notch = label_map.copy()
    notch[3, 7] = False
    assert (topograph_critical_regions(notch, label_map) == -1).all()


def test_a_bridge_between_two_strokes_is_critical():
    """False ink that joins two strokes of the label merges two components (critical)."""
    label_map = np.zeros((11, 15), dtype=bool)
    label_map[1:4, :] = True
    label_map[7:10, :] = True
    bridge = label_map.copy()
    bridge[4:7, 7] = True
    critical = topograph_critical_regions(bridge, label_map)
    assert (critical[4:7, 7] == 0).all() and (critical >= 0).sum() == 3


def test_ignored_pixels_are_never_wrong():
    """A blob in an unsupervised area adds nothing (the label there is the prediction)."""
    label_map = _stroke()
    logits = torch.from_numpy(np.where(label_map, 3.0, -3.0)).float()
    logits[0, 7] = 3.0  # a stray blob
    target = torch.from_numpy(label_map.astype(np.float32))[None, None]
    mask = torch.ones_like(target, dtype=torch.bool)
    assert topograph_loss(logits[None, None], target, mask) > 0
    mask[0, 0, 0, 7] = False
    assert topograph_loss(logits[None, None], target, mask) == 0


def test_missed_ink_below_the_cut_gets_a_gradient():
    """Unlike cbDice, a pixel of a critical gap at probability below 0.5 is pushed towards ink."""
    label_map = _stroke()
    logits = torch.from_numpy(np.where(label_map, 3.0, -3.0)).float()
    logits[3:6, 7] = -1.0
    logits = logits[None, None].requires_grad_(True)
    loss = topograph_loss(logits, torch.from_numpy(label_map.astype(np.float32))[None, None])
    loss.backward()
    assert (logits.grad[0, 0, 3:6, 7] < 0).all()  # lowering the loss raises the logit
    assert logits.grad[0, 0, 0, 0] == 0  # outside every critical region


def test_the_value_is_the_mean_wrong_probability_per_region_summed():
    """Eq. 3 with mean aggregation: a stray blob at p = sigmoid(1) on its own gives that probability."""
    label_map = _stroke()
    logits = torch.from_numpy(np.where(label_map, 5.0, -5.0)).float()
    logits[0, 6:8] = 1.0
    value = topograph_loss(logits[None, None], torch.from_numpy(label_map.astype(np.float32))[None, None])
    assert torch.isclose(value, torch.sigmoid(torch.tensor(1.0)))


def test_topograph_is_named_and_refuses_3d():
    """``topology_loss("topograph", ...)`` runs the term; a 3D map is refused (the paper's graph is 2D)."""
    label_map = _stroke()
    logits = torch.from_numpy(np.where(label_map, 3.0, -3.0)).float()[None, None]
    target = torch.from_numpy(label_map.astype(np.float32))[None, None]
    assert topology_loss("topograph", logits, target) == 0
    with pytest.raises(ValueError, match="2D only"):
        topograph_loss(logits[:, :, None], target[:, :, None])
