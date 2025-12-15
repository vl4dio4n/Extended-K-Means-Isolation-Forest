import numpy as np
import matplotlib.pyplot as plt

from pyod.models.iforest import IForest
from sklearn.preprocessing import StandardScaler
from models.generalized_isolation_forest import GIF
from models.extended_isolation_forest import EIF, PathFactor
from models.kmeans_isolation_forest import KMeansIF
from models.extended_kmeans_isolation_forest import ExtendedKMeansIF
from utils.cfactor import c_factor


class Visualizer:
    @staticmethod
    def get_forest_depths(model, X_subset):
        if isinstance(model, GIF) or isinstance(model, KMeansIF):
            if not hasattr(model, "trees_"):
                return None
            n_trees = len(model.trees_)
            mat = np.zeros((X_subset.shape[0], n_trees))
            for t_idx, tree in enumerate(model.trees_):
                for i in range(X_subset.shape[0]):
                    if isinstance(model, KMeansIF):
                        mat[i, t_idx] = tree.get_path_score(X_subset[i])
                    else:
                        mat[i, t_idx] = tree.path_length(X_subset[i])
            return mat
        elif isinstance(model, ExtendedKMeansIF):
            if not hasattr(model, "trees_"):
                return None
            n_trees = len(model.trees_)
            mat = np.zeros((X_subset.shape[0], n_trees))
            for t_idx, tree in enumerate(model.trees_):
                for i in range(X_subset.shape[0]):
                    mat[i, t_idx] = tree.get_path_score(X_subset[i])
            return mat
        elif isinstance(model, EIF):
            if not hasattr(model, "Trees"):
                return None
            n_trees = len(model.Trees)
            mat = np.zeros((X_subset.shape[0], n_trees))
            for t_idx, tree in enumerate(model.Trees):
                for i in range(X_subset.shape[0]):
                    mat[i, t_idx] = PathFactor(X_subset[i], tree).path
            return mat
        elif isinstance(model, IForest):
            if not hasattr(model, "detector_"):
                return None
            estimators = model.detector_.estimators_
            n_trees = len(estimators)
            mat = np.zeros((X_subset.shape[0], n_trees))
            for t_idx, tree_est in enumerate(estimators):
                leaves = tree_est.apply(X_subset)
                node_depth = tree_est.tree_.compute_node_depths()
                node_samples = tree_est.tree_.n_node_samples
                for i in range(X_subset.shape[0]):
                    leaf_id = leaves[i]
                    mat[i, t_idx] = node_depth[leaf_id] + c_factor(
                        node_samples[leaf_id]
                    )
            return mat
        return None

    @staticmethod
    def get_single_tree_path(model, tree, x):
        path = []
        if isinstance(model, GIF):
            node = tree.root
            while node:
                path.append(node)
                if node.is_leaf:
                    break
                if np.dot(x, node.normal) <= node.threshold:
                    node = node.left
                else:
                    node = node.right
        elif isinstance(model, KMeansIF):
            node = tree.root
            while node:
                path.append(node)
                if node.is_leaf:
                    break
                val = x[node.features]
                dists = np.linalg.norm(node.centers - val, axis=1)
                idx = np.argmin(dists)
                node = node.children[idx]
        elif isinstance(model, ExtendedKMeansIF):
            node = tree.root
            while node:
                path.append(node)
                if node.is_leaf:
                    break
                x_sub = np.dot(x, node.projection_matrix)
                dists = np.linalg.norm(node.centers - x_sub, axis=1)
                idx = np.argmin(dists)
                node = node.children[idx]
        elif isinstance(model, EIF):
            node = tree.root
            while node:
                path.append(node)
                if node.ntype == "exNode":
                    break
                if np.dot(x - node.p, node.n) < 0:
                    node = node.left
                else:
                    node = node.right
        elif isinstance(model, IForest):
            node_id = 0
            while node_id != -1:
                path.append(node_id)
                if tree.children_left[node_id] == -1:
                    break
                if x[tree.feature[node_id]] <= tree.threshold[node_id]:
                    node_id = tree.children_left[node_id]
                else:
                    node_id = tree.children_right[node_id]
        return path

    @staticmethod
    def draw_tree_structure(
        model, model_name, ax, path_in=None, path_out=None, max_depth=4
    ):
        tree_struct = None
        if isinstance(model, GIF):
            tree_struct = ("GIF", model.trees_[0].root)
        elif isinstance(model, KMeansIF):
            tree_struct = ("KMEANS", model.trees_[0].root)
        elif isinstance(model, ExtendedKMeansIF):
            tree_struct = ("KMEANS", model.trees_[0].root)  # Reuse N-ary logic
        elif isinstance(model, EIF):
            tree_struct = ("EIF", model.Trees[0].root)
        elif isinstance(model, IForest):
            tree_struct = ("SKLEARN", model.detector_.estimators_[0].tree_)
        else:
            return

        nodes = []
        segments = []

        def is_in_path(obj, plist):
            if plist is None:
                return False
            if isinstance(obj, (int, np.integer)):
                return obj in plist
            return any(obj is p for p in plist)

        def get_edge_color(node, child):
            i = is_in_path(node, path_in) and is_in_path(child, path_in)
            o = is_in_path(node, path_out) and is_in_path(child, path_out)
            if i and o:
                return "purple"
            if i:
                return "blue"
            if o:
                return "red"
            return "lightgray"

        def traverse(node, x, y, depth, width):
            if depth > max_depth or node is None:
                return

            is_leaf = False
            if hasattr(node, "is_leaf"):
                is_leaf = node.is_leaf
            elif hasattr(node, "ntype"):
                is_leaf = node.ntype == "exNode"

            col = "lightgray"
            if is_in_path(node, path_in):
                col = "blue"
            if is_in_path(node, path_out):
                col = "red"
            nodes.append((x, y, is_leaf, col))

            if not is_leaf and depth < max_depth:
                child_y = y - 1
                children = []
                if hasattr(node, "children"):
                    children = node.children
                elif hasattr(node, "left"):
                    children = [node.left, node.right]

                num_children = len(children)
                if num_children > 0:
                    step = width / num_children
                    start_x = x - width / 2 + step / 2
                    for i, child in enumerate(children):
                        child_x = start_x + i * step
                        ec = get_edge_color(node, child)
                        segments.append(((x, y), (child_x, child_y), ec))
                        traverse(child, child_x, child_y, depth + 1, step)

        def traverse_sklearn(tree, nid, x, y, depth, width):
            if depth > max_depth:
                return
            is_leaf = tree.children_left[nid] == -1
            col = "lightgray"
            if is_in_path(nid, path_in):
                col = "blue"
            if is_in_path(nid, path_out):
                col = "red"
            nodes.append((x, y, is_leaf, col))

            if not is_leaf and depth < max_depth:
                child_y = y - 1
                l_id = tree.children_left[nid]
                r_id = tree.children_right[nid]

                ec_l = get_edge_color(nid, l_id)
                segments.append(((x, y), (x - width / 2, child_y), ec_l))
                traverse_sklearn(
                    tree, l_id, x - width / 2, child_y, depth + 1, width / 2
                )

                ec_r = get_edge_color(nid, r_id)
                segments.append(((x, y), (x + width / 2, child_y), ec_r))
                traverse_sklearn(
                    tree, r_id, x + width / 2, child_y, depth + 1, width / 2
                )

        code, root = tree_struct
        if code == "SKLEARN":
            traverse_sklearn(root, 0, 0, 0, 0, 100)
        else:
            traverse(root, 0, 0, 0, 100)

        for p1, p2, col in segments:
            lw = 2 if col in ["red", "blue", "purple"] else 1
            ax.plot([p1[0], p2[0]], [p1[1], p2[1]], color=col, linewidth=lw, zorder=1)
        for x, y, is_leaf, col in nodes:
            s = 20 if is_leaf else 60
            ax.scatter(
                x,
                y,
                c=col,
                s=s,
                zorder=2,
                edgecolors="k" if col == "lightgray" else "none",
            )

        ax.set_xticks([])
        ax.set_yticks([])
        for s in ax.spines.values():
            s.set_visible(False)

    @staticmethod
    def draw_partitions(ax, model, tree, path_nodes, X_data, point, point_color, title):
        if isinstance(model, ExtendedKMeansIF):
            ax.text(
                0.5,
                0.5,
                "Partitions unavailable\n(Random Projection)",
                ha="center",
                va="center",
            )
            ax.set_xticks([])
            ax.set_yticks([])
            return

        ax.scatter(X_data[:, 0], X_data[:, 1], c="lightgray", s=5, alpha=0.5)
        ax.scatter(
            point[0],
            point[1],
            c=point_color,
            s=50,
            edgecolors="k",
            zorder=10,
            marker="*",
        )

        x_min, x_max = X_data[:, 0].min() - 1, X_data[:, 0].max() + 1
        y_min, y_max = X_data[:, 1].min() - 1, X_data[:, 1].max() + 1
        ax.set_xlim(x_min, x_max)
        ax.set_ylim(y_min, y_max)

        def get_intersection(S, E, n, C):
            num = C - np.dot(n, S)
            denom = np.dot(n, E - S)
            if abs(denom) < 1e-9:
                return None
            t = num / denom
            if 0 <= t <= 1:
                return S + t * (E - S)
            return None

        def clip_poly(poly, n, C, keep_left):
            new_poly = []
            if not poly:
                return []
            S = poly[-1]
            for E in poly:
                s_in = (
                    (np.dot(n, S) <= C + 1e-9)
                    if keep_left
                    else (np.dot(n, S) >= C - 1e-9)
                )
                e_in = (
                    (np.dot(n, E) <= C + 1e-9)
                    if keep_left
                    else (np.dot(n, E) >= C - 1e-9)
                )
                if e_in:
                    if not s_in:
                        inter = get_intersection(S, E, n, C)
                        if inter is not None:
                            new_poly.append(inter)
                    new_poly.append(E)
                elif s_in:
                    inter = get_intersection(S, E, n, C)
                    if inter is not None:
                        new_poly.append(inter)
                S = E
            return new_poly

        poly = [
            np.array([x_min, y_min]),
            np.array([x_max, y_min]),
            np.array([x_max, y_max]),
            np.array([x_min, y_max]),
        ]

        def draw_split(n, C):
            intersections = []
            for j in range(len(poly)):
                p1, p2 = poly[j], poly[(j + 1) % len(poly)]
                inter = get_intersection(p1, p2, n, C)
                if inter is not None:
                    if not any(
                        np.allclose(inter, existing) for existing in intersections
                    ):
                        intersections.append(inter)
            if len(intersections) >= 2:
                p0, p1 = intersections[0], intersections[1]
                ax.plot([p0[0], p1[0]], [p0[1], p1[1]], c="k", lw=1)

        for i, node in enumerate(path_nodes):
            is_leaf = False
            if isinstance(model, IForest):
                if tree.children_left[node] == -1:
                    is_leaf = True
            elif isinstance(model, KMeansIF):
                is_leaf = node.is_leaf
            elif hasattr(node, "is_leaf"):
                is_leaf = node.is_leaf
            elif hasattr(node, "ntype"):
                is_leaf = node.ntype == "exNode"
            if is_leaf:
                break

            if isinstance(model, IForest):
                f = tree.feature[node]
                t = tree.threshold[node]
                n = np.array([1, 0]) if f == 0 else np.array([0, 1])
                C = t
                next_id = path_nodes[i + 1]
                keep_left = next_id == tree.children_left[node]
                draw_split(n, C)
                poly = clip_poly(poly, n, C, keep_left)

            elif isinstance(model, KMeansIF):
                feats = node.features
                centers = node.centers

                next_node = path_nodes[i + 1]
                child_idx = -1
                for c_i, child in enumerate(node.children):
                    if child is next_node:
                        child_idx = c_i
                        break

                if len(feats) == 1:
                    q = feats[0]
                    sorted_idx = np.argsort(centers.flatten())
                    sorted_centers = centers.flatten()[sorted_idx]
                    boundaries = (sorted_centers[:-1] + sorted_centers[1:]) / 2.0
                    n = np.array([1, 0]) if q == 0 else np.array([0, 1])

                    for b in boundaries:
                        draw_split(n, b)

                    my_center = centers.flatten()[child_idx]
                    lowers = boundaries[boundaries < my_center]
                    uppers = boundaries[boundaries > my_center]

                    if len(lowers) > 0:
                        poly = clip_poly(poly, n, lowers[-1], keep_left=False)
                    if len(uppers) > 0:
                        poly = clip_poly(poly, n, uppers[0], keep_left=True)

                elif len(feats) == 2:
                    my_center_sub = centers[child_idx]
                    for other_idx in range(len(centers)):
                        if other_idx == child_idx:
                            continue
                        other_center_sub = centers[other_idx]
                        n_sub = other_center_sub - my_center_sub
                        mid_sub = (my_center_sub + other_center_sub) / 2.0
                        C = np.dot(n_sub, mid_sub)
                        n_vis = np.zeros(2)
                        n_vis[feats[0]] = n_sub[0]
                        n_vis[feats[1]] = n_sub[1]
                        draw_split(n_vis, C)
                        poly = clip_poly(poly, n_vis, C, keep_left=True)

            else:
                n, C = None, None
                if isinstance(model, GIF):
                    n, C = node.normal, node.threshold
                else:
                    n, C = node.n, np.dot(node.n, node.p)
                draw_split(n, C)
                val = np.dot(n, point)
                keep_left = val <= C
                poly = clip_poly(poly, n, C, keep_left)

            if not poly:
                break

        ax.set_xticks([])
        ax.set_yticks([])

    @staticmethod
    def plot_forest_radial_view(model, model_name, ax, X_inliers, X_outliers):
        depths_in = Visualizer.get_forest_depths(model, X_inliers)
        depths_out = Visualizer.get_forest_depths(model, X_outliers)
        if depths_in is None:
            return

        n_trees = depths_in.shape[1]
        theta = np.linspace(0, 2 * np.pi, n_trees, endpoint=False)
        for i in range(depths_out.shape[0]):
            ax.scatter(theta, depths_out[i, :], c="tab:red", s=10, alpha=0.6)
        for i in range(depths_in.shape[0]):
            ax.scatter(theta, depths_in[i, :], c="tab:blue", s=10, alpha=0.4)

        ax.set_xticklabels([])
        ax.set_yticklabels([])
        ax.grid(True, alpha=0.2)

        if isinstance(model, (KMeansIF, ExtendedKMeansIF)):
            ax.set_ylim(0, 1.0)
        else:
            ax.set_ylim(0, 18)

    @staticmethod
    def visualize_detailed_grid(
        models_factories,
        X_data,
        dataset_name,
        tree_depth=5,
        top_k=20,
        filepath="iforest.jpg",
    ):
        n_models = len(models_factories)
        fig = plt.figure(figsize=(24, 4 * n_models))
        print(f"Detailed Analysis: {dataset_name}...")
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X_data)

        for i, (model_name, factory) in enumerate(models_factories.items()):
            clf = factory()
            clf.fit(X_scaled)
            scores = clf.decision_function(X_scaled)

            idx_out = np.argsort(scores)[-1]
            idx_in = np.argsort(scores)[0]

            tree_obj = None
            if isinstance(clf, GIF):
                tree_obj = clf.trees_[0]
            elif isinstance(clf, (KMeansIF, ExtendedKMeansIF)):
                tree_obj = clf.trees_[0]
            elif isinstance(clf, EIF):
                tree_obj = clf.Trees[0]
            elif isinstance(clf, IForest):
                tree_obj = clf.detector_.estimators_[0].tree_

            path_in = Visualizer.get_single_tree_path(clf, tree_obj, X_scaled[idx_in])
            path_out = Visualizer.get_single_tree_path(clf, tree_obj, X_scaled[idx_out])

            ax1 = fig.add_subplot(n_models, 4, i * 4 + 1)
            Visualizer.draw_tree_structure(
                clf, model_name, ax1, path_in, path_out, max_depth=tree_depth
            )
            ax1.set_ylabel(model_name, fontsize=16, labelpad=20)

            ax2 = fig.add_subplot(n_models, 4, i * 4 + 2, projection="polar")
            X_out = X_scaled[np.argsort(scores)[-top_k:]]
            X_in = X_scaled[np.argsort(scores)[:top_k]]
            Visualizer.plot_forest_radial_view(clf, model_name, ax2, X_in, X_out)

            ax3 = fig.add_subplot(n_models, 4, i * 4 + 3)
            Visualizer.draw_partitions(
                ax3, clf, tree_obj, path_in, X_scaled, X_scaled[idx_in], "blue", ""
            )

            ax4 = fig.add_subplot(n_models, 4, i * 4 + 4)
            Visualizer.draw_partitions(
                ax4, clf, tree_obj, path_out, X_scaled, X_scaled[idx_out], "red", ""
            )

            if i == 0:
                ax1.set_title("Tree Structure", fontsize=14)
                ax2.set_title("Radial View", fontsize=14)
                ax3.set_title("Inlier Path Partitions", fontsize=14)
                ax4.set_title("Outlier Path Partitions", fontsize=14)

        plt.suptitle(f"Deep Dive: {dataset_name}", fontsize=16, y=0.98)
        plt.tight_layout(rect=[0, 0.03, 1, 0.95])
        plt.savefig(filepath)
        plt.show()
