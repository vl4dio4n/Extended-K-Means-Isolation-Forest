import numpy as np
import matplotlib.pyplot as plt

from sklearn.preprocessing import StandardScaler


def heatmap_generator(
    models_dict, datasets_dict, resolution=50, filepath="heatmap.jpg"
):
    n_datasets = len(datasets_dict)
    n_models = len(models_dict)

    fig, axes = plt.subplots(
        n_datasets, n_models, figsize=(5 * n_models, 4 * n_datasets)
    )
    plt.subplots_adjust(hspace=0.3, wspace=0.1)

    if n_datasets == 1 and n_models == 1:
        axes = np.array([[axes]])
    elif n_datasets == 1:
        axes = axes.reshape(1, -1)
    elif n_models == 1:
        axes = axes.reshape(-1, 1)

    print(f"Starting comparison of {n_models} models on {n_datasets} datasets...")

    for i, (ds_name, X_raw) in enumerate(datasets_dict.items()):
        scaler = StandardScaler()
        X = scaler.fit_transform(X_raw)

        x_min, x_max = X[:, 0].min() - 0.5, X[:, 0].max() + 0.5
        y_min, y_max = X[:, 1].min() - 0.5, X[:, 1].max() + 0.5

        xx, yy = np.meshgrid(
            np.linspace(x_min, x_max, resolution), np.linspace(y_min, y_max, resolution)
        )

        mesh_data = np.c_[xx.ravel(), yy.ravel()]

        last_contour = None

        for j, (model_name, model_class) in enumerate(models_dict.items()):
            ax = axes[i, j]

            clf = model_class()
            clf.fit(X)

            Z = clf.decision_function(mesh_data)
            Z = Z.reshape(xx.shape)

            last_contour = ax.contourf(xx, yy, Z, cmap="YlOrRd", levels=20, alpha=0.9)

            ax.scatter(X[:, 0], X[:, 1], c="black", s=5, alpha=0.6, edgecolors="none")

            if i == 0:
                ax.set_title(model_name, fontsize=14)
            if j == 0:
                ax.set_ylabel(ds_name, fontsize=12)

            ax.set_xticks([])
            ax.set_yticks([])
            ax.set_xlim(x_min, x_max)
            ax.set_ylim(y_min, y_max)

        if last_contour:
            cbar = fig.colorbar(last_contour, ax=axes[i, -1], fraction=0.046, pad=0.04)
            cbar.ax.tick_params(labelsize=8)

    print("Plot generation complete.")
    plt.tight_layout()
    plt.savefig(filepath)
    plt.show()
