import numpy as np
import torch
import matplotlib.pyplot as plt
from cst.constant import *

def print_images(data, n):
    """
    Displays `n` randomly chosen images from `data` (a torchvision-style
    dataset), each with its label. Images are laid out in rows of at most
    5, with the remainder wrapped onto the following rows.
    """
    idx = np.random.choice(len(data), size=n, replace=False)

    n_cols = min(n, MAX_COLS)
    n_rows = -(-n // MAX_COLS)

    fig, axes = plt.subplots(n_rows, n_cols, figsize=(2 * n_cols, 2 * n_rows))
    axes = np.atleast_1d(axes).flatten()

    for ax, i in zip(axes, idx):
        image, label = data[i]

        if isinstance(image, torch.Tensor):
            image = image.permute(1, 2, 0).numpy()
            image = (image - image.min()) / (image.max() - image.min() + 1e-8)

        ax.imshow(image)
        ax.set_title(str(label))
        ax.axis("off")

    for ax in axes[n:]:
        ax.axis("off")

    plt.tight_layout()
    plt.show()