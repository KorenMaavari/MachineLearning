"""HW1 3D scatter plotting helper (no model predictions)."""

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns


def plot3d(df, colX, colY, colZ, title, hue=None, s=2):
    """Plot four views of a 3D scatterplot, optionally colored by a categorical column."""
    fig = plt.figure(figsize=(20, 4.5))
    axes = [fig.add_subplot(1, 4, i + 1, projection="3d") for i in range(4)]

    if hue is None:
        groups = [(None, df)]
        colors = sns.color_palette("hls", 1)
    else:
        classes = list(df[hue].dropna().unique())
        groups = [(value, df.loc[df[hue] == value]) for value in classes]
        colors = sns.color_palette("hls", len(groups))

    for i, ax in enumerate(axes):
        for (value, subset), color in zip(groups, colors):
            ax.scatter3D(
                subset[colX], subset[colY], subset[colZ],
                color=color, s=s, alpha=0.75,
                label=(f"{hue} = {value}" if hue is not None else None),
            )

        if i in (1, 3):
            ax.set_xlabel(colX, labelpad=20)
            ax.set_ylabel(colY, labelpad=20)
        else:
            ax.xaxis.set_ticklabels([])
            ax.yaxis.set_ticklabels([])

        ax.view_init(elev=5, azim=45 * i + 15)

    axes[1].set_zlabel(colZ, labelpad=8)
    if hue is not None:
        axes[0].legend(loc="best", fontsize=8)

    fig.suptitle(title)
    plt.subplots_adjust(wspace=0.1, top=0.88)
    plt.show()
    return fig
