#!/usr/bin/env python3
"""
Deep UMAP Visualization: Multi-dimensional projections of book embeddings.

1. Stress/trustworthiness analysis: how much structure is preserved at 1D–10D?
2. 3D UMAP with four panel views (XY, XZ, YZ, angled perspective)
3. RGB color encoding of dimensions 3-5 onto a 2D scatter
4. Paired-axis grid (like a SPLOM) for dims 1-4
"""

import json
import os
import pickle
import warnings
from pathlib import Path

import numpy as np
from scipy.spatial.distance import pdist, squareform
from sklearn.metrics.pairwise import cosine_distances
from sklearn.preprocessing import normalize
from sklearn.manifold import trustworthiness

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.cm as cm
from mpl_toolkits.mplot3d import Axes3D

import umap

warnings.filterwarnings('ignore')

_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
OUTPUT_DIR = os.path.join(_SCRIPT_DIR, "output")
EMBED_PATH = os.path.join(OUTPUT_DIR, "embeddings.pkl")
RESULTS_PATH = os.path.join(OUTPUT_DIR, "results.json")


# ─── Lightweight Book stand-in ────────────────────────────────────────────────

class BookInfo:
    """Lightweight book record loaded from the embeddings cache."""
    def __init__(self, book_id, title, author, short_title, word_count):
        self.book_id = book_id
        self.title = title
        self.author = author
        self.short_title = short_title
        self.word_count = word_count


def load_books_and_embeddings():
    """Load pre-computed embeddings from pickle (fast, no re-parsing)."""
    with open(EMBED_PATH, 'rb') as f:
        cache = pickle.load(f)

    books = [BookInfo(*b) for b in cache['books']]
    fused = cache['fused_emb']
    dist_matrix = cache['dist_matrix']
    cluster_labels = cache['cluster_labels']
    best_order = cache.get('best_order', None)

    with open(RESULTS_PATH) as f:
        results = json.load(f)

    print(f"Loaded {len(books)} books, embedding dim={fused.shape[1]}")
    return books, fused, dist_matrix, results, cluster_labels, best_order


# ─── 1. Dimensionality stress analysis ───────────────────────────────────────

def dimensionality_analysis(fused, dist_matrix, books, max_dims=10):
    """
    For each target dimensionality (1D through max_dims), run UMAP and measure:
    - Trustworthiness: are the k nearest neighbors in the original space still
      neighbors in the reduced space? (1.0 = perfect)
    - Stress: normalized difference between original and projected distances
      (lower = better; like Kruskal's stress in MDS)
    - Spearman correlation between original and projected distance rankings
    """
    from scipy.stats import spearmanr

    n = len(books)
    k_neighbors = min(10, n - 2)

    # Original pairwise distances (condensed form)
    orig_condensed = squareform(dist_matrix)

    dims_to_test = list(range(1, min(max_dims + 1, n)))
    results = {
        'dims': dims_to_test,
        'trustworthiness': [],
        'stress': [],
        'spearman_r': [],
    }

    print(f"\nDimensionality analysis (1D to {max(dims_to_test)}D):")
    print(f"  {'Dims':>4s}  {'Trust':>8s}  {'Stress':>8s}  {'Spearman':>8s}")
    print(f"  {'─'*4}  {'─'*8}  {'─'*8}  {'─'*8}")

    for nd in dims_to_test:
        n_neighbors = min(15, n - 2)
        reducer = umap.UMAP(
            n_components=nd,
            n_neighbors=n_neighbors,
            min_dist=0.2,
            metric='cosine',
            random_state=42,
            spread=1.5,
        )
        projected = reducer.fit_transform(fused)

        # Trustworthiness
        trust = trustworthiness(fused, projected, n_neighbors=k_neighbors, metric='cosine')

        # Kruskal's stress
        proj_dists = pdist(projected, metric='euclidean')
        # Normalize both to [0, 1] range for comparable stress
        orig_norm = orig_condensed / (orig_condensed.max() + 1e-10)
        proj_norm = proj_dists / (proj_dists.max() + 1e-10)
        stress = np.sqrt(np.sum((orig_norm - proj_norm)**2) / np.sum(orig_norm**2))

        # Spearman rank correlation
        rho, _ = spearmanr(orig_condensed, proj_dists)

        results['trustworthiness'].append(trust)
        results['stress'].append(stress)
        results['spearman_r'].append(rho)

        print(f"  {nd:4d}  {trust:8.4f}  {stress:8.4f}  {rho:8.4f}")

    return results


def plot_dimensionality_analysis(dim_results, filename):
    """Plot stress, trustworthiness, and Spearman correlation vs. dimensions."""
    dims = dim_results['dims']

    fig, axes = plt.subplots(1, 3, figsize=(16, 5))

    # Trustworthiness
    ax = axes[0]
    ax.plot(dims, dim_results['trustworthiness'], 'o-', color='#2196F3', linewidth=2, markersize=6)
    ax.set_xlabel('UMAP Dimensions')
    ax.set_ylabel('Trustworthiness')
    ax.set_title('Neighborhood Preservation', fontweight='bold')
    ax.set_ylim(0.5, 1.02)
    ax.axhline(y=0.95, color='gray', linestyle='--', alpha=0.4, label='0.95 threshold')
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)
    # Annotate key points
    for d in [1, 2, 3, 5]:
        if d <= max(dims):
            idx = dims.index(d)
            ax.annotate(f'{dim_results["trustworthiness"][idx]:.3f}',
                       (d, dim_results['trustworthiness'][idx]),
                       textcoords="offset points", xytext=(0, 10), ha='center', fontsize=8)

    # Stress
    ax = axes[1]
    ax.plot(dims, dim_results['stress'], 's-', color='#F44336', linewidth=2, markersize=6)
    ax.set_xlabel('UMAP Dimensions')
    ax.set_ylabel("Kruskal's Stress")
    ax.set_title('Distance Distortion (lower = better)', fontweight='bold')
    ax.grid(True, alpha=0.3)
    for d in [1, 2, 3, 5]:
        if d <= max(dims):
            idx = dims.index(d)
            ax.annotate(f'{dim_results["stress"][idx]:.3f}',
                       (d, dim_results['stress'][idx]),
                       textcoords="offset points", xytext=(0, 10), ha='center', fontsize=8)

    # Spearman
    ax = axes[2]
    ax.plot(dims, dim_results['spearman_r'], 'D-', color='#4CAF50', linewidth=2, markersize=6)
    ax.set_xlabel('UMAP Dimensions')
    ax.set_ylabel('Spearman ρ')
    ax.set_title('Distance Rank Correlation', fontweight='bold')
    ax.set_ylim(0.3, 1.02)
    ax.grid(True, alpha=0.3)
    for d in [1, 2, 3, 5]:
        if d <= max(dims):
            idx = dims.index(d)
            ax.annotate(f'{dim_results["spearman_r"][idx]:.3f}',
                       (d, dim_results['spearman_r'][idx]),
                       textcoords="offset points", xytext=(0, 10), ha='center', fontsize=8)

    plt.suptitle('How Much Structure Does Each Dimensionality Capture?', fontsize=14, fontweight='bold', y=1.02)
    plt.tight_layout()
    plt.savefig(filename, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Saved: {filename}")


# ─── 2. 3D UMAP four-panel view ──────────────────────────────────────────────

def plot_3d_umap_panels(books, fused, cluster_labels, filename):
    """Four panels: XY, XZ, YZ, and angled 3D perspective."""
    n = len(books)
    n_neighbors = min(12, n - 2)

    reducer = umap.UMAP(
        n_components=3, n_neighbors=n_neighbors, min_dist=0.2,
        metric='cosine', random_state=42, spread=1.5
    )
    coords = reducer.fit_transform(fused)

    n_clusters = len(set(cluster_labels))
    cmap = cm.get_cmap('tab10', max(n_clusters, 10))
    colors = [cmap(cluster_labels[i] % 10) for i in range(n)]

    fig = plt.figure(figsize=(20, 18))

    views = [
        ('UMAP 1 vs UMAP 2 (top-down)', 0, 1, 90, 0),    # XY: elev=90, azim=0
        ('UMAP 1 vs UMAP 3 (front)',     0, 2, 0, 0),      # XZ: elev=0, azim=0
        ('UMAP 2 vs UMAP 3 (side)',      1, 2, 0, 90),     # YZ: elev=0, azim=90
        ('Perspective view',             None, None, 25, 45), # Angled
    ]

    for panel_idx, (title, ax_a, ax_b, elev, azim) in enumerate(views):
        ax = fig.add_subplot(2, 2, panel_idx + 1, projection='3d')
        ax.view_init(elev=elev, azim=azim)

        ax.scatter(coords[:, 0], coords[:, 1], coords[:, 2],
                  c=colors, s=60, alpha=0.85, edgecolors='black', linewidths=0.3)

        # Label books
        for i, book in enumerate(books):
            ax.text(coords[i, 0], coords[i, 1], coords[i, 2],
                   f'  {book.short_title[:20]}', fontsize=4.5, alpha=0.8)

        ax.set_xlabel('UMAP 1', fontsize=9)
        ax.set_ylabel('UMAP 2', fontsize=9)
        ax.set_zlabel('UMAP 3', fontsize=9)
        ax.set_title(title, fontsize=12, fontweight='bold', pad=10)
        ax.tick_params(labelsize=7)

    # Legend
    handles = []
    for c in sorted(set(cluster_labels)):
        count = sum(1 for l in cluster_labels if l == c)
        handles.append(plt.scatter([], [], c=[cmap(c % 10)], s=60,
                                   edgecolors='black', linewidths=0.3,
                                   label=f'Cluster {c} ({count})'))
    fig.legend(handles=handles, loc='lower center', ncol=min(n_clusters, 6),
               fontsize=9, framealpha=0.9, bbox_to_anchor=(0.5, -0.02))

    plt.suptitle('3D UMAP Projection — Four Views', fontsize=16, fontweight='bold')
    plt.tight_layout(rect=[0, 0.03, 1, 0.96])
    plt.savefig(filename, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Saved: {filename}")


# ─── 3. RGB color encoding of extra dimensions ───────────────────────────────

def plot_rgb_umap(books, fused, filename, best_order=None):
    """
    Run 5D UMAP. Plot dims 1-2 as XY position, and encode dims 3-5 as RGB color.
    This lets you "see" 5 dimensions at once. Optionally draws the seriation path.
    """
    n = len(books)
    n_neighbors = min(12, n - 2)

    reducer = umap.UMAP(
        n_components=5, n_neighbors=n_neighbors, min_dist=0.2,
        metric='cosine', random_state=42, spread=1.5
    )
    coords = reducer.fit_transform(fused)

    # Normalize each dimension to [0, 1] for color mapping
    normed = np.zeros_like(coords)
    for d in range(coords.shape[1]):
        mn, mx = coords[:, d].min(), coords[:, d].max()
        if mx - mn > 1e-10:
            normed[:, d] = (coords[:, d] - mn) / (mx - mn)
        else:
            normed[:, d] = 0.5

    # RGB from dims 3, 4, 5 (indices 2, 3, 4)
    rgb_colors = np.column_stack([normed[:, 2], normed[:, 3], normed[:, 4]])
    # Boost saturation: stretch away from gray
    rgb_colors = 0.15 + 0.7 * rgb_colors  # keep in visible range

    fig, axes = plt.subplots(1, 2, figsize=(22, 10))

    # Panel 1: RGB-colored scatter
    ax = axes[0]
    ax.scatter(coords[:, 0], coords[:, 1], c=rgb_colors, s=120,
               edgecolors='black', linewidths=0.4, alpha=0.9)
    for i, book in enumerate(books):
        ax.annotate(
            book.short_title[:22],
            (coords[i, 0], coords[i, 1]),
            fontsize=5.5, ha='center', va='bottom',
            xytext=(0, 6), textcoords='offset points',
            bbox=dict(boxstyle='round,pad=0.2', facecolor='white', alpha=0.6, edgecolor='none'),
        )

    # Draw seriation path
    if best_order is not None:
        for i in range(len(best_order) - 1):
            a, b = best_order[i], best_order[i + 1]
            ax.annotate(
                '', xy=coords[b], xytext=coords[a],
                arrowprops=dict(arrowstyle='->', color='#666', lw=0.7,
                                connectionstyle='arc3,rad=0.05'),
            )

    ax.set_xlabel('UMAP Dim 1 (position)', fontsize=11)
    ax.set_ylabel('UMAP Dim 2 (position)', fontsize=11)
    ax.set_title('5D UMAP: Dims 1-2 as position, Dims 3-5 as RGB color', fontsize=13, fontweight='bold')

    # Color legend: draw an RGB cube cross-section
    # Show what R, G, B axes mean
    legend_text = (
        "Color encoding:\n"
        f"  Red channel   = UMAP Dim 3\n"
        f"  Green channel = UMAP Dim 4\n"
        f"  Blue channel  = UMAP Dim 5\n\n"
        "Similar colors = similar along\n"
        "dimensions 3, 4, and 5"
    )
    ax.text(0.02, 0.02, legend_text, transform=ax.transAxes,
            fontsize=8, verticalalignment='bottom',
            bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8),
            fontfamily='monospace')

    # Panel 2: Color key — show a grid of what RGB combos look like
    ax2 = axes[1]
    # Create a 2D slice: vary R (x) and G (y), fix B at three levels
    grid_size = 20
    for b_level, y_offset, b_label in [(0.2, 0, 'Low Dim5'), (0.5, grid_size + 2, 'Mid Dim5'), (0.85, 2 * (grid_size + 2), 'High Dim5')]:
        for ri in range(grid_size):
            for gi in range(grid_size):
                r = 0.15 + 0.7 * (ri / (grid_size - 1))
                g = 0.15 + 0.7 * (gi / (grid_size - 1))
                b = 0.15 + 0.7 * b_level
                ax2.add_patch(plt.Rectangle(
                    (ri + 0, gi + y_offset), 1, 1,
                    facecolor=(r, g, b), edgecolor='none'
                ))
        ax2.text(grid_size / 2, y_offset - 1.5, b_label,
                ha='center', fontsize=9, fontweight='bold')

    ax2.set_xlim(-2, grid_size + 2)
    ax2.set_ylim(-3, 3 * (grid_size + 2))
    ax2.set_xlabel('← Low Dim3        High Dim3 →', fontsize=10)
    ax2.set_ylabel('← Low Dim4        High Dim4 →', fontsize=10)
    ax2.set_title('RGB Color Key', fontsize=13, fontweight='bold')
    ax2.set_aspect('equal')
    ax2.tick_params(labelbottom=False, labelleft=False)

    plt.tight_layout()
    plt.savefig(filename, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Saved: {filename}")


# ─── 4. Pairwise scatter plot matrix (SPLOM) for dims 1-4 ────────────────────

def plot_splom(books, fused, cluster_labels, filename):
    """Scatter Plot Matrix: every pair of UMAP dims 1-4, colored by cluster."""
    n = len(books)
    n_neighbors = min(12, n - 2)

    reducer = umap.UMAP(
        n_components=4, n_neighbors=n_neighbors, min_dist=0.2,
        metric='cosine', random_state=42, spread=1.5
    )
    coords = reducer.fit_transform(fused)

    n_dims = 4
    n_clusters = len(set(cluster_labels))
    cmap = cm.get_cmap('tab10', max(n_clusters, 10))
    colors = [cmap(cluster_labels[i] % 10) for i in range(n)]

    fig, axes = plt.subplots(n_dims, n_dims, figsize=(18, 18))

    for row in range(n_dims):
        for col in range(n_dims):
            ax = axes[row][col]
            if row == col:
                # Diagonal: histogram
                for c in sorted(set(cluster_labels)):
                    mask = [i for i in range(n) if cluster_labels[i] == c]
                    ax.hist(coords[mask, row], bins=15, alpha=0.6,
                           color=cmap(c % 10), label=f'C{c}')
                ax.set_ylabel('Count' if col == 0 else '')
            else:
                # Off-diagonal: scatter
                ax.scatter(coords[:, col], coords[:, row], c=colors,
                          s=25, alpha=0.7, edgecolors='black', linewidths=0.2)
                # Label a few notable books
                for i in range(0, n, max(1, n // 12)):
                    ax.annotate(books[i].short_title[:15],
                               (coords[i, col], coords[i, row]),
                               fontsize=4, alpha=0.6, ha='center',
                               xytext=(0, 3), textcoords='offset points')

            if row == n_dims - 1:
                ax.set_xlabel(f'UMAP Dim {col + 1}', fontsize=9)
            else:
                ax.set_xticklabels([])
            if col == 0:
                ax.set_ylabel(f'UMAP Dim {row + 1}', fontsize=9)
            else:
                ax.set_yticklabels([])
            ax.tick_params(labelsize=6)

    plt.suptitle('Scatter Plot Matrix: UMAP Dimensions 1–4', fontsize=16, fontweight='bold')
    plt.tight_layout(rect=[0, 0, 1, 0.97])
    plt.savefig(filename, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Saved: {filename}")


# ─── Main ─────────────────────────────────────────────────────────────────────

if __name__ == '__main__':
    print("="*70)
    print("📊 DEEP UMAP VISUALIZATION")
    print("="*70)

    books, fused, dist_matrix, results, cluster_labels, best_order = load_books_and_embeddings()

    # 1. Dimensionality analysis
    print("\n" + "─"*70)
    print("1. DIMENSIONALITY ANALYSIS")
    print("─"*70)
    dim_results = dimensionality_analysis(fused, dist_matrix, books, max_dims=10)
    plot_dimensionality_analysis(dim_results, f"{OUTPUT_DIR}/dimensionality_analysis.png")

    # 2. 3D four-panel
    print("\n" + "─"*70)
    print("2. 3D UMAP FOUR-PANEL VIEW")
    print("─"*70)
    plot_3d_umap_panels(books, fused, cluster_labels, f"{OUTPUT_DIR}/umap_3d_panels.png")

    # 3. RGB color encoding
    print("\n" + "─"*70)
    print("3. RGB COLOR-ENCODED 5D UMAP")
    print("─"*70)
    plot_rgb_umap(books, fused, f"{OUTPUT_DIR}/umap_5d_rgb.png", best_order=best_order)

    # 4. SPLOM
    print("\n" + "─"*70)
    print("4. SCATTER PLOT MATRIX (4D)")
    print("─"*70)
    plot_splom(books, fused, cluster_labels, f"{OUTPUT_DIR}/umap_splom_4d.png")

    print("\n" + "="*70)
    print("✅ ALL VISUALIZATIONS COMPLETE")
    print("="*70)
