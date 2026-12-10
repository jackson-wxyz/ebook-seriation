#!/usr/bin/env python3
"""
Bookshelf Seriation: Embed, cluster, and seriate a full library.

Embedding backends (configurable):
  - "lmstudio"   : Neural embeddings via LM Studio's OpenAI-compatible API
                    (Jina Embeddings v5 Nano, EmbeddingGemma 300m, etc.)
  - "doc2vec"    : Gensim Doc2Vec trained on the corpus (no external deps)
  - "lsa"        : TF-IDF + Truncated SVD (fastest, no training)
  - "ensemble"   : Fuse LSA + Doc2Vec (the v2 default)

All backends can optionally be fused with LSA for a hybrid approach.

Clustering: Hierarchical + k-means with silhouette-based k selection.
Seriation: Greedy NN, Optimal Leaf Ordering, Spectral Fiedler, TSP 2-opt.
Visualization: Dendrogram, heatmap, UMAP 2D, bookshelf strip.

Usage:
    python bookshelf_seriation.py                          # default: ensemble
    python bookshelf_seriation.py --backend lmstudio       # use LM Studio
    python bookshelf_seriation.py --backend lmstudio --fuse-with-lsa
    python bookshelf_seriation.py --backend lsa            # lightweight only
    python bookshelf_seriation.py --list-models            # show LM Studio models
"""

import argparse
import os
import re
import json
import sys
import time
import warnings
import hashlib
import pickle
import logging
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import numpy as np
from scipy.spatial.distance import pdist, squareform
from scipy.cluster.hierarchy import linkage, fcluster, leaves_list, optimal_leaf_ordering, dendrogram
from scipy.sparse.csgraph import laplacian
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.decomposition import TruncatedSVD
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.metrics.pairwise import cosine_distances
from sklearn.preprocessing import normalize

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.cm as cm
from matplotlib.patches import FancyBboxPatch
import matplotlib.patheffects as pe

import ebooklib
from ebooklib import epub
from bs4 import BeautifulSoup

warnings.filterwarnings('ignore')
logger = logging.getLogger(__name__)


# ─── Configuration ────────────────────────────────────────────────────────────
DIR = os.path.dirname(os.path.abspath(__file__))

EPUB_DIR = DIR + "/Epub library"
print(EPUB_DIR)
OUTPUT_DIR = DIR + "/output"
CACHE_DIR = DIR + "/book_cache"
EMBED_CACHE_DIR = DIR + "/embed_cache"

# ── LM Studio connection (matches tab-triage config pattern) ──
LM_STUDIO_BASE_URL = "http://127.0.0.1:1234/v1"  # the desktop llama.cpp router (llm-modes/llm-server.ps1); from the laptop: http://192.168.10.99:1234/v1
LM_STUDIO_API_KEY = "sk-lm-FaiipYw6:FVNsw8bZvEgxp61tn10X"  # default; override if you've set one
EMBEDDING_MODEL = "jina-v5-nano"  # router id (was LM Studio's "text-embedding-jina-embeddings-v5-text-nano-clustering"); or "embeddinggemma"
MAX_EMBED_CHARS = 24000   # 24000 for Jina v5 Nano; 6000 for EmbeddingGemma 300m
REQUEST_DELAY = 0.05      # seconds between API calls (be kind to GPU)
MAX_RETRIES = 3
RETRY_DELAY = 3.0
EMBED_BATCH_SIZE = 1      # chunks per API call (1 = safest; some models support batching)

# ── Embedding params ──
LSA_DIMS = 150
DOC2VEC_DIMS = 100
DOC2VEC_EPOCHS = 20
DOC2VEC_WINDOW = 8
DOC2VEC_MIN_COUNT = 5

# ── Chunking ──
# Doc2Vec/LSA chunking (word-based)
CHUNK_SIZE = 3000       # words per chunk
CHUNK_OVERLAP = 400
MIN_CHUNK_WORDS = 100
# Neural model chunking (char-based, driven by --max-chars / model context window):
# Each chunk is sized to fill the model's context window, with 10% overlap.
# This means fewer, larger chunks → fewer API calls, and the model sees more
# coherent context per call. The --max-chars flag controls this directly.

# ── Clustering ──
MIN_K = 5
MAX_K = 15

for d in [OUTPUT_DIR, CACHE_DIR, EMBED_CACHE_DIR]:
    os.makedirs(d, exist_ok=True)


# ─── Data structures ─────────────────────────────────────────────────────────

@dataclass
class Book:
    book_id: str
    title: str
    author: str
    filepath: str
    short_title: str = ""
    full_text: str = ""
    chunks: list = field(default_factory=list)
    word_count: int = 0

    def __post_init__(self):
        if not self.short_title:
            self.short_title = self.title[:35]


# ─── Phase 1: EPUB Parsing (with caching) ────────────────────────────────────

def file_hash(filepath):
    h = hashlib.md5()
    h.update(filepath.encode())
    h.update(str(os.path.getsize(filepath)).encode())
    return h.hexdigest()[:12]


def parse_epub(filepath: str) -> Book:
    fh = file_hash(filepath)
    cache_path = os.path.join(CACHE_DIR, f"{fh}.pkl")
    if os.path.exists(cache_path):
        with open(cache_path, 'rb') as f:
            return pickle.load(f)

    book_obj = epub.read_epub(filepath, options={'ignore_ncx': True})

    title = "Unknown"
    author = "Unknown"
    try:
        t = book_obj.get_metadata('DC', 'title')
        if t: title = t[0][0]
    except: pass
    try:
        c = book_obj.get_metadata('DC', 'creator')
        if c: author = c[0][0]
    except: pass

    if title == "Unknown":
        title = Path(filepath).stem.replace('_', ' ').replace('-', ' ')

    author = re.sub(r'\s+', ' ', author).strip()

    texts = []
    for item in book_obj.get_items_of_type(ebooklib.ITEM_DOCUMENT):
        try:
            content = item.get_content()
            soup = BeautifulSoup(content, 'lxml')
            for tag in soup(['script', 'style', 'nav', 'head']):
                tag.decompose()
            text = soup.get_text(separator=' ', strip=True)
            text = re.sub(r'\s+', ' ', text).strip()
            if len(text) > 30:
                texts.append(text)
        except:
            continue

    full_text = '\n\n'.join(texts)
    full_text = strip_boilerplate(full_text)
    word_count = len(full_text.split())

    short = re.split(r'[:\u2014\u2013]', title)[0].strip()
    if len(short) > 35:
        short = short[:32] + "..."

    result = Book(
        book_id=fh,
        title=title, author=author, filepath=filepath,
        short_title=short, full_text=full_text, word_count=word_count,
    )

    with open(cache_path, 'wb') as f:
        pickle.dump(result, f)

    return result


def strip_boilerplate(text: str) -> str:
    text = re.sub(
        r'(?i)(copyright|all rights reserved|isbn|published by|library of congress).*?(?=\n\n|\Z)',
        '', text, count=5
    )
    return text.strip()


# ─── Phase 2: Chunking ───────────────────────────────────────────────────────

def chunk_text(text, chunk_size=CHUNK_SIZE, overlap=CHUNK_OVERLAP, min_words=MIN_CHUNK_WORDS):
    words = text.split()
    chunks = []
    start = 0
    while start < len(words):
        end = start + chunk_size
        chunk = ' '.join(words[start:end])
        if len(chunk.split()) >= min_words:
            chunks.append(chunk)
        start += chunk_size - overlap
    return chunks


def chunk_text_by_chars(text, max_chars, overlap_frac=0.10):
    """
    Character-based chunking for neural models.

    Sizes each chunk to fill the model's context window (max_chars),
    with a small overlap so we don't lose information at boundaries.
    Larger context windows → fewer, bigger chunks → fewer API calls.

    Args:
        text: Full book text.
        max_chars: Model's context limit in characters (= --max-chars).
                   Jina v5 Nano: ~32000 (8192 tokens × ~4 chars/token)
                   EmbeddingGemma 300m: ~6000 (2048 tokens × ~3 chars/token)
        overlap_frac: Fraction of chunk_size to overlap (default 10%).
    """
    overlap_chars = int(max_chars * overlap_frac)
    stride = max_chars - overlap_chars
    chunks = []
    start = 0
    while start < len(text):
        end = start + max_chars
        chunk = text[start:end]
        if len(chunk.strip()) > 200:
            chunks.append(chunk)
        start += stride
    return chunks


# ─── Phase 3a: LM Studio Embedding Backend ───────────────────────────────────

class LMStudioEmbedder:
    """
    Get embeddings from LM Studio's OpenAI-compatible API.
    Adapted from tab-triage/llm_client.py.
    Includes per-book caching so you only embed each book once.
    """

    def __init__(self, base_url=LM_STUDIO_BASE_URL, api_key=LM_STUDIO_API_KEY,
                 model=EMBEDDING_MODEL, max_chars=MAX_EMBED_CHARS):
        self.base_url = base_url.rstrip('/')
        self.model = model
        self.max_chars = max_chars

        try:
            import requests
            self.session = requests.Session()
            self.session.headers.update({
                "Content-Type": "application/json",
                "Authorization": f"Bearer {api_key}",
            })
        except ImportError:
            raise ImportError("The 'requests' library is required for LM Studio backend. "
                              "Install with: pip install requests")

    def test_connection(self) -> bool:
        """Check if LM Studio is reachable and the embedding model is loaded."""
        import requests
        try:
            resp = self.session.get(f"{self.base_url}/models", timeout=5)
            resp.raise_for_status()
            models = resp.json()
            model_ids = [m.get('id', '') for m in models.get('data', [])]
            print(f"  LM Studio connected! Available models:")
            for mid in model_ids:
                marker = " ← selected" if mid == self.model else ""
                print(f"    • {mid}{marker}")
            if self.model not in model_ids:
                print(f"\n  ⚠ Warning: selected model '{self.model}' not found in loaded models.")
                print(f"    LM Studio may auto-load it, or you may need to load it manually.")
            return True
        except requests.exceptions.ConnectionError:
            print(f"  ✗ Cannot connect to LM Studio at {self.base_url}")
            print(f"    Make sure LM Studio is running with the server enabled.")
            return False
        except Exception as e:
            print(f"  ✗ LM Studio connection error: {e}")
            return False

    def list_models(self) -> list[str]:
        """Return list of available model IDs."""
        import requests
        try:
            resp = self.session.get(f"{self.base_url}/models", timeout=5)
            resp.raise_for_status()
            return [m.get('id', '') for m in resp.json().get('data', [])]
        except:
            return []

    def embed_text(self, text: str) -> list[float]:
        """Get embedding for a single text string."""
        import requests

        # Truncate to model's context limit
        if len(text) > self.max_chars:
            text = text[:self.max_chars]

        payload = {
            "model": self.model,
            "input": text,
        }

        last_error = None
        for attempt in range(1, MAX_RETRIES + 1):
            try:
                resp = self.session.post(
                    f"{self.base_url}/embeddings",
                    json=payload,
                    timeout=120,
                )
                resp.raise_for_status()
                data = resp.json()
                return data["data"][0]["embedding"]

            except requests.exceptions.Timeout:
                last_error = "Request timed out"
            except requests.exceptions.ConnectionError:
                last_error = "Connection failed — is LM Studio running?"
            except requests.exceptions.HTTPError as e:
                last_error = f"HTTP {e.response.status_code}"
                if e.response.status_code < 500:
                    break  # don't retry client errors
            except (KeyError, json.JSONDecodeError) as e:
                last_error = f"Unexpected response: {e}"
                break
            except Exception as e:
                last_error = str(e)

            if attempt < MAX_RETRIES:
                time.sleep(RETRY_DELAY)

        raise RuntimeError(f"Embedding request failed after {MAX_RETRIES} attempts: {last_error}")

    def embed_book(self, book: Book) -> np.ndarray:
        """
        Embed a full book by chunking, embedding each chunk, then averaging.
        Returns a single embedding vector for the book.
        Uses a persistent cache so re-runs are instant.
        """
        # Cache key includes model name + book hash + max_chars
        cache_key = hashlib.md5(
            f"{self.model}:{book.book_id}:{self.max_chars}".encode()
        ).hexdigest()[:16]
        cache_path = os.path.join(EMBED_CACHE_DIR, f"lms_{cache_key}.pkl")

        if os.path.exists(cache_path):
            with open(cache_path, 'rb') as f:
                return pickle.load(f)

        # Chunk the book to fill the model's context window
        chunks = chunk_text_by_chars(book.full_text, max_chars=self.max_chars)
        if not chunks:
            chunks = [book.full_text[:self.max_chars]]

        print(f"    Embedding {len(chunks)} chunks...", end='', flush=True)

        chunk_embeddings = []
        for i, chunk in enumerate(chunks):
            vec = self.embed_text(chunk)
            chunk_embeddings.append(vec)
            if i < len(chunks) - 1:
                time.sleep(REQUEST_DELAY)
            # Progress dots
            if (i + 1) % 5 == 0:
                print(f" {i+1}", end='', flush=True)

        print(f" done ({len(chunk_embeddings)} vecs, dim={len(chunk_embeddings[0])})")

        # Average chunk embeddings → book embedding
        book_emb = np.mean(chunk_embeddings, axis=0)
        book_emb = book_emb / (np.linalg.norm(book_emb) + 1e-10)

        # Cache it
        with open(cache_path, 'wb') as f:
            pickle.dump(book_emb, f)

        return book_emb


def build_lmstudio_embeddings(books: list[Book], embedder: LMStudioEmbedder) -> np.ndarray:
    """Embed all books via LM Studio. Returns (n_books, dim) matrix."""
    embeddings = []
    for i, book in enumerate(books):
        print(f"  [{i+1}/{len(books)}] {book.short_title}")
        emb = embedder.embed_book(book)
        embeddings.append(emb)

    result = np.array(embeddings)
    result = normalize(result)
    print(f"  LM Studio embeddings: {result.shape[1]} dims for {len(books)} books")
    return result


# ─── Phase 3b: LSA Backend ───────────────────────────────────────────────────

def build_lsa_embeddings(books, n_dims=LSA_DIMS):
    """TF-IDF + Truncated SVD at the book level."""
    corpus = [b.full_text for b in books]

    vectorizer = TfidfVectorizer(
        max_features=30000, stop_words='english',
        ngram_range=(1, 2), min_df=2, max_df=0.90, sublinear_tf=True,
    )
    tfidf = vectorizer.fit_transform(corpus)

    actual_dims = min(n_dims, tfidf.shape[0] - 1, tfidf.shape[1] - 1)
    svd = TruncatedSVD(n_components=actual_dims, random_state=42)
    lsa = svd.fit_transform(tfidf)
    lsa = normalize(lsa)

    print(f"  LSA: {actual_dims} dims, {svd.explained_variance_ratio_.sum():.1%} variance explained")

    feature_names = vectorizer.get_feature_names_out()
    book_terms = {}
    for i, book in enumerate(books):
        scores = tfidf[i].toarray().flatten()
        top_idx = scores.argsort()[-15:][::-1]
        book_terms[book.book_id] = [feature_names[j] for j in top_idx]

    return lsa, book_terms


# ─── Phase 3c: Doc2Vec Backend ────────────────────────────────────────────────

def build_doc2vec_embeddings(books, n_dims=DOC2VEC_DIMS):
    """Train Doc2Vec on all book chunks."""
    from gensim.models.doc2vec import Doc2Vec, TaggedDocument
    from gensim.utils import simple_preprocess

    tagged_docs = []
    for book in books:
        book.chunks = chunk_text(book.full_text)
        for i, chunk in enumerate(book.chunks):
            words = simple_preprocess(chunk, deacc=True, min_len=2, max_len=30)
            tagged_docs.append(TaggedDocument(words, [f"{book.book_id}_chunk{i}", book.book_id]))

    print(f"  Doc2Vec training on {len(tagged_docs)} tagged chunks...")

    model = Doc2Vec(
        vector_size=n_dims, window=DOC2VEC_WINDOW,
        min_count=DOC2VEC_MIN_COUNT, workers=4,
        epochs=DOC2VEC_EPOCHS, dm=1, dbow_words=1, seed=42,
    )
    model.build_vocab(tagged_docs)
    model.train(tagged_docs, total_examples=model.corpus_count, epochs=model.epochs)

    embeddings = np.array([model.dv[book.book_id] for book in books])
    embeddings = normalize(embeddings)
    print(f"  Doc2Vec: {n_dims} dims, vocabulary size: {len(model.wv)}")
    return embeddings


# ─── Phase 3d: Fusion ────────────────────────────────────────────────────────

def fuse_embeddings(*embedding_arrays, weights=None):
    """
    Fuse multiple embedding matrices via weighted concatenation + normalization.
    Each array is (n_books, dim_i). Weights default to equal.
    """
    if weights is None:
        weights = [1.0 / len(embedding_arrays)] * len(embedding_arrays)
    parts = [emb * w for emb, w in zip(embedding_arrays, weights)]
    fused = np.hstack(parts)
    fused = normalize(fused)
    return fused


# ─── Phase 4: Distance & Clustering ──────────────────────────────────────────

def compute_distance_matrix(embeddings):
    dist = cosine_distances(embeddings)
    np.fill_diagonal(dist, 0)
    dist = (dist + dist.T) / 2
    return dist


def find_optimal_k(embeddings, max_k=MAX_K, min_k = MAX_K):
    n = len(embeddings)
    max_k = min(max_k, n - 1)
    scores = {}
    for k in range(min_k, max_k + 1):
        km = KMeans(n_clusters=k, random_state=42, n_init=10)
        labels = km.fit_predict(embeddings)
        if len(set(labels)) < 2:
            continue
        scores[k] = silhouette_score(embeddings, labels, metric='cosine')
    best_k = max(scores, key=scores.get)
    print(f"  Silhouette scores: {', '.join(f'k={k}:{s:.3f}' for k, s in sorted(scores.items()))}")
    print(f"  Optimal k={best_k} (silhouette={scores[best_k]:.3f})")
    return best_k, scores


def cluster_books(books, embeddings, dist_matrix):
    n = len(books)
    condensed = squareform(dist_matrix)
    Z = linkage(condensed, method='average')
    best_k, sil_scores = find_optimal_k(embeddings, MAX_K)
    hier_labels = fcluster(Z, t=best_k, criterion='maxclust')
    km = KMeans(n_clusters=best_k, random_state=42, n_init=10)
    kmeans_labels = km.fit_predict(embeddings)
    return {
        'linkage': Z,
        'hier_labels': hier_labels,
        'kmeans_labels': kmeans_labels,
        'n_clusters': best_k,
        'silhouette_scores': sil_scores,
    }


# ─── Phase 5: Seriation ──────────────────────────────────────────────────────

def seriate_greedy_nn(dist_matrix):
    n = dist_matrix.shape[0]
    start = np.argmax(dist_matrix.mean(axis=1))
    order = [start]
    visited = {start}
    for _ in range(n - 1):
        current = order[-1]
        dists = dist_matrix[current].copy()
        dists[list(visited)] = np.inf
        nearest = np.argmin(dists)
        order.append(nearest)
        visited.add(nearest)
    return order


def seriate_optimal_leaf(dist_matrix):
    condensed = squareform(dist_matrix)
    Z = linkage(condensed, method='average')
    Z_opt = optimal_leaf_ordering(Z, condensed)
    return list(leaves_list(Z_opt))


def seriate_spectral(dist_matrix):
    sigma = np.median(dist_matrix[dist_matrix > 0])
    if sigma == 0: sigma = 1.0
    similarity = np.exp(-dist_matrix**2 / (2 * sigma**2))
    np.fill_diagonal(similarity, 0)
    L = laplacian(similarity, normed=True)
    eigenvalues, eigenvectors = np.linalg.eigh(L)
    fiedler = eigenvectors[:, 1]
    return list(np.argsort(fiedler))


def seriate_tsp_2opt(dist_matrix, n_restarts=2):
    best_order = None
    best_cost = float('inf')
    for restart in range(n_restarts):
        if restart == 0:
            order = seriate_greedy_nn(dist_matrix)
        else:
            order = list(np.random.RandomState(restart).permutation(dist_matrix.shape[0]))
        n = len(order)
        current_cost = path_cost(order, dist_matrix)
        improved = True
        iters = 0
        while improved and iters < 500:
            improved = False
            iters += 1
            for i in range(1, n - 1):
                for j in range(i + 1, n):
                    old = dist_matrix[order[i-1], order[i]]
                    if j + 1 < n:
                        old += dist_matrix[order[j], order[j+1]]
                    new = dist_matrix[order[i-1], order[j]]
                    if j + 1 < n:
                        new += dist_matrix[order[i], order[j+1]]
                    if new < old - 1e-10:
                        order[i:j+1] = order[i:j+1][::-1]
                        current_cost += (new - old)
                        improved = True
        if current_cost < best_cost:
            best_cost = current_cost
            best_order = order[:]
    return best_order


def path_cost(order, dist_matrix):
    return sum(dist_matrix[order[i], order[i+1]] for i in range(len(order) - 1))


def evaluate_seriation(order, dist_matrix):
    adj = [dist_matrix[order[i], order[i+1]] for i in range(len(order) - 1)]
    return {
        'total_path_cost': sum(adj),
        'mean_adj_dist': np.mean(adj),
        'max_adj_dist': np.max(adj),
        'std_adj_dist': np.std(adj),
        'adjacent_distances': adj,
    }


def detect_cluster_boundaries(order, dist_matrix, n_splits=None):
    adj = [dist_matrix[order[i], order[i+1]] for i in range(len(order) - 1)]
    if n_splits is None:
        mean_d = np.mean(adj)
        std_d = np.std(adj)
        threshold = mean_d + 0.8 * std_d
        boundaries = [i for i, d in enumerate(adj) if d > threshold]
        if len(boundaries) > int(np.sqrt(len(order))):
            sorted_adj = sorted(enumerate(adj), key=lambda x: x[1], reverse=True)
            boundaries = sorted([idx for idx, _ in sorted_adj[:int(np.sqrt(len(order)))]])
    else:
        sorted_indices = np.argsort(adj)[::-1]
        boundaries = sorted(sorted_indices[:n_splits])
    return boundaries


# ─── Phase 6: Visualization ──────────────────────────────────────────────────

def plot_dendrogram(books, cluster_results, filename):
    n = len(books)
    fig_height = max(6, n * 0.25)
    fig, ax = plt.subplots(1, 1, figsize=(14, fig_height))
    labels = [f"{b.short_title} — {b.author.split(',')[0].split()[-1] if ',' in b.author else b.author.split()[-1]}" for b in books]
    dendrogram(cluster_results['linkage'], labels=labels, ax=ax,
               orientation='right', leaf_font_size=8,
               color_threshold=0.7 * max(cluster_results['linkage'][:, 2]))
    ax.set_title('Hierarchical Clustering Dendrogram', fontsize=14, fontweight='bold')
    ax.set_xlabel('Cosine Distance')
    plt.tight_layout()
    plt.savefig(filename, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  Saved: {filename}")


def plot_heatmap(books, dist_matrix, order, title, filename):
    n = len(books)
    fig_size = max(10, n * 0.18)
    fig, ax = plt.subplots(1, 1, figsize=(fig_size, fig_size - 1))
    reordered = dist_matrix[np.ix_(order, order)]
    labels = [books[i].short_title for i in order]
    im = ax.imshow(reordered, cmap='RdYlGn_r', aspect='auto', interpolation='nearest')
    ax.set_xticks(range(len(labels)))
    ax.set_yticks(range(len(labels)))
    ax.set_xticklabels(labels, rotation=90, ha='center', fontsize=6)
    ax.set_yticklabels(labels, fontsize=6)
    ax.set_title(title, fontsize=13, fontweight='bold')
    boundaries = detect_cluster_boundaries(order, dist_matrix)
    for b in boundaries:
        ax.axhline(y=b + 0.5, color='white', linewidth=1.5, alpha=0.8)
        ax.axvline(x=b + 0.5, color='white', linewidth=1.5, alpha=0.8)
    plt.colorbar(im, ax=ax, label='Cosine Distance', shrink=0.8)
    plt.tight_layout()
    plt.savefig(filename, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  Saved: {filename}")


def plot_umap(books, embeddings, cluster_labels, best_order, filename):
    try:
        import umap
    except ImportError:
        print("  UMAP not available, skipping")
        return
    n = len(books)
    n_neighbors = min(10, n - 1)
    reducer = umap.UMAP(n_components=2, n_neighbors=n_neighbors, min_dist=0.2,
                        metric='cosine', random_state=42, spread=1.5)
    coords = reducer.fit_transform(embeddings)
    fig, ax = plt.subplots(1, 1, figsize=(16, 12))
    n_clusters = len(set(cluster_labels))
    cmap = cm.get_cmap('tab10', n_clusters)
    for i, book in enumerate(books):
        color = cmap(cluster_labels[i] % n_clusters)
        ax.scatter(coords[i, 0], coords[i, 1], c=[color], s=120, zorder=3,
                   edgecolors='black', linewidths=0.5, alpha=0.9)
        ax.annotate(book.short_title, (coords[i, 0], coords[i, 1]),
                    fontsize=6, ha='center', va='bottom',
                    xytext=(0, 6), textcoords='offset points',
                    bbox=dict(boxstyle='round,pad=0.2', facecolor='white', alpha=0.7, edgecolor='none'))
    for i in range(len(best_order) - 1):
        a, b = best_order[i], best_order[i + 1]
        ax.annotate('', xy=coords[b,:2], xytext=coords[a,:2],
                    arrowprops=dict(arrowstyle='->', color='#999', lw=0.8, connectionstyle='arc3,rad=0.05'))
    handles = []
    for c in range(n_clusters):
        count = sum(1 for l in cluster_labels if l == c)
        handles.append(plt.scatter([], [], c=[cmap(c)], s=80, edgecolors='black', linewidths=0.5,
                                   label=f'Cluster {c+1} ({count})'))
    ax.legend(handles=handles, loc='upper left', fontsize=8, framealpha=0.9)
    ax.set_title('UMAP 2D Projection with Seriation Path', fontsize=14, fontweight='bold')
    ax.set_xlabel('UMAP 1')
    ax.set_ylabel('UMAP 2')
    plt.tight_layout()
    plt.savefig(filename, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  Saved: {filename}")


def plot_bookshelf_strip(books, best_order, cluster_labels, boundaries, filename):
    n = len(best_order)
    n_clusters = len(set(cluster_labels))
    cmap = cm.get_cmap('tab10', n_clusters)
    fig_width = max(20, n * 0.45)
    fig, ax = plt.subplots(1, 1, figsize=(fig_width, 6))
    x = 0
    gap = 0.3
    spine_width = 0.8
    spine_height = 4.0
    for pos, idx in enumerate(best_order):
        book = books[idx]
        color = cmap(cluster_labels[idx] % n_clusters)
        if pos > 0 and (pos - 1) in boundaries:
            x += gap * 2
        rect = FancyBboxPatch((x, 0), spine_width, spine_height,
                               boxstyle="round,pad=0.05",
                               facecolor=color, edgecolor='black', linewidth=0.5, alpha=0.85)
        ax.add_patch(rect)
        title_text = book.short_title[:28] if len(book.short_title) > 28 else book.short_title
        ax.text(x + spine_width / 2, spine_height / 2, title_text,
                rotation=90, ha='center', va='center',
                fontsize=5.5, fontweight='bold', color='white',
                path_effects=[pe.withStroke(linewidth=1.5, foreground='black')])
        ax.text(x + spine_width / 2, -0.3, str(pos + 1),
                ha='center', va='top', fontsize=5, color='gray')
        x += spine_width + 0.1
    ax.set_xlim(-0.5, x + 0.5)
    ax.set_ylim(-0.8, spine_height + 0.5)
    ax.set_aspect('equal')
    ax.axis('off')
    ax.set_title('📚 Optimal Bookshelf Order', fontsize=16, fontweight='bold', pad=20)
    plt.tight_layout()
    plt.savefig(filename, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  Saved: {filename}")


def plot_seriation_quality(books, dist_matrix, seriations, filename):
    best_name = min(seriations, key=lambda m: evaluate_seriation(seriations[m], dist_matrix)['total_path_cost'])
    order = seriations[best_name]
    metrics = evaluate_seriation(order, dist_matrix)
    adj = metrics['adjacent_distances']
    boundaries = detect_cluster_boundaries(order, dist_matrix)
    n = len(adj)
    fig, ax = plt.subplots(1, 1, figsize=(max(14, n * 0.3), 5))
    colors = ['#4CAF50'] * n
    for b in boundaries:
        if b < n: colors[b] = '#F44336'
    ax.bar(range(n), adj, color=colors, alpha=0.85, width=0.8)
    ax.axhline(y=metrics['mean_adj_dist'], color='gray', linestyle='--', alpha=0.5,
               label=f"Mean: {metrics['mean_adj_dist']:.4f}")
    labels = []
    for i in range(n):
        b1 = books[order[i]].short_title[:15]
        b2 = books[order[i+1]].short_title[:15]
        labels.append(f"{b1} → {b2}")
    ax.set_xticks(range(n))
    ax.set_xticklabels(labels, rotation=90, fontsize=5, ha='center')
    ax.set_ylabel('Cosine Distance')
    ax.set_title(f'Adjacent Distances — {best_name} (total={metrics["total_path_cost"]:.3f})',
                 fontsize=12, fontweight='bold')
    ax.legend()
    plt.tight_layout()
    plt.savefig(filename, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  Saved: {filename}")


# ─── Phase 6b: Deep UMAP Visualizations ──────────────────────────────────────

def _try_import_umap():
    try:
        import umap
        return umap
    except ImportError:
        print("  umap-learn not installed — skipping UMAP plots")
        print("  Install with: pip install umap-learn")
        return None


def plot_dimensionality_analysis(fused, dist_matrix, books, filename, max_dims=10):
    """Measure trustworthiness, stress, and Spearman ρ for 1D through max_dims."""
    umap_mod = _try_import_umap()
    if umap_mod is None:
        return
    from scipy.stats import spearmanr
    from sklearn.manifold import trustworthiness

    n = len(books)
    k_neighbors = min(10, n - 2)
    orig_condensed = squareform(dist_matrix)
    dims_to_test = list(range(1, min(max_dims + 1, n)))

    trust_vals, stress_vals, spearman_vals = [], [], []

    print(f"  Dimensionality analysis (1D to {max(dims_to_test)}D):")
    for nd in dims_to_test:
        n_neighbors = min(15, n - 2)
        reducer = umap_mod.UMAP(n_components=nd, n_neighbors=n_neighbors, min_dist=0.2,
                                metric='cosine', random_state=42, spread=1.5)
        projected = reducer.fit_transform(fused)

        trust = trustworthiness(fused, projected, n_neighbors=k_neighbors, metric='cosine')
        proj_dists = pdist(projected, metric='euclidean')
        orig_norm = orig_condensed / (orig_condensed.max() + 1e-10)
        proj_norm = proj_dists / (proj_dists.max() + 1e-10)
        stress = np.sqrt(np.sum((orig_norm - proj_norm)**2) / np.sum(orig_norm**2))
        rho, _ = spearmanr(orig_condensed, proj_dists)

        trust_vals.append(trust)
        stress_vals.append(stress)
        spearman_vals.append(rho)
        print(f"    {nd}D: trust={trust:.3f}  stress={stress:.3f}  spearman={rho:.3f}")

    fig, axes = plt.subplots(1, 3, figsize=(16, 5))
    for ax, vals, label, color, title in [
        (axes[0], trust_vals, 'Trustworthiness', '#2196F3', 'Neighborhood Preservation'),
        (axes[1], stress_vals, "Kruskal's Stress", '#F44336', 'Distance Distortion (lower = better)'),
        (axes[2], spearman_vals, 'Spearman ρ', '#4CAF50', 'Distance Rank Correlation'),
    ]:
        ax.plot(dims_to_test, vals, 'o-', color=color, linewidth=2, markersize=6)
        ax.set_xlabel('UMAP Dimensions')
        ax.set_ylabel(label)
        ax.set_title(title, fontweight='bold')
        ax.grid(True, alpha=0.3)
        for d in [1, 2, 3, 5]:
            if d <= max(dims_to_test):
                idx = dims_to_test.index(d)
                ax.annotate(f'{vals[idx]:.3f}', (d, vals[idx]),
                           textcoords="offset points", xytext=(0, 10), ha='center', fontsize=8)
    if trust_vals:
        axes[0].axhline(y=0.95, color='gray', linestyle='--', alpha=0.4, label='0.95 threshold')
        axes[0].legend(fontsize=8)

    plt.suptitle('How Much Structure Does Each Dimensionality Capture?', fontsize=14, fontweight='bold', y=1.02)
    plt.tight_layout()
    plt.savefig(filename, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  Saved: {filename}")


def plot_3d_umap_panels(books, fused, cluster_labels, filename):
    """Four panels: XY, XZ, YZ, and angled 3D perspective."""
    umap_mod = _try_import_umap()
    if umap_mod is None:
        return
    from mpl_toolkits.mplot3d import Axes3D

    n = len(books)
    n_neighbors = min(12, n - 2)
    reducer = umap_mod.UMAP(n_components=3, n_neighbors=n_neighbors, min_dist=0.2,
                            metric='cosine', random_state=42, spread=1.5)
    coords = reducer.fit_transform(fused)

    n_clusters = len(set(cluster_labels))
    cmap_obj = cm.get_cmap('tab10', max(n_clusters, 10))
    colors = [cmap_obj(cluster_labels[i] % 10) for i in range(n)]

    fig = plt.figure(figsize=(20, 18))
    views = [
        ('UMAP 1 vs UMAP 2 (top-down)', 90, 0),
        ('UMAP 1 vs UMAP 3 (front)', 0, 0),
        ('UMAP 2 vs UMAP 3 (side)', 0, 90),
        ('Perspective view', 25, 45),
    ]
    for panel_idx, (title, elev, azim) in enumerate(views):
        ax = fig.add_subplot(2, 2, panel_idx + 1, projection='3d')
        ax.view_init(elev=elev, azim=azim)
        ax.scatter(coords[:, 0], coords[:, 1], coords[:, 2],
                   c=colors, s=60, alpha=0.85, edgecolors='black', linewidths=0.3)
        for i, book in enumerate(books):
            ax.text(coords[i, 0], coords[i, 1], coords[i, 2],
                    f'  {book.short_title[:20]}', fontsize=4.5, alpha=0.8)
        ax.set_xlabel('UMAP 1', fontsize=9)
        ax.set_ylabel('UMAP 2', fontsize=9)
        ax.set_zlabel('UMAP 3', fontsize=9)
        ax.set_title(title, fontsize=12, fontweight='bold', pad=10)
        ax.tick_params(labelsize=7)

    plt.suptitle('3D UMAP Projection — Four Views', fontsize=16, fontweight='bold')
    plt.tight_layout(rect=[0, 0.03, 1, 0.96])
    plt.savefig(filename, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  Saved: {filename}")


def plot_rgb_umap(books, fused, best_order, filename):
    """5D UMAP: dims 1-2 as position, dims 3-5 as RGB color, with seriation path."""
    umap_mod = _try_import_umap()
    if umap_mod is None:
        return

    n = len(books)
    n_neighbors = min(12, n - 2)
    reducer = umap_mod.UMAP(n_components=5, n_neighbors=n_neighbors, min_dist=0.2,
                            metric='cosine', random_state=42, spread=1.5)
    coords = reducer.fit_transform(fused)

    normed = np.zeros_like(coords)
    for d in range(coords.shape[1]):
        mn, mx = coords[:, d].min(), coords[:, d].max()
        normed[:, d] = (coords[:, d] - mn) / (mx - mn) if mx - mn > 1e-10 else 0.5

    rgb_colors = np.column_stack([normed[:, 2], normed[:, 3], normed[:, 4]])
    rgb_colors = 0.15 + 0.7 * rgb_colors

    fig, axes = plt.subplots(1, 2, figsize=(22, 10))
    ax = axes[0]
    ax.scatter(coords[:, 0], coords[:, 1], c=rgb_colors, s=120,
               edgecolors='black', linewidths=0.4, alpha=0.9, zorder=3)

    for i, book in enumerate(books):
        ax.annotate(book.short_title[:22], (coords[i, 0], coords[i, 1]),
                    fontsize=5.5, ha='center', va='bottom',
                    xytext=(0, 6), textcoords='offset points',
                    bbox=dict(boxstyle='round,pad=0.2', facecolor='white', alpha=0.6, edgecolor='none'))

    # Draw seriation path
    if best_order is not None:
        for i in range(len(best_order) - 1):
            a, b = best_order[i], best_order[i + 1]
            ax.annotate('', xy=coords[b, :2], xytext=coords[a, :2],
                        arrowprops=dict(arrowstyle='->', color='#666', lw=0.7,
                                        connectionstyle='arc3,rad=0.05'))

    ax.set_xlabel('UMAP Dim 1 (position)', fontsize=11)
    ax.set_ylabel('UMAP Dim 2 (position)', fontsize=11)
    ax.set_title('5D UMAP: Dims 1-2 as position, Dims 3-5 as RGB color', fontsize=13, fontweight='bold')

    legend_text = ("Color encoding:\n"
                   "  Red channel   = UMAP Dim 3\n"
                   "  Green channel = UMAP Dim 4\n"
                   "  Blue channel  = UMAP Dim 5\n\n"
                   "Similar colors = similar along\n"
                   "dimensions 3, 4, and 5")
    ax.text(0.02, 0.02, legend_text, transform=ax.transAxes, fontsize=8,
            verticalalignment='bottom',
            bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8), fontfamily='monospace')

    # Color key panel
    ax2 = axes[1]
    grid_size = 20
    for b_level, y_offset, b_label in [(0.2, 0, 'Low Dim5'), (0.5, grid_size + 2, 'Mid Dim5'),
                                        (0.85, 2 * (grid_size + 2), 'High Dim5')]:
        for ri in range(grid_size):
            for gi in range(grid_size):
                r = 0.15 + 0.7 * (ri / (grid_size - 1))
                g = 0.15 + 0.7 * (gi / (grid_size - 1))
                b = 0.15 + 0.7 * b_level
                ax2.add_patch(plt.Rectangle((ri, gi + y_offset), 1, 1,
                              facecolor=(r, g, b), edgecolor='none'))
        ax2.text(grid_size / 2, y_offset - 1.5, b_label, ha='center', fontsize=9, fontweight='bold')

    ax2.set_xlim(-2, grid_size + 2)
    ax2.set_ylim(-3, 3 * (grid_size + 2))
    ax2.set_xlabel('← Low Dim 3     High Dim 3 →', fontsize=9)
    ax2.set_ylabel('← Low Dim 4     High Dim 4 →', fontsize=9)
    ax2.set_title('RGB Color Key', fontsize=13, fontweight='bold')
    ax2.set_aspect('equal')
    ax2.tick_params(labelbottom=False, labelleft=False)

    plt.tight_layout()
    plt.savefig(filename, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  Saved: {filename}")


def plot_splom(books, fused, cluster_labels, filename):
    """Scatter Plot Matrix: every pair of UMAP dims 1-4."""
    umap_mod = _try_import_umap()
    if umap_mod is None:
        return

    n = len(books)
    n_neighbors = min(12, n - 2)
    reducer = umap_mod.UMAP(n_components=4, n_neighbors=n_neighbors, min_dist=0.2,
                            metric='cosine', random_state=42, spread=1.5)
    coords = reducer.fit_transform(fused)

    n_dims = 4
    n_clusters = len(set(cluster_labels))
    cmap_obj = cm.get_cmap('tab10', max(n_clusters, 10))
    colors = [cmap_obj(cluster_labels[i] % 10) for i in range(n)]

    fig, axes = plt.subplots(n_dims, n_dims, figsize=(18, 18))
    for row in range(n_dims):
        for col in range(n_dims):
            ax = axes[row][col]
            if row == col:
                for c in sorted(set(cluster_labels)):
                    mask = [i for i in range(n) if cluster_labels[i] == c]
                    ax.hist(coords[mask, row], bins=15, alpha=0.6, color=cmap_obj(c % 10))
                ax.set_ylabel('Count' if col == 0 else '')
            else:
                ax.scatter(coords[:, col], coords[:, row], c=colors,
                           s=25, alpha=0.7, edgecolors='black', linewidths=0.2)
                for i in range(0, n, max(1, n // 12)):
                    ax.annotate(books[i].short_title[:15], (coords[i, col], coords[i, row]),
                                fontsize=4, alpha=0.6, ha='center', xytext=(0, 3), textcoords='offset points')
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
    print(f"  Saved: {filename}")


# ─── Main Pipeline ────────────────────────────────────────────────────────────

def parse_args():
    parser = argparse.ArgumentParser(
        description="Bookshelf Seriation: embed, cluster, and seriate your library.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python bookshelf_seriation.py                              # default ensemble (LSA + Doc2Vec)
  python bookshelf_seriation.py --backend lmstudio           # neural embeddings via LM Studio
  python bookshelf_seriation.py --backend lmstudio --fuse-with-lsa
  python bookshelf_seriation.py --backend lsa                # fast, lightweight
  python bookshelf_seriation.py --model embeddinggemma-300m-GGUF --max-chars 6000
  python bookshelf_seriation.py --list-models                # show available LM Studio models
  python bookshelf_seriation.py --lmstudio-url http://192.168.10.75:1234/v1
        """,
    )
    parser.add_argument('--backend', choices=['lmstudio', 'doc2vec', 'lsa', 'ensemble'],
                        default='ensemble',
                        help='Embedding backend (default: ensemble = LSA + Doc2Vec)')
    parser.add_argument('--fuse-with-lsa', action='store_true',
                        help='When using lmstudio or doc2vec backend, also fuse with LSA embeddings')
    parser.add_argument('--model', default=EMBEDDING_MODEL,
                        help=f'LM Studio embedding model name (default: {EMBEDDING_MODEL})')
    parser.add_argument('--max-chars', type=int, default=MAX_EMBED_CHARS,
                        help=f'Max characters per chunk for neural models (default: {MAX_EMBED_CHARS}). '
                             'Set based on your model\'s max sequence length: '
                             'Jina v5 Nano (8192 tokens) → 24000-32000, '
                             'EmbeddingGemma 300m (2048 tokens) → 6000.')
    parser.add_argument('--lmstudio-url', default=LM_STUDIO_BASE_URL,
                        help=f'LM Studio API URL (default: {LM_STUDIO_BASE_URL})')
    parser.add_argument('--lmstudio-key', default=LM_STUDIO_API_KEY,
                        help='LM Studio API key')
    parser.add_argument('--epub-dir', default=EPUB_DIR,
                        help='Directory containing .epub files')
    parser.add_argument('--output-dir', default=OUTPUT_DIR,
                        help='Output directory for results and plots')
    parser.add_argument('--list-models', action='store_true',
                        help='List available LM Studio models and exit')
    parser.add_argument('--clear-embed-cache', action='store_true',
                        help='Clear the embedding cache before running')
    return parser.parse_args()


def main():
    args = parse_args()

    # Override globals from args
    epub_dir = args.epub_dir
    output_dir = args.output_dir
    os.makedirs(output_dir, exist_ok=True)

    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s",
                        datefmt="%H:%M:%S")

    # ── List models mode ──────────────────────────────────────────────
    if args.list_models:
        embedder = LMStudioEmbedder(base_url=args.lmstudio_url, api_key=args.lmstudio_key)
        models = embedder.list_models()
        if models:
            print("Available LM Studio models:")
            for m in models:
                print(f"  • {m}")
        else:
            print("Could not retrieve models. Is LM Studio running?")
        return

    # ── Clear cache mode ──────────────────────────────────────────────
    if args.clear_embed_cache:
        import glob
        files = glob.glob(os.path.join(EMBED_CACHE_DIR, "lms_*.pkl"))
        for f in files:
            os.remove(f)
        print(f"Cleared {len(files)} cached embeddings from {EMBED_CACHE_DIR}")

    print("=" * 70)
    print(f"📚  BOOKSHELF SERIATION — Backend: {args.backend.upper()}")
    if args.backend == 'lmstudio':
        print(f"    Model: {args.model}")
        print(f"    Max chars/chunk: {args.max_chars}")
    if args.fuse_with_lsa and args.backend not in ('lsa', 'ensemble'):
        print(f"    + LSA fusion enabled")
    print("=" * 70)

    # ── Parse EPUBs ──────────────────────────────────────────────────
    print("\n📖 Phase 1: Parsing EPUBs...")
    epub_files = sorted(Path(epub_dir).glob('*.epub'))
    print(f"Found {len(epub_files)} EPUB files\n")

    books = []
    for fp in epub_files:
        try:
            book = parse_epub(str(fp))
            books.append(book)
            print(f"  ✓ {book.short_title:35s}  {book.author[:30]:30s}  {book.word_count:>7,} words")
        except Exception as e:
            print(f"  ✗ {fp.name[:40]}: {e}")

    before = len(books)
    books = [b for b in books if b.word_count >= 500]
    if before != len(books):
        print(f"\n  Filtered out {before - len(books)} books with <500 words")
    print(f"\nSuccessfully parsed {len(books)} books")
    if len(books) < 3:
        print("Need at least 3 books. Exiting.")
        sys.exit(1)

    # ── Build Embeddings ─────────────────────────────────────────────
    print("\n🧮 Phase 2: Building embeddings...")
    book_terms = {}

    if args.backend == 'lmstudio':
        print(f"\n  [Neural] LM Studio ({args.model}):")
        embedder = LMStudioEmbedder(
            base_url=args.lmstudio_url, api_key=args.lmstudio_key,
            model=args.model, max_chars=args.max_chars,
        )
        if not embedder.test_connection():
            print("\n  Falling back to ensemble backend.")
            args.backend = 'ensemble'
        else:
            neural_emb = build_lmstudio_embeddings(books, embedder)
            if args.fuse_with_lsa:
                print("\n  [LSA] TF-IDF + SVD (for fusion):")
                lsa_emb, book_terms = build_lsa_embeddings(books)
                fused_emb = fuse_embeddings(neural_emb, lsa_emb)
                print(f"  Fused: {fused_emb.shape[1]} dims (neural + LSA)")
            else:
                fused_emb = neural_emb

    if args.backend == 'doc2vec':
        print("\n  [Doc2Vec]:")
        d2v_emb = build_doc2vec_embeddings(books)
        if args.fuse_with_lsa:
            print("\n  [LSA] TF-IDF + SVD (for fusion):")
            lsa_emb, book_terms = build_lsa_embeddings(books)
            fused_emb = fuse_embeddings(d2v_emb, lsa_emb)
            print(f"  Fused: {fused_emb.shape[1]} dims")
        else:
            fused_emb = d2v_emb

    elif args.backend == 'lsa':
        print("\n  [LSA] TF-IDF + SVD:")
        lsa_emb, book_terms = build_lsa_embeddings(books)
        fused_emb = lsa_emb

    elif args.backend == 'ensemble':
        print("\n  [A] TF-IDF + LSA:")
        lsa_emb, book_terms = build_lsa_embeddings(books)
        print("\n  [B] Doc2Vec:")
        d2v_emb = build_doc2vec_embeddings(books)
        print("\n  [C] Fusing (50/50 concat + normalize)...")
        fused_emb = fuse_embeddings(lsa_emb, d2v_emb)

    print(f"\n  Final embedding shape: {fused_emb.shape}")

    # ── Distance ─────────────────────────────────────────────────────
    print("\n📏 Phase 3: Distance matrix...")
    dist_matrix = compute_distance_matrix(fused_emb)

    print("\n  Nearest neighbors (top 3 each):")
    for i, book in enumerate(books):
        sorted_idx = np.argsort(dist_matrix[i])
        neighbors = [(books[j].short_title, dist_matrix[i, j]) for j in sorted_idx[1:4]]
        nb_str = ', '.join(f"{t} ({d:.3f})" for t, d in neighbors)
        print(f"    {book.short_title:35s} → {nb_str}")

    # ── Cluster ──────────────────────────────────────────────────────
    print("\n🔬 Phase 4: Clustering...")
    cluster_results = cluster_books(books, fused_emb, dist_matrix)

    print(f"\n  Hierarchical clusters (k={cluster_results['n_clusters']}):")
    for c in sorted(set(cluster_results['hier_labels'])):
        members = [books[i].short_title for i in range(len(books)) if cluster_results['hier_labels'][i] == c]
        print(f"    Cluster {c}: {', '.join(members)}")

    # ── Seriate ──────────────────────────────────────────────────────
    print("\n🔀 Phase 5: Seriation...")
    seriations = {}
    print("  Greedy NN...")
    seriations['Greedy NN'] = seriate_greedy_nn(dist_matrix)
    print("  Optimal Leaf Order...")
    seriations['Optimal Leaf Order'] = seriate_optimal_leaf(dist_matrix)
    print("  Spectral (Fiedler)...")
    seriations['Spectral'] = seriate_spectral(dist_matrix)
    print("  TSP 2-opt...")
    seriations['TSP 2-opt'] = seriate_tsp_2opt(dist_matrix, n_restarts=2)

    print("\n📊 Method comparison:")
    best_method = None
    best_cost = float('inf')
    for name, order in seriations.items():
        m = evaluate_seriation(order, dist_matrix)
        print(f"    {name:25s}  total={m['total_path_cost']:.4f}  mean_adj={m['mean_adj_dist']:.4f}  max_adj={m['max_adj_dist']:.4f}")
        if m['total_path_cost'] < best_cost:
            best_cost = m['total_path_cost']
            best_method = name

    print(f"\n  🏆 Best: {best_method} (total path cost: {best_cost:.4f})")
    best_order = seriations[best_method]
    boundaries = detect_cluster_boundaries(best_order, dist_matrix)

    # Print final shelf
    print("\n" + "=" * 70)
    print("📚 FINAL BOOKSHELF ORDER")
    print("=" * 70)
    section = 1
    print(f"\n  ── Section {section} ──")
    for pos, idx in enumerate(best_order):
        b = books[idx]
        cluster = cluster_results['hier_labels'][idx]
        print(f"    {pos+1:2d}. {b.short_title:35s}  [{b.author[:25]}]  (cluster {cluster})")
        if pos in boundaries and pos < len(best_order) - 1:
            adj_d = dist_matrix[best_order[pos], best_order[pos + 1]]
            section += 1
            print(f"         ─── gap (d={adj_d:.3f}) ───")
            print(f"  ── Section {section} ──")

    # ── Visualize ────────────────────────────────────────────────────
    print("\n🎨 Phase 6: Generating visualizations...")
    plot_dendrogram(books, cluster_results, os.path.join(output_dir, 'dendrogram.png'))
    plot_heatmap(books, dist_matrix, best_order, f'Seriated Distance Matrix ({best_method})',
                 os.path.join(output_dir, 'heatmap.png'))
    plot_umap(books, fused_emb, cluster_results['hier_labels'], best_order,
              os.path.join(output_dir, 'umap_2d.png'))
    plot_bookshelf_strip(books, best_order, cluster_results['hier_labels'], boundaries,
                         os.path.join(output_dir, 'bookshelf_strip.png'))
    plot_seriation_quality(books, dist_matrix, seriations, os.path.join(output_dir, 'seriation_quality.png'))

    # Deep UMAP visualizations (gracefully skipped if umap-learn not installed)
    if _try_import_umap() is not None:
        print("  Generating deep UMAP visualizations...")
        plot_dimensionality_analysis(fused_emb, dist_matrix, books,
                                     os.path.join(output_dir, 'dimensionality_analysis.png'))
        plot_3d_umap_panels(books, fused_emb, cluster_results['hier_labels'],
                            os.path.join(output_dir, 'umap_3d_panels.png'))
        plot_rgb_umap(books, fused_emb, best_order,
                      os.path.join(output_dir, 'umap_5d_rgb.png'))
        plot_splom(books, fused_emb, cluster_results['hier_labels'],
                   os.path.join(output_dir, 'umap_splom_4d.png'))
    else:
        print("  ⚠ Skipping deep UMAP plots (install umap-learn to enable)")

    # ── Save JSON + embeddings pickle ────────────────────────────────
    results = {
        'n_books': len(books),
        'backend': args.backend,
        'model': args.model if args.backend == 'lmstudio' else args.backend,
        'fused_with_lsa': args.fuse_with_lsa,
        'best_method': best_method,
        'n_clusters': cluster_results['n_clusters'],
        'shelf_order': [],
        'cluster_assignments': {},
        'distance_matrix': {'labels': [b.title for b in books], 'matrix': dist_matrix.tolist()},
        'method_scores': {},
    }

    section = 1
    for pos, idx in enumerate(best_order):
        b = books[idx]
        entry = {
            'position': pos + 1, 'title': b.title, 'author': b.author,
            'cluster': int(cluster_results['hier_labels'][idx]),
            'section': section,
            'top_terms': book_terms.get(b.book_id, []),
        }
        results['shelf_order'].append(entry)
        if pos in boundaries:
            section += 1

    for c in sorted(set(cluster_results['hier_labels'])):
        members = [books[i].title for i in range(len(books)) if cluster_results['hier_labels'][i] == c]
        results['cluster_assignments'][f'cluster_{c}'] = members

    for name, order in seriations.items():
        m = evaluate_seriation(order, dist_matrix)
        results['method_scores'][name] = {
            'total_path_cost': float(m['total_path_cost']),
            'mean_adj_dist': float(m['mean_adj_dist']),
        }

    with open(os.path.join(output_dir, 'results.json'), 'w') as f:
        json.dump(results, f, indent=2, default=str)
    print(f"  Saved: {os.path.join(output_dir, 'results.json')}")

    embed_cache = {
        'books': [(b.book_id, b.title, b.author, b.short_title, b.word_count) for b in books],
        'fused_emb': fused_emb,
        'dist_matrix': dist_matrix,
        'cluster_labels': list(cluster_results['hier_labels']),
        'best_order': best_order,
    }
    with open(os.path.join(output_dir, 'embeddings.pkl'), 'wb') as f:
        pickle.dump(embed_cache, f)
    print(f"  Saved: {os.path.join(output_dir, 'embeddings.pkl')}")

    print("\n" + "=" * 70)
    print("✅ DONE!")
    print("=" * 70)


if __name__ == '__main__':
    main()
