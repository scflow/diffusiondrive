import argparse

from config import KMEANS_ANCHOR_PATH, KMEANS_K, KMEANS_MAX_ITERS
from data import generate_kmeans_anchors, load_nuscenes


def main():
    parser = argparse.ArgumentParser(description="Generate k-means anchor bank from nuScenes")
    parser.add_argument("--out", default=KMEANS_ANCHOR_PATH, help="output .npy path")
    parser.add_argument("--clusters", type=int, default=KMEANS_K, help="number of anchors")
    parser.add_argument("--max-iters", type=int, default=KMEANS_MAX_ITERS, help="kmeans iters")
    parser.add_argument("--max-samples", type=int, default=0, help="limit sequences (0=all)")
    parser.add_argument("--seed", type=int, default=7)
    args = parser.parse_args()

    nusc = load_nuscenes()
    out_path = generate_kmeans_anchors(
        nusc,
        args.out,
        clusters=args.clusters,
        max_iters=args.max_iters,
        max_samples=args.max_samples,
        seed=args.seed,
    )
    print(f"saved anchors: {out_path} | clusters={args.clusters}")


if __name__ == "__main__":
    main()
