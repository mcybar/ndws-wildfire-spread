"""Download the pinned NDWS mirror used in this release (no conversion)."""
import argparse
from huggingface_hub import snapshot_download

REVISION = 'aca7cf3a58ad52d81c1b91c202143eb180f7938c'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', default='data/raw_hf')
    args = parser.parse_args()
    snapshot_download('TheRootOf3/next-day-wildfire-spread', repo_type='dataset',
                      revision=REVISION, local_dir=args.out)


if __name__ == '__main__':
    main()
