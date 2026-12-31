
import argparse
from dataset.config import DEBUG_CONFIG, DATA_CONFIG
from dataset.create_dataset import create_dataset


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", default="data/graphs")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--debug", action="store_true")
    args = parser.parse_args()

    create_dataset(DEBUG_CONFIG if args.debug else DATA_CONFIG, args.data_dir, args.seed)
