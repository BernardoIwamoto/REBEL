import argparse

from src.dataset.registry import get_dataset_metadata, load_dataset_split


DEFAULT_DATASETS = ["eurosat_rgb", "cifar10", "flowers102", "gtsrb"]


def parse_args():
    parser = argparse.ArgumentParser(
        description="Baixa e valida os datasets RGB usados na nova etapa dos experimentos."
    )
    parser.add_argument(
        "--datasets",
        nargs="*",
        default=DEFAULT_DATASETS,
        help="Datasets RGB a preparar.",
    )
    parser.add_argument(
        "--image-size",
        type=int,
        default=224,
        help="Tamanho das imagens apos resize.",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    image_size = (args.image_size, args.image_size)

    for dataset_name in args.datasets:
        metadata = get_dataset_metadata(dataset_name)
        print(f"\n=== {dataset_name} ===")
        print(f"Task: {metadata.task}")
        print(f"Input channels: {metadata.num_input_channels}")
        print(f"Input scale divisor: {metadata.input_scale_divisor}")

        for split in ["train", "val", "test"]:
            dataset = load_dataset_split(dataset_name, split, image_size=image_size)
            sample = dataset[0]
            image = sample["image"]
            label = sample["label"]

            print(f"{split}:")
            print(f"  length: {len(dataset)}")
            print(f"  image shape: {tuple(image.shape)}")
            print(f"  label dtype: {label.dtype}")

    print("\nTodos os datasets RGB foram preparados e validados.")


if __name__ == "__main__":
    main()
