import argparse
import json
import time
from pathlib import Path

import torch
from torch.profiler import ProfilerActivity, profile
from torch.utils.data import DataLoader, Subset

from src.dataset.registry import SUPPORTED_DATASETS, get_dataset_metadata, load_dataset_split
from src.utils.factory import GLOBAL_BACKBONE_DEFAULT, get_backbone, get_global_backbone
from src.utils.tracking import build_emissions_tracker


REPORTS_DIR = Path("Paths")


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--model-type",
        choices=["single", "global"],
        default="global",
        help="Escolhe entre backbone individual ou backbone global.",
    )
    parser.add_argument(
        "--backbone-name",
        default="resnet50_softcon",
        help="Nome do backbone individual quando --model-type=single.",
    )
    parser.add_argument(
        "--dataset",
        choices=SUPPORTED_DATASETS,
        default="eurosat",
        help="Dataset usado no benchmark.",
    )
    parser.add_argument(
        "--data-root",
        default=None,
        help="Root opcional do dataset.",
    )
    parser.add_argument(
        "--num-images",
        type=int,
        default=100,
        help="Numero de imagens a medir.",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=1,
        help="Batch size usado na inferencia.",
    )
    parser.add_argument(
        "--warmup-batches",
        type=int,
        default=10,
        help="Quantidade de batches de warmup antes da medicao.",
    )
    parser.add_argument(
        "--split",
        choices=["train", "val", "test"],
        default="test",
        help="Split do EuroSAT usado para benchmark.",
    )
    parser.add_argument(
        "--compile",
        action="store_true",
        help="Usa torch.compile no modelo antes do benchmark.",
    )
    parser.add_argument(
        "--use-codecarbon",
        action="store_true",
        help="Ativa CodeCarbon se a biblioteca estiver instalada.",
    )
    parser.add_argument(
        "--backbones",
        nargs="*",
        help="Lista opcional para o backbone global. Se vazio, usa GLOBAL_BACKBONE_DEFAULT.",
    )
    return parser.parse_args()


def load_dataset(dataset_name: str, split: str, num_images: int, root: str | None):
    dataset = load_dataset_split(dataset_name, split, root=root)

    num_images = min(num_images, len(dataset))
    indices = list(range(num_images))
    return Subset(dataset, indices)


def build_model(args, device):
    if args.model_type == "single":
        model = get_backbone(args.backbone_name)
        model_name = args.backbone_name
        backbone_names = [args.backbone_name]
    else:
        backbone_names = args.backbones or GLOBAL_BACKBONE_DEFAULT
        model = get_global_backbone(backbone_names)
        model_name = "__".join(backbone_names)

    model = model.to(device)
    model.eval()

    if args.compile:
        model = torch.compile(model)

    return model, model_name, backbone_names


def build_report_name(args, model_name, backbone_names):
    if args.model_type == "single":
        return model_name

    if backbone_names == GLOBAL_BACKBONE_DEFAULT:
        return "global_default_backbones"

    if len(backbone_names) >= 10:
        return "global_extended_backbones"

    return f"global_{len(backbone_names)}_backbones"


def run_benchmark(model, loader, device, warmup_batches: int, input_scale_divisor: float):
    warmup_limit = min(warmup_batches, len(loader))
    measured_batches = max(len(loader) - warmup_limit, 0)

    with torch.no_grad():
        for batch_idx, batch in enumerate(loader):
            x = batch["image"].float().to(device) / input_scale_divisor

            if device.type == "cuda":
                torch.cuda.synchronize()

            if batch_idx < warmup_limit:
                _ = model.forward_features(x)
                if device.type == "cuda":
                    torch.cuda.synchronize()
                continue

            start = time.perf_counter()
            _ = model.forward_features(x)
            if device.type == "cuda":
                torch.cuda.synchronize()
            end = time.perf_counter()

            yield end - start, x.shape[0], measured_batches


def measure_flops(model, batch_size: int, device, num_input_channels: int):
    dummy = torch.randn(batch_size, num_input_channels, 224, 224, device=device)

    with torch.no_grad():
        with profile(
            activities=[ProfilerActivity.CPU],
            record_shapes=False,
            profile_memory=False,
            with_flops=True,
        ) as prof:
            _ = model.forward_features(dummy)

    total_flops = sum(
        event.flops for event in prof.key_averages() if event.flops is not None
    )
    return int(total_flops)


def main():
    args = parse_args()
    REPORTS_DIR.mkdir(exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    metadata = get_dataset_metadata(args.dataset)
    dataset = load_dataset(args.dataset, args.split, args.num_images, args.data_root)
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False)

    model, model_name, backbone_names = build_model(args, device)
    report_model_name = build_report_name(args, model_name, backbone_names)
    flops = measure_flops(model, args.batch_size, device, metadata.num_input_channels)
    gflops = flops / 1e9

    tracker = build_emissions_tracker(
        enabled=args.use_codecarbon,
        output_dir=str(REPORTS_DIR),
        project_name=f"inference_{args.model_type}_{report_model_name}",
    )

    if tracker is not None:
        tracker.start()

    batch_times = []
    measured_images = 0
    measured_batches = 0

    print("Model type:", args.model_type)
    print("Model name:", model_name)
    print("Dataset:", args.dataset)
    print("Task:", metadata.task)
    print("Backbones:", ", ".join(backbone_names))
    print("Device:", device)
    print("Num images requested:", args.num_images)
    print("Batch size:", args.batch_size)
    print("Warmup batches:", args.warmup_batches)
    print("Input scale divisor:", metadata.input_scale_divisor)
    print("FLOPs per forward:", f"{flops:,}")
    print("GFLOPs per forward:", f"{gflops:.6f}")
    print("torch.compile:", args.compile)
    print("CodeCarbon:", tracker is not None)

    for elapsed, batch_size, measured_batches_total in run_benchmark(
        model=model,
        loader=loader,
        device=device,
        warmup_batches=args.warmup_batches,
        input_scale_divisor=metadata.input_scale_divisor,
    ):
        batch_times.append(elapsed)
        measured_images += batch_size
        measured_batches = measured_batches_total

    emissions = tracker.stop() if tracker is not None else None

    if not batch_times:
        raise RuntimeError(
            "Nenhum batch foi medido. Diminua --warmup-batches ou aumente --num-images."
        )

    total_time = sum(batch_times)
    avg_batch_time = total_time / len(batch_times)
    avg_image_time = total_time / measured_images
    throughput = measured_images / total_time

    report = {
        "model_type": args.model_type,
        "model_name": model_name,
        "report_model_name": report_model_name,
        "dataset_name": args.dataset,
        "dataset_task": metadata.task,
        "backbone_names": backbone_names,
        "device": str(device),
        "num_images_requested": args.num_images,
        "num_images_measured": measured_images,
        "batch_size": args.batch_size,
        "warmup_batches": args.warmup_batches,
        "measured_batches": measured_batches,
        "split": args.split,
        "flops_per_forward": flops,
        "gflops_per_forward": gflops,
        "torch_compile": args.compile,
        "codecarbon_enabled": tracker is not None,
        "emissions_kg_co2eq": emissions,
        "total_time_seconds": total_time,
        "avg_batch_time_seconds": avg_batch_time,
        "avg_image_time_seconds": avg_image_time,
        "avg_image_time_ms": avg_image_time * 1000.0,
        "throughput_images_per_second": throughput,
    }

    compile_suffix = "compiled" if args.compile else "eager"
    report_name = f"inference_{args.model_type}_{report_model_name}_{compile_suffix}_{args.num_images}imgs"
    report_json_path = REPORTS_DIR / f"{report_name}.json"
    report_txt_path = REPORTS_DIR / f"{report_name}.txt"

    with open(report_json_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    lines = [
        f"Model type: {report['model_type']}",
        f"Model name: {report['model_name']}",
        f"Dataset: {report['dataset_name']}",
        f"Dataset task: {report['dataset_task']}",
        f"Backbones: {', '.join(report['backbone_names'])}",
        f"Device: {report['device']}",
        f"Split: {report['split']}",
        f"Num images requested: {report['num_images_requested']}",
        f"Num images measured: {report['num_images_measured']}",
        f"Batch size: {report['batch_size']}",
        f"Warmup batches: {report['warmup_batches']}",
        f"Measured batches: {report['measured_batches']}",
        f"FLOPs per forward: {report['flops_per_forward']}",
        f"GFLOPs per forward: {report['gflops_per_forward']:.6f}",
        f"torch.compile: {report['torch_compile']}",
        f"CodeCarbon enabled: {report['codecarbon_enabled']}",
        f"Emissions (kg CO2eq): {report['emissions_kg_co2eq']}",
        "",
        f"Total time (s): {report['total_time_seconds']:.6f}",
        f"Average batch time (s): {report['avg_batch_time_seconds']:.6f}",
        f"Average image time (s): {report['avg_image_time_seconds']:.6f}",
        f"Average image time (ms): {report['avg_image_time_ms']:.3f}",
        f"Throughput (images/s): {report['throughput_images_per_second']:.3f}",
    ]

    with open(report_txt_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")

    print("\nBenchmark finished.")
    print(f"Average image time: {report['avg_image_time_ms']:.3f} ms")
    print(f"Throughput: {report['throughput_images_per_second']:.3f} images/s")
    print(f"JSON report: {report_json_path}")
    print(f"TXT report:  {report_txt_path}")


if __name__ == "__main__":
    main()
