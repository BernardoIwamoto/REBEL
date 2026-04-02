from src.utils.factory import get_backbone

nomes = [
    "resnet50_softcon",
    "vit_14_small_dino_softcon",
    "vit_14_base_dino_softcon",
    "vit_14_huge_mae",
    "vit_14_huge_fgmae",
    "vit_16_large_fgmae",
]

total = 0
for nome in nomes:
    backbone = get_backbone(nome)
    params = sum(p.numel() for p in backbone.parameters())
    print(f"{nome}: {params:,} params")
    total += params

print(f"\nTotal agregado: {total:,} params")