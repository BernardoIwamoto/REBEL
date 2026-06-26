import timm
for name in ["convnext_small.fb_in22k", "deit3_base_patch16_224.fb_in1k", "swin_small_patch4_window7_224.ms_in22k"]:
    model = timm.create_model(name, pretrained=False)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"{name}: {n_params:,} params ({n_params/1e6:.2f}M)")