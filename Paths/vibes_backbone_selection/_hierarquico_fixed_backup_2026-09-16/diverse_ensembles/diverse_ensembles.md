# Diverse Lightweight Ensembles - Pretraining First

These ensembles are cumulative and greedy.
They are built in two steps:
1. Rank backbones by time to create a lightweight pool.
2. Inside that lightweight pool, add backbones that maximize diversity across pretraining, architecture, and family.

## ensemble_4_backbones

- Size: `4`
- Avg member time: `0.003702` seconds
- Max member time: `0.005945` seconds
- Avg member test acc (report only): `0.5772`
- Architecture groups: `coat_family, convnext, transformer_variant, vit`
- Pretraining groups: `imagenet1k, imagenet22k_ft_in1k, other`

| Backbone | Family | Architecture | Pretraining | Avg Time (s) | Max Time (s) | Avg Test Acc (report) |
| --- | --- | --- | --- | --- | --- | --- |
| xcit_nano_12_p16_384.fb_dist_in1k | xcit_nano_12_p16_384 | transformer_variant | imagenet1k | 0.003474 | 0.004918 | 0.6401 |
| vit_tiny_patch16_224.augreg_in21k_ft_in1k | vit_tiny_patch16_224 | vit | imagenet22k_ft_in1k | 0.003660 | 0.005356 | 0.7222 |
| convnextv2_atto.fcmae | convnextv2_atto | convnext | other | 0.004020 | 0.005945 | 0.2922 |
| coat_tiny.in1k | coat_tiny | coat_family | imagenet1k | 0.003654 | 0.005572 | 0.6546 |

## ensemble_5_backbones

- Size: `5`
- Avg member time: `0.003719` seconds
- Max member time: `0.005945` seconds
- Avg member test acc (report only): `0.5938`
- Architecture groups: `coat_family, convnext, other, transformer_variant, vit`
- Pretraining groups: `imagenet1k, imagenet22k_ft_in1k, other`

| Backbone | Family | Architecture | Pretraining | Avg Time (s) | Max Time (s) | Avg Test Acc (report) |
| --- | --- | --- | --- | --- | --- | --- |
| xcit_nano_12_p16_384.fb_dist_in1k | xcit_nano_12_p16_384 | transformer_variant | imagenet1k | 0.003474 | 0.004918 | 0.6401 |
| vit_tiny_patch16_224.augreg_in21k_ft_in1k | vit_tiny_patch16_224 | vit | imagenet22k_ft_in1k | 0.003660 | 0.005356 | 0.7222 |
| convnextv2_atto.fcmae | convnextv2_atto | convnext | other | 0.004020 | 0.005945 | 0.2922 |
| coat_tiny.in1k | coat_tiny | coat_family | imagenet1k | 0.003654 | 0.005572 | 0.6546 |
| efficientformerv2_s0.snap_dist_in1k | efficientformerv2_s0 | other | imagenet1k | 0.003786 | 0.005276 | 0.6599 |

## ensemble_6_backbones

- Size: `6`
- Avg member time: `0.003745` seconds
- Max member time: `0.005945` seconds
- Avg member test acc (report only): `0.5990`
- Architecture groups: `coat_family, convnext, mlp, other, transformer_variant, vit`
- Pretraining groups: `imagenet1k, imagenet22k_ft_in1k, other`

| Backbone | Family | Architecture | Pretraining | Avg Time (s) | Max Time (s) | Avg Test Acc (report) |
| --- | --- | --- | --- | --- | --- | --- |
| xcit_nano_12_p16_384.fb_dist_in1k | xcit_nano_12_p16_384 | transformer_variant | imagenet1k | 0.003474 | 0.004918 | 0.6401 |
| vit_tiny_patch16_224.augreg_in21k_ft_in1k | vit_tiny_patch16_224 | vit | imagenet22k_ft_in1k | 0.003660 | 0.005356 | 0.7222 |
| convnextv2_atto.fcmae | convnextv2_atto | convnext | other | 0.004020 | 0.005945 | 0.2922 |
| coat_tiny.in1k | coat_tiny | coat_family | imagenet1k | 0.003654 | 0.005572 | 0.6546 |
| efficientformerv2_s0.snap_dist_in1k | efficientformerv2_s0 | other | imagenet1k | 0.003786 | 0.005276 | 0.6599 |
| gmlp_s16_224.ra3_in1k | gmlp_s16_224 | mlp | imagenet1k | 0.003877 | 0.005677 | 0.6250 |

## ensemble_7_backbones

- Size: `7`
- Avg member time: `0.003754` seconds
- Max member time: `0.005945` seconds
- Avg member test acc (report only): `0.6103`
- Architecture groups: `coat_family, convnext, mlp, other, transformer_variant, vit`
- Pretraining groups: `imagenet1k, imagenet22k, imagenet22k_ft_in1k, other`

| Backbone | Family | Architecture | Pretraining | Avg Time (s) | Max Time (s) | Avg Test Acc (report) |
| --- | --- | --- | --- | --- | --- | --- |
| xcit_nano_12_p16_384.fb_dist_in1k | xcit_nano_12_p16_384 | transformer_variant | imagenet1k | 0.003474 | 0.004918 | 0.6401 |
| vit_tiny_patch16_224.augreg_in21k_ft_in1k | vit_tiny_patch16_224 | vit | imagenet22k_ft_in1k | 0.003660 | 0.005356 | 0.7222 |
| convnextv2_atto.fcmae | convnextv2_atto | convnext | other | 0.004020 | 0.005945 | 0.2922 |
| coat_tiny.in1k | coat_tiny | coat_family | imagenet1k | 0.003654 | 0.005572 | 0.6546 |
| efficientformerv2_s0.snap_dist_in1k | efficientformerv2_s0 | other | imagenet1k | 0.003786 | 0.005276 | 0.6599 |
| gmlp_s16_224.ra3_in1k | gmlp_s16_224 | mlp | imagenet1k | 0.003877 | 0.005677 | 0.6250 |
| eva02_tiny_patch14_224.mim_in22k | eva02_tiny_patch14_224 | vit | imagenet22k | 0.003808 | 0.005437 | 0.6785 |

## ensemble_8_backbones

- Size: `8`
- Avg member time: `0.003721` seconds
- Max member time: `0.005945` seconds
- Avg member test acc (report only): `0.6139`
- Architecture groups: `coat_family, convnext, mlp, other, transformer_variant, vit`
- Pretraining groups: `imagenet1k, imagenet22k, imagenet22k_ft_in1k, other`

| Backbone | Family | Architecture | Pretraining | Avg Time (s) | Max Time (s) | Avg Test Acc (report) |
| --- | --- | --- | --- | --- | --- | --- |
| xcit_nano_12_p16_384.fb_dist_in1k | xcit_nano_12_p16_384 | transformer_variant | imagenet1k | 0.003474 | 0.004918 | 0.6401 |
| vit_tiny_patch16_224.augreg_in21k_ft_in1k | vit_tiny_patch16_224 | vit | imagenet22k_ft_in1k | 0.003660 | 0.005356 | 0.7222 |
| convnextv2_atto.fcmae | convnextv2_atto | convnext | other | 0.004020 | 0.005945 | 0.2922 |
| coat_tiny.in1k | coat_tiny | coat_family | imagenet1k | 0.003654 | 0.005572 | 0.6546 |
| efficientformerv2_s0.snap_dist_in1k | efficientformerv2_s0 | other | imagenet1k | 0.003786 | 0.005276 | 0.6599 |
| gmlp_s16_224.ra3_in1k | gmlp_s16_224 | mlp | imagenet1k | 0.003877 | 0.005677 | 0.6250 |
| eva02_tiny_patch14_224.mim_in22k | eva02_tiny_patch14_224 | vit | imagenet22k | 0.003808 | 0.005437 | 0.6785 |
| xcit_nano_12_p16_224.fb_in1k | xcit_nano_12_p16_224 | transformer_variant | imagenet1k | 0.003488 | 0.005154 | 0.6388 |

## ensemble_9_backbones

- Size: `9`
- Avg member time: `0.003734` seconds
- Max member time: `0.005945` seconds
- Avg member test acc (report only): `0.6200`
- Architecture groups: `coat_family, convnext, mlp, other, transformer_variant, vit`
- Pretraining groups: `imagenet1k, imagenet22k, imagenet22k_ft_in1k, other`

| Backbone | Family | Architecture | Pretraining | Avg Time (s) | Max Time (s) | Avg Test Acc (report) |
| --- | --- | --- | --- | --- | --- | --- |
| xcit_nano_12_p16_384.fb_dist_in1k | xcit_nano_12_p16_384 | transformer_variant | imagenet1k | 0.003474 | 0.004918 | 0.6401 |
| vit_tiny_patch16_224.augreg_in21k_ft_in1k | vit_tiny_patch16_224 | vit | imagenet22k_ft_in1k | 0.003660 | 0.005356 | 0.7222 |
| convnextv2_atto.fcmae | convnextv2_atto | convnext | other | 0.004020 | 0.005945 | 0.2922 |
| coat_tiny.in1k | coat_tiny | coat_family | imagenet1k | 0.003654 | 0.005572 | 0.6546 |
| efficientformerv2_s0.snap_dist_in1k | efficientformerv2_s0 | other | imagenet1k | 0.003786 | 0.005276 | 0.6599 |
| gmlp_s16_224.ra3_in1k | gmlp_s16_224 | mlp | imagenet1k | 0.003877 | 0.005677 | 0.6250 |
| eva02_tiny_patch14_224.mim_in22k | eva02_tiny_patch14_224 | vit | imagenet22k | 0.003808 | 0.005437 | 0.6785 |
| xcit_nano_12_p16_224.fb_in1k | xcit_nano_12_p16_224 | transformer_variant | imagenet1k | 0.003488 | 0.005154 | 0.6388 |
| coat_mini.in1k | coat_mini | coat_family | imagenet1k | 0.003836 | 0.005625 | 0.6685 |

## ensemble_10_backbones

- Size: `10`
- Avg member time: `0.003745` seconds
- Max member time: `0.005945` seconds
- Avg member test acc (report only): `0.6198`
- Architecture groups: `coat_family, convnext, mlp, other, transformer_variant, vit`
- Pretraining groups: `imagenet1k, imagenet22k, imagenet22k_ft_in1k, other`

| Backbone | Family | Architecture | Pretraining | Avg Time (s) | Max Time (s) | Avg Test Acc (report) |
| --- | --- | --- | --- | --- | --- | --- |
| xcit_nano_12_p16_384.fb_dist_in1k | xcit_nano_12_p16_384 | transformer_variant | imagenet1k | 0.003474 | 0.004918 | 0.6401 |
| vit_tiny_patch16_224.augreg_in21k_ft_in1k | vit_tiny_patch16_224 | vit | imagenet22k_ft_in1k | 0.003660 | 0.005356 | 0.7222 |
| convnextv2_atto.fcmae | convnextv2_atto | convnext | other | 0.004020 | 0.005945 | 0.2922 |
| coat_tiny.in1k | coat_tiny | coat_family | imagenet1k | 0.003654 | 0.005572 | 0.6546 |
| efficientformerv2_s0.snap_dist_in1k | efficientformerv2_s0 | other | imagenet1k | 0.003786 | 0.005276 | 0.6599 |
| gmlp_s16_224.ra3_in1k | gmlp_s16_224 | mlp | imagenet1k | 0.003877 | 0.005677 | 0.6250 |
| eva02_tiny_patch14_224.mim_in22k | eva02_tiny_patch14_224 | vit | imagenet22k | 0.003808 | 0.005437 | 0.6785 |
| xcit_nano_12_p16_224.fb_in1k | xcit_nano_12_p16_224 | transformer_variant | imagenet1k | 0.003488 | 0.005154 | 0.6388 |
| coat_mini.in1k | coat_mini | coat_family | imagenet1k | 0.003836 | 0.005625 | 0.6685 |
| dla46_c.in1k | dla46_c | other | imagenet1k | 0.003852 | 0.005655 | 0.6180 |

