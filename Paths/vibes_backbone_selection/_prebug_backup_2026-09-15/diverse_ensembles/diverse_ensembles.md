# Diverse Lightweight Ensembles

These ensembles are cumulative and greedy.
They are built in two steps:
1. Rank backbones by time to create a lightweight pool.
2. Inside that lightweight pool, add backbones that maximize diversity across architecture, pretraining, and family.

## ensemble_4_backbones

- Size: `4`
- Avg member time: `0.003721` seconds
- Max member time: `0.005945` seconds
- Avg member test acc (report only): `0.5762`
- Architecture groups: `coat_family, convnext, transformer_variant, vit`
- Pretraining groups: `imagenet1k, other`

| Backbone | Family | Architecture | Pretraining | Avg Time (s) | Max Time (s) | Avg Test Acc (report) |
| --- | --- | --- | --- | --- | --- | --- |
| xcit_nano_12_p16_384.fb_dist_in1k | xcit_nano_12_p16_384 | transformer_variant | imagenet1k | 0.003474 | 0.004918 | 0.6401 |
| vit_tiny_patch16_224.augreg_in21k | vit_tiny_patch16_224 | vit | other | 0.003736 | 0.005434 | 0.7179 |
| coat_tiny.in1k | coat_tiny | coat_family | imagenet1k | 0.003654 | 0.005572 | 0.6546 |
| convnextv2_atto.fcmae | convnextv2_atto | convnext | other | 0.004020 | 0.005945 | 0.2922 |

## ensemble_5_backbones

- Size: `5`
- Avg member time: `0.003734` seconds
- Max member time: `0.005945` seconds
- Avg member test acc (report only): `0.5929`
- Architecture groups: `coat_family, convnext, other, transformer_variant, vit`
- Pretraining groups: `imagenet1k, other`

| Backbone | Family | Architecture | Pretraining | Avg Time (s) | Max Time (s) | Avg Test Acc (report) |
| --- | --- | --- | --- | --- | --- | --- |
| xcit_nano_12_p16_384.fb_dist_in1k | xcit_nano_12_p16_384 | transformer_variant | imagenet1k | 0.003474 | 0.004918 | 0.6401 |
| vit_tiny_patch16_224.augreg_in21k | vit_tiny_patch16_224 | vit | other | 0.003736 | 0.005434 | 0.7179 |
| coat_tiny.in1k | coat_tiny | coat_family | imagenet1k | 0.003654 | 0.005572 | 0.6546 |
| convnextv2_atto.fcmae | convnextv2_atto | convnext | other | 0.004020 | 0.005945 | 0.2922 |
| efficientformerv2_s0.snap_dist_in1k | efficientformerv2_s0 | other | imagenet1k | 0.003786 | 0.005276 | 0.6599 |

## ensemble_6_backbones

- Size: `6`
- Avg member time: `0.003758` seconds
- Max member time: `0.005945` seconds
- Avg member test acc (report only): `0.5983`
- Architecture groups: `coat_family, convnext, mlp, other, transformer_variant, vit`
- Pretraining groups: `imagenet1k, other`

| Backbone | Family | Architecture | Pretraining | Avg Time (s) | Max Time (s) | Avg Test Acc (report) |
| --- | --- | --- | --- | --- | --- | --- |
| xcit_nano_12_p16_384.fb_dist_in1k | xcit_nano_12_p16_384 | transformer_variant | imagenet1k | 0.003474 | 0.004918 | 0.6401 |
| vit_tiny_patch16_224.augreg_in21k | vit_tiny_patch16_224 | vit | other | 0.003736 | 0.005434 | 0.7179 |
| coat_tiny.in1k | coat_tiny | coat_family | imagenet1k | 0.003654 | 0.005572 | 0.6546 |
| convnextv2_atto.fcmae | convnextv2_atto | convnext | other | 0.004020 | 0.005945 | 0.2922 |
| efficientformerv2_s0.snap_dist_in1k | efficientformerv2_s0 | other | imagenet1k | 0.003786 | 0.005276 | 0.6599 |
| gmlp_s16_224.ra3_in1k | gmlp_s16_224 | mlp | imagenet1k | 0.003877 | 0.005677 | 0.6250 |

## ensemble_7_backbones

- Size: `7`
- Avg member time: `0.003765` seconds
- Max member time: `0.005945` seconds
- Avg member test acc (report only): `0.6097`
- Architecture groups: `coat_family, convnext, mlp, other, transformer_variant, vit`
- Pretraining groups: `imagenet1k, imagenet22k, other`

| Backbone | Family | Architecture | Pretraining | Avg Time (s) | Max Time (s) | Avg Test Acc (report) |
| --- | --- | --- | --- | --- | --- | --- |
| xcit_nano_12_p16_384.fb_dist_in1k | xcit_nano_12_p16_384 | transformer_variant | imagenet1k | 0.003474 | 0.004918 | 0.6401 |
| vit_tiny_patch16_224.augreg_in21k | vit_tiny_patch16_224 | vit | other | 0.003736 | 0.005434 | 0.7179 |
| coat_tiny.in1k | coat_tiny | coat_family | imagenet1k | 0.003654 | 0.005572 | 0.6546 |
| convnextv2_atto.fcmae | convnextv2_atto | convnext | other | 0.004020 | 0.005945 | 0.2922 |
| efficientformerv2_s0.snap_dist_in1k | efficientformerv2_s0 | other | imagenet1k | 0.003786 | 0.005276 | 0.6599 |
| gmlp_s16_224.ra3_in1k | gmlp_s16_224 | mlp | imagenet1k | 0.003877 | 0.005677 | 0.6250 |
| eva02_tiny_patch14_224.mim_in22k | eva02_tiny_patch14_224 | vit | imagenet22k | 0.003808 | 0.005437 | 0.6785 |

## ensemble_8_backbones

- Size: `8`
- Avg member time: `0.003730` seconds
- Max member time: `0.005945` seconds
- Avg member test acc (report only): `0.6134`
- Architecture groups: `coat_family, convnext, mlp, other, transformer_variant, vit`
- Pretraining groups: `imagenet1k, imagenet22k, other`

| Backbone | Family | Architecture | Pretraining | Avg Time (s) | Max Time (s) | Avg Test Acc (report) |
| --- | --- | --- | --- | --- | --- | --- |
| xcit_nano_12_p16_384.fb_dist_in1k | xcit_nano_12_p16_384 | transformer_variant | imagenet1k | 0.003474 | 0.004918 | 0.6401 |
| vit_tiny_patch16_224.augreg_in21k | vit_tiny_patch16_224 | vit | other | 0.003736 | 0.005434 | 0.7179 |
| coat_tiny.in1k | coat_tiny | coat_family | imagenet1k | 0.003654 | 0.005572 | 0.6546 |
| convnextv2_atto.fcmae | convnextv2_atto | convnext | other | 0.004020 | 0.005945 | 0.2922 |
| efficientformerv2_s0.snap_dist_in1k | efficientformerv2_s0 | other | imagenet1k | 0.003786 | 0.005276 | 0.6599 |
| gmlp_s16_224.ra3_in1k | gmlp_s16_224 | mlp | imagenet1k | 0.003877 | 0.005677 | 0.6250 |
| eva02_tiny_patch14_224.mim_in22k | eva02_tiny_patch14_224 | vit | imagenet22k | 0.003808 | 0.005437 | 0.6785 |
| xcit_nano_12_p16_224.fb_in1k | xcit_nano_12_p16_224 | transformer_variant | imagenet1k | 0.003488 | 0.005154 | 0.6388 |

## ensemble_9_backbones

- Size: `9`
- Avg member time: `0.003742` seconds
- Max member time: `0.005945` seconds
- Avg member test acc (report only): `0.6195`
- Architecture groups: `coat_family, convnext, mlp, other, transformer_variant, vit`
- Pretraining groups: `imagenet1k, imagenet22k, other`

| Backbone | Family | Architecture | Pretraining | Avg Time (s) | Max Time (s) | Avg Test Acc (report) |
| --- | --- | --- | --- | --- | --- | --- |
| xcit_nano_12_p16_384.fb_dist_in1k | xcit_nano_12_p16_384 | transformer_variant | imagenet1k | 0.003474 | 0.004918 | 0.6401 |
| vit_tiny_patch16_224.augreg_in21k | vit_tiny_patch16_224 | vit | other | 0.003736 | 0.005434 | 0.7179 |
| coat_tiny.in1k | coat_tiny | coat_family | imagenet1k | 0.003654 | 0.005572 | 0.6546 |
| convnextv2_atto.fcmae | convnextv2_atto | convnext | other | 0.004020 | 0.005945 | 0.2922 |
| efficientformerv2_s0.snap_dist_in1k | efficientformerv2_s0 | other | imagenet1k | 0.003786 | 0.005276 | 0.6599 |
| gmlp_s16_224.ra3_in1k | gmlp_s16_224 | mlp | imagenet1k | 0.003877 | 0.005677 | 0.6250 |
| eva02_tiny_patch14_224.mim_in22k | eva02_tiny_patch14_224 | vit | imagenet22k | 0.003808 | 0.005437 | 0.6785 |
| xcit_nano_12_p16_224.fb_in1k | xcit_nano_12_p16_224 | transformer_variant | imagenet1k | 0.003488 | 0.005154 | 0.6388 |
| coat_mini.in1k | coat_mini | coat_family | imagenet1k | 0.003836 | 0.005625 | 0.6685 |

## ensemble_10_backbones

- Size: `10`
- Avg member time: `0.003753` seconds
- Max member time: `0.005945` seconds
- Avg member test acc (report only): `0.6193`
- Architecture groups: `coat_family, convnext, mlp, other, transformer_variant, vit`
- Pretraining groups: `imagenet1k, imagenet22k, other`

| Backbone | Family | Architecture | Pretraining | Avg Time (s) | Max Time (s) | Avg Test Acc (report) |
| --- | --- | --- | --- | --- | --- | --- |
| xcit_nano_12_p16_384.fb_dist_in1k | xcit_nano_12_p16_384 | transformer_variant | imagenet1k | 0.003474 | 0.004918 | 0.6401 |
| vit_tiny_patch16_224.augreg_in21k | vit_tiny_patch16_224 | vit | other | 0.003736 | 0.005434 | 0.7179 |
| coat_tiny.in1k | coat_tiny | coat_family | imagenet1k | 0.003654 | 0.005572 | 0.6546 |
| convnextv2_atto.fcmae | convnextv2_atto | convnext | other | 0.004020 | 0.005945 | 0.2922 |
| efficientformerv2_s0.snap_dist_in1k | efficientformerv2_s0 | other | imagenet1k | 0.003786 | 0.005276 | 0.6599 |
| gmlp_s16_224.ra3_in1k | gmlp_s16_224 | mlp | imagenet1k | 0.003877 | 0.005677 | 0.6250 |
| eva02_tiny_patch14_224.mim_in22k | eva02_tiny_patch14_224 | vit | imagenet22k | 0.003808 | 0.005437 | 0.6785 |
| xcit_nano_12_p16_224.fb_in1k | xcit_nano_12_p16_224 | transformer_variant | imagenet1k | 0.003488 | 0.005154 | 0.6388 |
| coat_mini.in1k | coat_mini | coat_family | imagenet1k | 0.003836 | 0.005625 | 0.6685 |
| dla46_c.in1k | dla46_c | other | imagenet1k | 0.003852 | 0.005655 | 0.6180 |

