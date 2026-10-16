# Diverse Lightweight Ensembles - Pretraining First

These ensembles are cumulative and greedy.
They are built in two steps:
1. Rank backbones by time to create a lightweight pool.
2. Inside that lightweight pool, add backbones that maximize diversity across pretraining, architecture, and family.

## pretraining_first_ensemble_4_backbones

- Size: `4`
- Avg member time: `0.003710` seconds
- Max member time: `0.005802` seconds
- Avg member test acc (report only): `0.6688`
- Architecture groups: `transformer_variant, vit`
- Pretraining groups: `imagenet1k, imagenet22k, imagenet22k_ft_in1k, other`

| Backbone | Family | Architecture | Pretraining | Avg Time (s) | Max Time (s) | Avg Test Acc (report) |
| --- | --- | --- | --- | --- | --- | --- |
| xcit_nano_12_p16_384.fb_dist_in1k | xcit_nano_12_p16_384 | transformer_variant | imagenet1k | 0.003474 | 0.004918 | 0.6401 |
| vit_tiny_patch16_224.augreg_in21k | vit_tiny_patch16_224 | vit | other | 0.003736 | 0.005434 | 0.7179 |
| eva02_tiny_patch14_224.mim_in22k | eva02_tiny_patch14_224 | vit | imagenet22k | 0.003808 | 0.005437 | 0.6785 |
| eva02_tiny_patch14_336.mim_in22k_ft_in1k | eva02_tiny_patch14_336 | vit | imagenet22k_ft_in1k | 0.003823 | 0.005802 | 0.6388 |

## pretraining_first_ensemble_5_backbones

- Size: `5`
- Avg member time: `0.003699` seconds
- Max member time: `0.005802` seconds
- Avg member test acc (report only): `0.6660`
- Architecture groups: `coat_family, transformer_variant, vit`
- Pretraining groups: `imagenet1k, imagenet22k, imagenet22k_ft_in1k, other`

| Backbone | Family | Architecture | Pretraining | Avg Time (s) | Max Time (s) | Avg Test Acc (report) |
| --- | --- | --- | --- | --- | --- | --- |
| xcit_nano_12_p16_384.fb_dist_in1k | xcit_nano_12_p16_384 | transformer_variant | imagenet1k | 0.003474 | 0.004918 | 0.6401 |
| vit_tiny_patch16_224.augreg_in21k | vit_tiny_patch16_224 | vit | other | 0.003736 | 0.005434 | 0.7179 |
| eva02_tiny_patch14_224.mim_in22k | eva02_tiny_patch14_224 | vit | imagenet22k | 0.003808 | 0.005437 | 0.6785 |
| eva02_tiny_patch14_336.mim_in22k_ft_in1k | eva02_tiny_patch14_336 | vit | imagenet22k_ft_in1k | 0.003823 | 0.005802 | 0.6388 |
| coat_tiny.in1k | coat_tiny | coat_family | imagenet1k | 0.003654 | 0.005572 | 0.6546 |

## pretraining_first_ensemble_6_backbones

- Size: `6`
- Avg member time: `0.003752` seconds
- Max member time: `0.005945` seconds
- Avg member test acc (report only): `0.6037`
- Architecture groups: `coat_family, convnext, transformer_variant, vit`
- Pretraining groups: `imagenet1k, imagenet22k, imagenet22k_ft_in1k, other`

| Backbone | Family | Architecture | Pretraining | Avg Time (s) | Max Time (s) | Avg Test Acc (report) |
| --- | --- | --- | --- | --- | --- | --- |
| xcit_nano_12_p16_384.fb_dist_in1k | xcit_nano_12_p16_384 | transformer_variant | imagenet1k | 0.003474 | 0.004918 | 0.6401 |
| vit_tiny_patch16_224.augreg_in21k | vit_tiny_patch16_224 | vit | other | 0.003736 | 0.005434 | 0.7179 |
| eva02_tiny_patch14_224.mim_in22k | eva02_tiny_patch14_224 | vit | imagenet22k | 0.003808 | 0.005437 | 0.6785 |
| eva02_tiny_patch14_336.mim_in22k_ft_in1k | eva02_tiny_patch14_336 | vit | imagenet22k_ft_in1k | 0.003823 | 0.005802 | 0.6388 |
| coat_tiny.in1k | coat_tiny | coat_family | imagenet1k | 0.003654 | 0.005572 | 0.6546 |
| convnextv2_atto.fcmae | convnextv2_atto | convnext | other | 0.004020 | 0.005945 | 0.2922 |

## pretraining_first_ensemble_7_backbones

- Size: `7`
- Avg member time: `0.003805` seconds
- Max member time: `0.006197` seconds
- Avg member test acc (report only): `0.6201`
- Architecture groups: `coat_family, convnext, transformer_variant, vit`
- Pretraining groups: `imagenet1k, imagenet22k, imagenet22k_ft_in1k, other`

| Backbone | Family | Architecture | Pretraining | Avg Time (s) | Max Time (s) | Avg Test Acc (report) |
| --- | --- | --- | --- | --- | --- | --- |
| xcit_nano_12_p16_384.fb_dist_in1k | xcit_nano_12_p16_384 | transformer_variant | imagenet1k | 0.003474 | 0.004918 | 0.6401 |
| vit_tiny_patch16_224.augreg_in21k | vit_tiny_patch16_224 | vit | other | 0.003736 | 0.005434 | 0.7179 |
| eva02_tiny_patch14_224.mim_in22k | eva02_tiny_patch14_224 | vit | imagenet22k | 0.003808 | 0.005437 | 0.6785 |
| eva02_tiny_patch14_336.mim_in22k_ft_in1k | eva02_tiny_patch14_336 | vit | imagenet22k_ft_in1k | 0.003823 | 0.005802 | 0.6388 |
| coat_tiny.in1k | coat_tiny | coat_family | imagenet1k | 0.003654 | 0.005572 | 0.6546 |
| convnextv2_atto.fcmae | convnextv2_atto | convnext | other | 0.004020 | 0.005945 | 0.2922 |
| deit3_small_patch16_224.fb_in22k_ft_in1k | deit3_small_patch16_224 | vit | imagenet22k_ft_in1k | 0.004122 | 0.006197 | 0.7189 |

## pretraining_first_ensemble_8_backbones

- Size: `8`
- Avg member time: `0.003803` seconds
- Max member time: `0.006197` seconds
- Avg member test acc (report only): `0.6251`
- Architecture groups: `coat_family, convnext, other, transformer_variant, vit`
- Pretraining groups: `imagenet1k, imagenet22k, imagenet22k_ft_in1k, other`

| Backbone | Family | Architecture | Pretraining | Avg Time (s) | Max Time (s) | Avg Test Acc (report) |
| --- | --- | --- | --- | --- | --- | --- |
| xcit_nano_12_p16_384.fb_dist_in1k | xcit_nano_12_p16_384 | transformer_variant | imagenet1k | 0.003474 | 0.004918 | 0.6401 |
| vit_tiny_patch16_224.augreg_in21k | vit_tiny_patch16_224 | vit | other | 0.003736 | 0.005434 | 0.7179 |
| eva02_tiny_patch14_224.mim_in22k | eva02_tiny_patch14_224 | vit | imagenet22k | 0.003808 | 0.005437 | 0.6785 |
| eva02_tiny_patch14_336.mim_in22k_ft_in1k | eva02_tiny_patch14_336 | vit | imagenet22k_ft_in1k | 0.003823 | 0.005802 | 0.6388 |
| coat_tiny.in1k | coat_tiny | coat_family | imagenet1k | 0.003654 | 0.005572 | 0.6546 |
| convnextv2_atto.fcmae | convnextv2_atto | convnext | other | 0.004020 | 0.005945 | 0.2922 |
| deit3_small_patch16_224.fb_in22k_ft_in1k | deit3_small_patch16_224 | vit | imagenet22k_ft_in1k | 0.004122 | 0.006197 | 0.7189 |
| efficientformerv2_s0.snap_dist_in1k | efficientformerv2_s0 | other | imagenet1k | 0.003786 | 0.005276 | 0.6599 |

## pretraining_first_ensemble_9_backbones

- Size: `9`
- Avg member time: `0.003843` seconds
- Max member time: `0.007490` seconds
- Avg member test acc (report only): `0.6328`
- Architecture groups: `coat_family, convnext, other, transformer_variant, vit`
- Pretraining groups: `imagenet1k, imagenet22k, imagenet22k_ft_in1k, other`

| Backbone | Family | Architecture | Pretraining | Avg Time (s) | Max Time (s) | Avg Test Acc (report) |
| --- | --- | --- | --- | --- | --- | --- |
| xcit_nano_12_p16_384.fb_dist_in1k | xcit_nano_12_p16_384 | transformer_variant | imagenet1k | 0.003474 | 0.004918 | 0.6401 |
| vit_tiny_patch16_224.augreg_in21k | vit_tiny_patch16_224 | vit | other | 0.003736 | 0.005434 | 0.7179 |
| eva02_tiny_patch14_224.mim_in22k | eva02_tiny_patch14_224 | vit | imagenet22k | 0.003808 | 0.005437 | 0.6785 |
| eva02_tiny_patch14_336.mim_in22k_ft_in1k | eva02_tiny_patch14_336 | vit | imagenet22k_ft_in1k | 0.003823 | 0.005802 | 0.6388 |
| coat_tiny.in1k | coat_tiny | coat_family | imagenet1k | 0.003654 | 0.005572 | 0.6546 |
| convnextv2_atto.fcmae | convnextv2_atto | convnext | other | 0.004020 | 0.005945 | 0.2922 |
| deit3_small_patch16_224.fb_in22k_ft_in1k | deit3_small_patch16_224 | vit | imagenet22k_ft_in1k | 0.004122 | 0.006197 | 0.7189 |
| efficientformerv2_s0.snap_dist_in1k | efficientformerv2_s0 | other | imagenet1k | 0.003786 | 0.005276 | 0.6599 |
| vit_tiny_r_s16_p8_224.augreg_in21k | vit_tiny_r_s16_p8_224 | vit | other | 0.004162 | 0.007490 | 0.6940 |

## pretraining_first_ensemble_10_backbones

- Size: `10`
- Avg member time: `0.003846` seconds
- Max member time: `0.007490` seconds
- Avg member test acc (report only): `0.6320`
- Architecture groups: `coat_family, convnext, mlp, other, transformer_variant, vit`
- Pretraining groups: `imagenet1k, imagenet22k, imagenet22k_ft_in1k, other`

| Backbone | Family | Architecture | Pretraining | Avg Time (s) | Max Time (s) | Avg Test Acc (report) |
| --- | --- | --- | --- | --- | --- | --- |
| xcit_nano_12_p16_384.fb_dist_in1k | xcit_nano_12_p16_384 | transformer_variant | imagenet1k | 0.003474 | 0.004918 | 0.6401 |
| vit_tiny_patch16_224.augreg_in21k | vit_tiny_patch16_224 | vit | other | 0.003736 | 0.005434 | 0.7179 |
| eva02_tiny_patch14_224.mim_in22k | eva02_tiny_patch14_224 | vit | imagenet22k | 0.003808 | 0.005437 | 0.6785 |
| eva02_tiny_patch14_336.mim_in22k_ft_in1k | eva02_tiny_patch14_336 | vit | imagenet22k_ft_in1k | 0.003823 | 0.005802 | 0.6388 |
| coat_tiny.in1k | coat_tiny | coat_family | imagenet1k | 0.003654 | 0.005572 | 0.6546 |
| convnextv2_atto.fcmae | convnextv2_atto | convnext | other | 0.004020 | 0.005945 | 0.2922 |
| deit3_small_patch16_224.fb_in22k_ft_in1k | deit3_small_patch16_224 | vit | imagenet22k_ft_in1k | 0.004122 | 0.006197 | 0.7189 |
| efficientformerv2_s0.snap_dist_in1k | efficientformerv2_s0 | other | imagenet1k | 0.003786 | 0.005276 | 0.6599 |
| vit_tiny_r_s16_p8_224.augreg_in21k | vit_tiny_r_s16_p8_224 | vit | other | 0.004162 | 0.007490 | 0.6940 |
| gmlp_s16_224.ra3_in1k | gmlp_s16_224 | mlp | imagenet1k | 0.003877 | 0.005677 | 0.6250 |

