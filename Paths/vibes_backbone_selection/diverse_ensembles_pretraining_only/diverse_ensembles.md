# Diverse Lightweight Ensembles - Pretraining First

These ensembles are cumulative and greedy.
They are built in two steps:
1. Rank backbones by time to create a lightweight pool.
2. Inside that lightweight pool, add backbones that maximize diversity across pretraining, architecture, and family.

## pretraining_only_ensemble_4_backbones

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

## pretraining_only_ensemble_5_backbones

- Size: `5`
- Avg member time: `0.003666` seconds
- Max member time: `0.005802` seconds
- Avg member test acc (report only): `0.6628`
- Architecture groups: `transformer_variant, vit`
- Pretraining groups: `imagenet1k, imagenet22k, imagenet22k_ft_in1k, other`

| Backbone | Family | Architecture | Pretraining | Avg Time (s) | Max Time (s) | Avg Test Acc (report) |
| --- | --- | --- | --- | --- | --- | --- |
| xcit_nano_12_p16_384.fb_dist_in1k | xcit_nano_12_p16_384 | transformer_variant | imagenet1k | 0.003474 | 0.004918 | 0.6401 |
| vit_tiny_patch16_224.augreg_in21k | vit_tiny_patch16_224 | vit | other | 0.003736 | 0.005434 | 0.7179 |
| eva02_tiny_patch14_224.mim_in22k | eva02_tiny_patch14_224 | vit | imagenet22k | 0.003808 | 0.005437 | 0.6785 |
| eva02_tiny_patch14_336.mim_in22k_ft_in1k | eva02_tiny_patch14_336 | vit | imagenet22k_ft_in1k | 0.003823 | 0.005802 | 0.6388 |
| xcit_nano_12_p16_224.fb_in1k | xcit_nano_12_p16_224 | transformer_variant | imagenet1k | 0.003488 | 0.005154 | 0.6388 |

## pretraining_only_ensemble_6_backbones

- Size: `6`
- Avg member time: `0.003725` seconds
- Max member time: `0.005945` seconds
- Avg member test acc (report only): `0.6010`
- Architecture groups: `convnext, transformer_variant, vit`
- Pretraining groups: `imagenet1k, imagenet22k, imagenet22k_ft_in1k, other`

| Backbone | Family | Architecture | Pretraining | Avg Time (s) | Max Time (s) | Avg Test Acc (report) |
| --- | --- | --- | --- | --- | --- | --- |
| xcit_nano_12_p16_384.fb_dist_in1k | xcit_nano_12_p16_384 | transformer_variant | imagenet1k | 0.003474 | 0.004918 | 0.6401 |
| vit_tiny_patch16_224.augreg_in21k | vit_tiny_patch16_224 | vit | other | 0.003736 | 0.005434 | 0.7179 |
| eva02_tiny_patch14_224.mim_in22k | eva02_tiny_patch14_224 | vit | imagenet22k | 0.003808 | 0.005437 | 0.6785 |
| eva02_tiny_patch14_336.mim_in22k_ft_in1k | eva02_tiny_patch14_336 | vit | imagenet22k_ft_in1k | 0.003823 | 0.005802 | 0.6388 |
| xcit_nano_12_p16_224.fb_in1k | xcit_nano_12_p16_224 | transformer_variant | imagenet1k | 0.003488 | 0.005154 | 0.6388 |
| convnextv2_atto.fcmae | convnextv2_atto | convnext | other | 0.004020 | 0.005945 | 0.2922 |

## pretraining_only_ensemble_7_backbones

- Size: `7`
- Avg member time: `0.003781` seconds
- Max member time: `0.006197` seconds
- Avg member test acc (report only): `0.6179`
- Architecture groups: `convnext, transformer_variant, vit`
- Pretraining groups: `imagenet1k, imagenet22k, imagenet22k_ft_in1k, other`

| Backbone | Family | Architecture | Pretraining | Avg Time (s) | Max Time (s) | Avg Test Acc (report) |
| --- | --- | --- | --- | --- | --- | --- |
| xcit_nano_12_p16_384.fb_dist_in1k | xcit_nano_12_p16_384 | transformer_variant | imagenet1k | 0.003474 | 0.004918 | 0.6401 |
| vit_tiny_patch16_224.augreg_in21k | vit_tiny_patch16_224 | vit | other | 0.003736 | 0.005434 | 0.7179 |
| eva02_tiny_patch14_224.mim_in22k | eva02_tiny_patch14_224 | vit | imagenet22k | 0.003808 | 0.005437 | 0.6785 |
| eva02_tiny_patch14_336.mim_in22k_ft_in1k | eva02_tiny_patch14_336 | vit | imagenet22k_ft_in1k | 0.003823 | 0.005802 | 0.6388 |
| xcit_nano_12_p16_224.fb_in1k | xcit_nano_12_p16_224 | transformer_variant | imagenet1k | 0.003488 | 0.005154 | 0.6388 |
| convnextv2_atto.fcmae | convnextv2_atto | convnext | other | 0.004020 | 0.005945 | 0.2922 |
| deit3_small_patch16_224.fb_in22k_ft_in1k | deit3_small_patch16_224 | vit | imagenet22k_ft_in1k | 0.004122 | 0.006197 | 0.7189 |

## pretraining_only_ensemble_8_backbones

- Size: `8`
- Avg member time: `0.003755` seconds
- Max member time: `0.006197` seconds
- Avg member test acc (report only): `0.6206`
- Architecture groups: `convnext, transformer_variant, vit`
- Pretraining groups: `imagenet1k, imagenet22k, imagenet22k_ft_in1k, other`

| Backbone | Family | Architecture | Pretraining | Avg Time (s) | Max Time (s) | Avg Test Acc (report) |
| --- | --- | --- | --- | --- | --- | --- |
| xcit_nano_12_p16_384.fb_dist_in1k | xcit_nano_12_p16_384 | transformer_variant | imagenet1k | 0.003474 | 0.004918 | 0.6401 |
| vit_tiny_patch16_224.augreg_in21k | vit_tiny_patch16_224 | vit | other | 0.003736 | 0.005434 | 0.7179 |
| eva02_tiny_patch14_224.mim_in22k | eva02_tiny_patch14_224 | vit | imagenet22k | 0.003808 | 0.005437 | 0.6785 |
| eva02_tiny_patch14_336.mim_in22k_ft_in1k | eva02_tiny_patch14_336 | vit | imagenet22k_ft_in1k | 0.003823 | 0.005802 | 0.6388 |
| xcit_nano_12_p16_224.fb_in1k | xcit_nano_12_p16_224 | transformer_variant | imagenet1k | 0.003488 | 0.005154 | 0.6388 |
| convnextv2_atto.fcmae | convnextv2_atto | convnext | other | 0.004020 | 0.005945 | 0.2922 |
| deit3_small_patch16_224.fb_in22k_ft_in1k | deit3_small_patch16_224 | vit | imagenet22k_ft_in1k | 0.004122 | 0.006197 | 0.7189 |
| efficientvit_b0.r224_in1k | efficientvit_b0 | vit | imagenet1k | 0.003573 | 0.005043 | 0.6395 |

## pretraining_only_ensemble_9_backbones

- Size: `9`
- Avg member time: `0.003801` seconds
- Max member time: `0.007490` seconds
- Avg member test acc (report only): `0.6287`
- Architecture groups: `convnext, transformer_variant, vit`
- Pretraining groups: `imagenet1k, imagenet22k, imagenet22k_ft_in1k, other`

| Backbone | Family | Architecture | Pretraining | Avg Time (s) | Max Time (s) | Avg Test Acc (report) |
| --- | --- | --- | --- | --- | --- | --- |
| xcit_nano_12_p16_384.fb_dist_in1k | xcit_nano_12_p16_384 | transformer_variant | imagenet1k | 0.003474 | 0.004918 | 0.6401 |
| vit_tiny_patch16_224.augreg_in21k | vit_tiny_patch16_224 | vit | other | 0.003736 | 0.005434 | 0.7179 |
| eva02_tiny_patch14_224.mim_in22k | eva02_tiny_patch14_224 | vit | imagenet22k | 0.003808 | 0.005437 | 0.6785 |
| eva02_tiny_patch14_336.mim_in22k_ft_in1k | eva02_tiny_patch14_336 | vit | imagenet22k_ft_in1k | 0.003823 | 0.005802 | 0.6388 |
| xcit_nano_12_p16_224.fb_in1k | xcit_nano_12_p16_224 | transformer_variant | imagenet1k | 0.003488 | 0.005154 | 0.6388 |
| convnextv2_atto.fcmae | convnextv2_atto | convnext | other | 0.004020 | 0.005945 | 0.2922 |
| deit3_small_patch16_224.fb_in22k_ft_in1k | deit3_small_patch16_224 | vit | imagenet22k_ft_in1k | 0.004122 | 0.006197 | 0.7189 |
| efficientvit_b0.r224_in1k | efficientvit_b0 | vit | imagenet1k | 0.003573 | 0.005043 | 0.6395 |
| vit_tiny_r_s16_p8_224.augreg_in21k | vit_tiny_r_s16_p8_224 | vit | other | 0.004162 | 0.007490 | 0.6940 |

## pretraining_only_ensemble_10_backbones

- Size: `10`
- Avg member time: `0.003778` seconds
- Max member time: `0.007490` seconds
- Avg member test acc (report only): `0.6303`
- Architecture groups: `convnext, transformer_variant, vit`
- Pretraining groups: `imagenet1k, imagenet22k, imagenet22k_ft_in1k, other`

| Backbone | Family | Architecture | Pretraining | Avg Time (s) | Max Time (s) | Avg Test Acc (report) |
| --- | --- | --- | --- | --- | --- | --- |
| xcit_nano_12_p16_384.fb_dist_in1k | xcit_nano_12_p16_384 | transformer_variant | imagenet1k | 0.003474 | 0.004918 | 0.6401 |
| vit_tiny_patch16_224.augreg_in21k | vit_tiny_patch16_224 | vit | other | 0.003736 | 0.005434 | 0.7179 |
| eva02_tiny_patch14_224.mim_in22k | eva02_tiny_patch14_224 | vit | imagenet22k | 0.003808 | 0.005437 | 0.6785 |
| eva02_tiny_patch14_336.mim_in22k_ft_in1k | eva02_tiny_patch14_336 | vit | imagenet22k_ft_in1k | 0.003823 | 0.005802 | 0.6388 |
| xcit_nano_12_p16_224.fb_in1k | xcit_nano_12_p16_224 | transformer_variant | imagenet1k | 0.003488 | 0.005154 | 0.6388 |
| convnextv2_atto.fcmae | convnextv2_atto | convnext | other | 0.004020 | 0.005945 | 0.2922 |
| deit3_small_patch16_224.fb_in22k_ft_in1k | deit3_small_patch16_224 | vit | imagenet22k_ft_in1k | 0.004122 | 0.006197 | 0.7189 |
| efficientvit_b0.r224_in1k | efficientvit_b0 | vit | imagenet1k | 0.003573 | 0.005043 | 0.6395 |
| vit_tiny_r_s16_p8_224.augreg_in21k | vit_tiny_r_s16_p8_224 | vit | other | 0.004162 | 0.007490 | 0.6940 |
| xcit_nano_12_p16_224.fb_dist_in1k | xcit_nano_12_p16_224 | transformer_variant | imagenet1k | 0.003574 | 0.004850 | 0.6441 |

