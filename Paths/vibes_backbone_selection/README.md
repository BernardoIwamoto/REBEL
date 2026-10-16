# VIBES Lightweight Backbone Ranking

This ranking is intentionally driven by time first.
No accuracy threshold is used to build the lightweight pool for the ensembles.

- Dataset families: `cifar10, eurosat, flowers102, gtsrb`
- Top lightweight backbones highlighted: `10`

## Fastest Backbone Per Dataset Family

| Dataset Family | Backbone | Avg Time (s) | Architecture | Pretraining |
| --- | --- | --- | --- | --- |
| cifar10 | xcit_nano_12_p16_224.fb_in1k | 0.002451 | transformer_variant | imagenet1k |
| eurosat | xcit_nano_12_p16_224.fb_in1k | 0.002579 | transformer_variant | imagenet1k |
| flowers102 | xcit_nano_12_p16_224.fb_dist_in1k | 0.004850 | transformer_variant | imagenet1k |
| gtsrb | xcit_nano_12_p8_384.fb_dist_in1k | 0.003743 | transformer_variant | imagenet1k |

## Top Lightweight Candidate Pool

| Rank | Backbone | Families | Avg Family Time (s) | Max Family Time (s) | Architecture | Pretraining |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | xcit_nano_12_p16_384.fb_dist_in1k | cifar10|eurosat|flowers102|gtsrb | 0.003474 | 0.004918 | transformer_variant | imagenet1k |
| 2 | xcit_nano_12_p16_224.fb_in1k | cifar10|eurosat|flowers102|gtsrb | 0.003488 | 0.005154 | transformer_variant | imagenet1k |
| 3 | efficientvit_b0.r224_in1k | cifar10|eurosat|flowers102|gtsrb | 0.003573 | 0.005043 | vit | imagenet1k |
| 4 | xcit_nano_12_p16_224.fb_dist_in1k | cifar10|eurosat|flowers102|gtsrb | 0.003574 | 0.004850 | transformer_variant | imagenet1k |
| 5 | coat_tiny.in1k | cifar10|eurosat|flowers102|gtsrb | 0.003654 | 0.005572 | coat_family | imagenet1k |
| 6 | vit_tiny_patch16_224.augreg_in21k_ft_in1k | cifar10|eurosat|flowers102|gtsrb | 0.003660 | 0.005356 | vit | imagenet22k_ft_in1k |
| 7 | convit_tiny.fb_in1k | cifar10|eurosat|flowers102|gtsrb | 0.003662 | 0.005532 | vit | imagenet1k |
| 8 | xcit_nano_12_p8_224.fb_in1k | cifar10|eurosat|flowers102|gtsrb | 0.003665 | 0.005207 | transformer_variant | imagenet1k |
| 9 | vit_tiny_r_s16_p8_224.augreg_in21k_ft_in1k | cifar10|eurosat|flowers102|gtsrb | 0.003668 | 0.005380 | vit | imagenet22k_ft_in1k |
| 10 | xcit_tiny_24_p8_224.fb_dist_in1k | cifar10|eurosat|flowers102|gtsrb | 0.003673 | 0.005275 | transformer_variant | imagenet1k |
