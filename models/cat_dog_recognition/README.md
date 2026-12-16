# Cat / Dog recognition weights (Part E)

Copy the two checkpoints saved by `notebooks/team1/PartE_cat_dog_4models.ipynb` here:

| File | Used for | Val accuracy |
|---|---|---|
| `cls_original.pth` | original cat/dog image | 94.52 % |
| `cls_segmented_gt.pth` | segmented cat/dog image (Part B mask, black background) | 93.49 % |

Both are ResNet-50 classifiers (30 breeds) saved as `{state_dict, classes}`.
