# Explainable Supervised Defect Classification of Industrial Images with a Frozen DINOv2 Vision Transformer
## Abstract

Visual inspection is a key part of quality control in factories, but an automated system is only useful when its decisions can be checked. This study examines a supervised setting in which labeled normal and defective images are available. A frozen DINOv2 ViT-L/14 backbone gives one 1,024-value feature vector per image, and a class-balanced logistic regression classifier is trained on it.

Four public benchmarks are used: MVTec AD, MVTec LOCO AD, MPDD and BTAD. The official training images, which are all normal, always stay in training, and only the official test images are divided into five group-aware folds. Decision thresholds are chosen by nested cross-validation on training data only.

Attention rollout, occlusion and SHAP explain the predictions, and deletion and insertion tests together with the ground-truth defect masks audit the maps. The mean AUROC over categories is 99.26% on MVTec AD, 88.10% on MVTec LOCO AD, 99.73% on MPDD and 97.29% on BTAD.

With one labeled defect per category, the AUROC falls to 83.8% on MVTec AD and 55.0% on MVTec LOCO AD, and several held-out defect types are detected poorly, so the method does not remove the need for labeled defects.

Occlusion maps are clearly more faithful than random maps, whereas attention rollout is not reliably better, and the overlap of all maps with the defect masks is modest. The results describe one protocol on four laboratory datasets and are not a ranking of methods.

### Keywords

· Supervised defect classification
· Explainable artificial intelligence (XAI)
· Vision foundation models
· Faithfulness auditing
· Linear probing
· Visual quality inspection
· DINOv2
