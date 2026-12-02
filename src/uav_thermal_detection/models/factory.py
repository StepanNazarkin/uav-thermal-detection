from torch import nn
from torchvision.models.detection import (
    FasterRCNN_ResNet50_FPN_V2_Weights,
    FCOS_ResNet50_FPN_Weights,
    fasterrcnn_resnet50_fpn_v2,
    fcos_resnet50_fpn,
)
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
from torchvision.models.detection.fcos import FCOSHead


def build_model(
    model_name: str,
    num_classes: int = 5,
    min_size: int = 640,
    trainable_backbone_layers: int = 3,
) -> nn.Module:
    if model_name == "fasterrcnn":
        model = fasterrcnn_resnet50_fpn_v2(
            weights=FasterRCNN_ResNet50_FPN_V2_Weights.DEFAULT,
            min_size=min_size,
            trainable_backbone_layers=trainable_backbone_layers,
        )
        in_features = model.roi_heads.box_predictor.cls_score.in_features
        model.roi_heads.box_predictor = FastRCNNPredictor(in_features, num_classes)
    elif model_name == "fcos":
        model = fcos_resnet50_fpn(
            weights=FCOS_ResNet50_FPN_Weights.DEFAULT,
            min_size=min_size,
            trainable_backbone_layers=trainable_backbone_layers,
        )
        in_channels = model.backbone.out_channels
        num_anchors = model.head.classification_head.num_anchors
        model.head = FCOSHead(in_channels, num_anchors, num_classes)
    else:
        raise ValueError(f"Unknown model: {model_name}")
    return model
