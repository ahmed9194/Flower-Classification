import torch
import torch.nn as nn
from torchvision import models

NUM_CLASSES = 104


def build_googlenet(num_classes=NUM_CLASSES):

    model = models.googlenet(
        weights=models.GoogLeNet_Weights.DEFAULT
    )

    # Disable auxiliary classifiers.
    model.aux1 = None
    model.aux2 = None
    model.aux_logits = False

    # Replace ImageNet's 1000-class classifier.
    model.fc = nn.Linear(model.fc.in_features, num_classes)

    return model


def configure_stage1(model):
    """Freeze backbone; train only the classification head."""

    for param in model.parameters():
        param.requires_grad = False

    for param in model.fc.parameters():
        param.requires_grad = True

    return model


def configure_stage2(model):
    """Fine-tune inception5a, inception5b, and fc."""

    for param in model.parameters():
        param.requires_grad = False

    for layer in [
        model.inception5a,
        model.inception5b,
        model.fc
    ]:
        for param in layer.parameters():
            param.requires_grad = True

    return model


def set_frozen_batchnorm_eval(model):

    for module in model.modules():

        if isinstance(module, nn.modules.batchnorm._BatchNorm):

            trainable = any(
                p.requires_grad
                for p in module.parameters(recurse=False)
            )

            if not trainable:
                module.eval()


def print_trainable_layers(model):

    trainable = 0
    frozen = 0

    for name, param in model.named_parameters():

        count = param.numel()

        if param.requires_grad:
            trainable += count
            status = "TRAINABLE"
        else:
            frozen += count
            status = "FROZEN"

        print(f"{name:55} {status}")

    total = trainable + frozen

    print("\n========== PARAMETER SUMMARY ==========")
    print(f"Total:     {total:,}")
    print(f"Trainable: {trainable:,}")
    print(f"Frozen:    {frozen:,}")
    print(f"Percentage: {100 * trainable / total:.2f}%")


if __name__ == "__main__":

    print("Loading ImageNet pretrained GoogLeNet...")

    model = build_googlenet()

    print("\n========== STAGE 1 ==========")
    configure_stage1(model)
    print_trainable_layers(model)

    print("\n========== STAGE 2 ==========")
    configure_stage2(model)
    print_trainable_layers(model)

    model.eval()

    dummy = torch.randn(2, 3, 224, 224)

    with torch.no_grad():
        output = model(dummy)

    print("\n========== OUTPUT TEST ==========")
    print("Output shape:", output.shape)

    assert output.shape == (2, 104)

    print("GoogLeNet model test passed!")
