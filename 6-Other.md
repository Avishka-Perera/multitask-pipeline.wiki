# Checkpoints

In this framework, after every epoch, the final states are saved as chekpoints. If a validation configuration was provided, the best states will also be available after each epoch. In addition, the user may also define custom epochs to save checkpoints. A single checkpoint of this framework is a Python Dictionary saved with the following keys using the `torch.save()` method.

1. `"learner"`: state dictionary of the learner
2. `"optimizer"`: state dictionary of the optimizer
3. `"lr_scheduler"`: state dictionary of the lr_scheduler
4. `"epoch"`: epoch when the states were exported

# Encoders

`mt_pipe` provides the following encoders out-of-the-box through the package `mt_pipe.src.encoders`

1. `ResNet50`
2. `ResNet18`
3. `VisionTransformerBase`
4. `ConvNeXt`
