# Training

The training procedure can be described based on two independent setups

1. Parallel Training Job
2. Series Training Job

## Parallel Training Job

A situation can be pointed as where multiple [learners](./3-Modules.md#learners) are trained parallely, each should utilize the same encoder object. Another situation is when there is a single [learner](./3-Modules.md#learners). The preceding documentation covers these two scenarios.

The learners taking part in the prior scenario will be identified as "Independent Learners" and in the latter scenario, they will be identified as "Sharing Learners"

### Independent Learner Training

![Independent Learner Training](./assets/Independent-Learner-Training.png)

The learner is a `torch.nn.Module` object adhereing to the guidelines of [Learner modules](./3-Modules.md#learners). In this scenario, the learner is an ["Independent Learner"](./3-Modules.md#independent-learners), thus should follow the relevant guidelines. During the forward method, it will receive the batch of the datasource. The learner is expected to return a dictionary object.

### Sharing Learner Training

![Sharing Learner Training](./assets/Sharing-Learner-Training.png)

The learner is a `torch.nn.Module` object adhereing to the guidelines of [Learner modules](./3-Modules.md#learners). In this scenario, the learner is an ["Sharing Learner"](./3-Modules.md#sharing-learners), thus should follow the relevant guidelines. During the forward method, it will receive the batch of the datasource. The learner is expected to return a dictionary object.

### Common Modules

#### Datasource

The datasource can be a single Dataset module (a PyTorch Dataset object adhereing to the guidelines of [Dataset modules](./3-Modules.md#datasets)), or a set of Dataset modules.

If it is a single Dataset module, it may return any type of object upon indexing. In such a case, the datasource will return the usual batch.

![Datasource](assets/Datasource.png)

If it is a set of Dataset modules, each module will be returning a Python Dictionary object upon indexing. In this case, the datasource will return the batches combined to a single Dictionary.

#### Loss Function

The loss is a callable object which follows the guidelines of [Loss modules](./3-Modules.md#losses). This loss will recieve the output of the learner as well as the batch from the datasource. The loss is expected to return a dictionary object. This dictionary,

1. Must contain a `torch.Tensor` object of size `torch.Size([])` under the key `"tot"` that will be used to initiate the backpropagation.
2. May contain any number of `torch.Tensor` objects of size `torch.Size([])` under any keys that will be used for loss analysis.

The loss maybe a user defined Loss object or a `mt_pipe.src.losses.ConcatLoss` object

![Loss Function](assets/Loss-Function.png)

If the loss is a `mt_pipe.src.losses.ConcatLoss`, the user has the flexibility to filter, or alter the keys of the logits it recieved from the learner prior for it by defining suitable filters in the configuration.

### Invocation

A single parallel training job can be invoked with the `singlestage.py` entrypoint.

#### Arguments

1. Configuration: Path to the configuration file

    - Flags: "-c", "--config"
    - Type: str
    - Required: True

2. Devices: List of device IDs

    - Flags: "-d", "--devices"
    - Type: Array of integers
    - Default: All devices visible to `torch.cuda.device_count()`

3. Replica size: Number of devices to be used in a single replica

    - Flags: "-r", "--replica-size"
    - Type: int
    - Default: 2,

4. Resume directory: The directory to resume training

    - Flags: "--resume-dir"
    - Type: str
    - Default: None

5. Force resume: Whether to resume the training job irrespective of the configuration

    - Flags: "--force-resume"
    - Type: boolean
    - Default: False

6. Output directory: Where outputs and logs are saved

    - Flags: "-o", "--output-path"
    - Type: str
    - Default: "out"

7. Run name: Trailing directory name after '--output-dir'. Use this causiously since this will overright any existing files

    - Flags: "--run-name"
    - Type: str
    - Default: None

8. Mock batch count: Limit for the number of batches used for fitting

    - Flags: "--mb", "--mock-batch-count"
    - Type: list of integers
    - Default: [-1]

9. Mock epoch count: Limit for the number of epoches used for fitting

    - Flags: "--me", "--mock-epoch-count"
    - Type: int
    - Default: -1

10. Random seed: Random seed for reproducibility

    - Flags: "-s", "--seed"
    - Type: int
    - Default: None

11. Verbose: Logging level. 0: notset, 1: info, 2: warn, 3: error

    - Flags: "-v", "--verbose"
    - Type: int
    - Default: 1

12. Analysis level: The level of analysis to do. 0: no analysis; 1: break loss into parts; 2: break loss into parts and analyze gradients

    - Flags: "-a", "--analysis-level"
    - Type: int
    - Default: 0

13. Checkpoints path: Checkpoints file to load states from

    - Flags: "--ckpt-path"
    - Type: str
    - Default: None

14. Checkpoint map configuration path: File describing the map of saved states to the instantiated model

    - "--ckpt-map-conf-path"
    - Type: str
    - Default: None

## Series Training Job

Training process can also be carried out in a series fashion. Here; initially a Learner or a set of learners are trained (parallel training); then a new learner or set of learners are instantiated, loaded with weights from the initial stage, then trained. Multiple parallel or individual training jobs can be cascaded to create a Series Training Job

### Invocation

A series training job can be invoked with the `multistage.sh` entrypoint.

#### Arguments

1. Configurations: Configurations for individual stages
    - Flags: "-c", "--confs"
    - Type: List of strings
    - Required: True
2. Transitions: How states should be transfered from prior stage to the preceding stage
    - Flags: "-t", "--trans"
    - Type: List of strings
    - Required: True
3. Run name: The name of the job
    - Flags: "--run-name"
    - Type: string
    - Required: True
4. Output path: Where the job should be created
    - Flags: "-o", "--output-path"
    - Type: string
    - Default: "out"
5. Devices: List of device IDs
    - Flags: "-d", "--device"
    - Type: List of ints
    - Default: All available devices
6. Replica size: Number of devices to be used in a single replica
    - Flags: "-r", "--replica-size"
    - Type: int
    - Default: 2
7. Analysis level: The level of analysis to do. 0: no analysis; 1: break loss into parts; 2: break loss into parts and analyze gradients
    - Flags: "-a", "--analysis-level"
    - Type: int
    - Default: 1
8. Mock batch count: Limit for the number of batches used for fitting
    - Flags: "--mock-batch-count"
    - Type: list of ints
    - Default: [-1]
9. Mock epoch count: Limit for the number of epoches used for fitting
    - Flags: "--mock-epoch-count"
    - Type: int
    - Default: -1
