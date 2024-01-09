# Configuration Files

Within this framework, configuration files in the YAML format are heavily utilized to define modules and their interfaces. Two major configuration file types are avalibale.

-   [Single stage job definition](#single-stage-job-definition)
-   [Stage transition definition](#stage-transitions)
-   [Unit testcase definition](#unit-testcases)

## Single Stage Job Definition

These are the main configuration files defining the initialization and interconnection of modules. Each job definition must define sub-definitions for the following keys.

-   `name`: Defines the name of the job
-   `data`: Defines the datasource of the job
-   `learner`: Defines the learner of the job
-   `loss`: Defines the loss of the job
-   `optimizer`: Defines the optimizer of the job
-   `train`: Defines the parameters requierd for the training loop of the job

Additionally, they may optinally define sub-definitions for the following keys.

-   `lr_scheduler`: Defines the optimizer of the job
-   `val`: Defines the parameters requierd for the vatidation loop of the job
-   `test`: Defines the parameters requierd for the testing loop of the job
-   `checkpoints`: Defines the additional checkpoints to be saved during the training

### `data`

This sub-definition can have two forms

1. Single dataset

```yaml
data:
    target: dataset_class # required; the import path for the dataset class
    params: # required
        root: data_root # required; the disk path for the dataset root
        ... # optional; any number of parameters except for 'split' that is supported by the specific dataset_class
```

2. [Parallel Dataset](./2-Training.md#datasource)

```yaml
data:
    datapath_name_1:
        target: dataset_class # required; the import path for the dataset class
        params: # required
            root: data_root # required; the disk path for the dataset root
            ... # optional; any number of parameters except for 'split' that is supported by the specific dataset_class
    ⋮
    datapath_name_n:
        target: dataset_class # required; the import path for the dataset class
        params: # required
            root: data_root # required; the disk path for the dataset root
            ... # optional; any number of parameters except for 'split' that is supported by the specific dataset_class
```

### `learner`

This sub-definition can have two forms

1. [Independant Learner](./2-Training.md#independent-learner-training)

```yaml
learner:
    target: learner_class # required; the import path for the learner class
    local_device_maps: local_device_maps # optional; discussed later
    params: # optional; parameters supported by the learner_class
        key_1: value_1
        ⋮
        key_n: value_n
```

2. [Sharing Learner](./2-Training.md#sharing-learner-training): In this form, the user must use the `LearnerMux` provided by `mt_pipe`, and define user's Sharing Learners under the `chldrn` parameter of the `LearnerMux`

```yaml
learner:
    target: mt_pipe.src.util.learner_mux.LearnerMux
    local_device_maps: local_device_maps # optional; discussed later
    params:
        chldrn:
            child_leaner_node_name_1:
                target: learner_class # required; the import path for the sharing learner class
                in_map:
                    branch_1: learner_input_filter_1 # discussed later
                    ⋮
                    branch_m: learner_input_filter_m
                out_map:
                    branch_1: learner_output_filter_1 # discussed later
                    ⋮
                    branch_m: learner_output_filter_m
        backbone:
            target: backbone_class # required; the import path for the backbone class
            params: # optional; parameters required by the backbone_class
                key_1: value_1
                ⋮
```

#### `local_device_maps` parameter

A single DDP replica will be assigned `device_count` number of **unique** devices upon invocation. These device ids are identified by the term "Replica Device Ids". Also, the learner will receive `device_count` number of device ids **(Not necessarily unique)**. These device ids are identified by the term "Learner Device Ids".

If the `local_device_maps` term is not defined, the Learner Device Ids will be equal to the Replica Device Ids. Else, it will define how Replica Device Ids will be mapped to Learner Device Ids. See the example below for a situation where `device_count=2`

![Local Device Maps](assets/Local-Device-Maps.png)

#### `LearnerMux` branches

![Learner Branches](assets/Learner-Branches.png)

When using the LearnerMux, user has the flexibility to create multiple branches accross the **same learner**. For example, this is required when finding the depths of two image pairs of the same batch in CMD-JEPA. These are configured by

```yaml
                in_map:
                    branch_1: learner_input_filter_1 # discussed later
                    ⋮
                    branch_m: learner_input_filter_m
                out_map:
                    branch_1: learner_output_filter_1 # discussed later
                    ⋮
                    branch_m: learner_output_filter_m
```

-   An input filter may have following two forms

    1. Will have the string value `"full"` (default): Relays the whole batch from the datasource with no alterations accross the relevant branch
    2. Will have a dictionary mapping keys of the batch to required keys for the learner: A subset of the values from the batch will be relayed accross the relevant branch, possibly altering the keys. Two examples would be, `depth_path_1: {"l_img": "img"}` and `depth_path_2: {"r_img": "img"}` where `depth_path_1` and `depth_path_2` are branch names.

-   An output filter may have following two forms
    1. Will have the string value `"spread"` (default): Spreads the content of the branch output over the final output that is relayed to the Loss Function.
    2. Will have any string `<key>`, except for `"spread"`: Appends the content of the branch output to the final output that is relayed to the Loss Function with the key `<key>`.

### `loss`

```yaml
loss:
    target: loss_class # required; the import path for the loss class
    local_device_maps: local_device_maps # optional; discussed later
    params: # optional; parameters supported by the loss_class
        key_1: value_1
        ⋮
        key_n: value_n
```

#### `local_device_maps` parameter

A single DDP replica will be assigned `device_count` number of **unique** devices upon invocation. These device ids are identified by the term "Replica Device Ids". Also, the loss will receive a single device id. These device id is identified by the term "Loss Device Id".

If the `local_device_maps` term is not defined, the Loss Device Id will be equal to last id of the Replica Device Ids (i.e., `local_device_maps=[-1]`). Else, it will define how Replica Device Ids will be mapped to Loss Device Id.

### `optimizer`

```yaml
loss:
    target: optimizer_class # required; the import path for the loss class
    params: # optional; parameters supported by the optimizer_class
        key_1: value_1
        ⋮
        key_n: value_n
```

### `lr_scheduler` (optional)

```yaml
loss:
    target: lr_scheduler_class # required; the import path for the loss class
    params: # optional; parameters supported by the lr_scheduler_class
        key_1: value_1
        ⋮
        key_n: value_n
```

### `train`

```yaml
train:
    loader_params: loader_params # discussed later
    epochs: epochs # number of epochs
    tollerance: tollerance # optional; early stopping tollerance
```

Depending on format of the [data section](#data), the `loader_params` can have two forms

1. Single dataset

```yaml
loader_params: single_loader_param_config
```

2. Parallel dataset

```yaml
    loader_params:
        datapath_name_1: single_loader_param_config_1
        ⋮
        datapath_name_n: single_loader_param_config_n
```

A `single_loader_param_config` will have the following form

```yaml
        single_loader_param_config:
            batch_size: batch_size # the batch_size of the train loader
            sampler: # optional; the configuration of the sampler
                target: sampler_class
                params: # sampler parameters except for the dataset
                    key_1: value_1
                    ⋮
                    key_n: value_n
            collate_fn: # optional; the configuration of collate function
                target: collate_fn_import_path
                params: # collate_fn parameters except for the list of samples
                    key_1: value_1
                    ⋮
                    key_n: value_n
            key_1: value_1 # optional; additional parameters supported by torch.utils.data.DataLoader class
            ⋮
            key_n: value_n
```

### `val`

Very similar to `train`, except it dose not support a `tollerance` parameter.

### `test`

TODO

### `checkpoints`

The algorithm already saves the best and the final checkpoints. The configuration defines the additional checkpoints to be saved.

```yaml
checkpoints:
    - epoch: epoch_1 # an integer specifying the epoch where checkpoints must be saved
      name: name_1 # a string specifying the name that should be given to the checkpoint
    ⋮
    - epoch: epoch_n
      name: name_n
```

## Stage Transitions

Defines how the states must be transfered between a two consecutive stages in a [Series Training Job](./2-Training.md#series-training-job). Contains the following keys for the relevant objects. \* `learner`: Map info related to the learner

Each object definition must be a list of dictionaries containing `source` and `target` pairs. `source` defines the node of the learner in the former stage and `target` defines the node of the learner in the latter stage.

## Unit Testcases

TODO
