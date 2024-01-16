# Modules

A pipeline is built as an integration of four classes of modules;

1. [Datasets](#datasets)
2. [Learners](#learners)
3. [Losses](#losses)
4. [Evaluators](#evaluators)

## Datasets

These are `torch.utils.data.Dataset` objects. These objects must return Python Dictionaries upon indexing.

These datasets must accept the parameters `root` and `split` in the intialization. The `split` must be one of `["train", "val", "test]`. The initialization may additionally accept any number of JSON/YAML serializable parameters.

## Learners

Learners are `torch.nn.Module` objects that directly interface with the `mt_pipe.src.util.Trainer` or `mt_pipe.src.util.LearnerMux`.

-   These objects will be initiated with the relavant devices allocated for them
-   These objects are expected to handle tensor migrations within itself
-   These objects are expected to return Python Dictionaries from the forward method.
-   Usually, these models are expected to run on two devices. The first device is allocated for the encoder while the second is allocated for the decoder.
-   The Learner class must expose a `device_count` indicating the default device count used for operation (2 in most instances).

### Independent Learners

#### `__init__()` method

Must accept a `devices` argument which specifies the relevant devices allocated for the specific object. This method may additionally accept any number of JSON/YAML serializable parameters.

```python
__init__(self, devices: Sequence[int], *args, **kwargs) -> None
```

#### `forward()` method

-   Will receive the batch from the [datasource](./2-Training.md#datasource), which is a Python Dictionary object.
-   The learner will handle the relevant tensor migrations and finally return the logits as a Python Dictionary object.

```python
forward(self, batch: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor | Sequence[torch.Tensor]]
```

### Sharing Learners

#### `__init__()` method

A special case is present in "Sharing Learners" that interface with the `mt_pipe.src.util.LearnerMux`. Here, an additional `backbone` argument is expected to receive the shared encoder, an `torch.nn.Module` object.

```python
__init__(self, devices: Sequence[int], backbone: torch.nn.Module, *args, **kwargs) -> None
```

#### `forward()` method

Same as in [Independent Learners](#independent-learners)

## Losses

-   Loss objects claculates the losses.

![Loss Function Outputs](assets/Loss-Function-Outputs.png)

### `__init__()` method

-   Upon intialization, each loss receives a `device` argument specifying on which device it should do operations; and a `weight` argument specifying the overall weight that should be assigned to it.
-   This method may additionally accept any number of JSON/YAML serializable parameters.

```python
__init__(self, device: int, weight: float, *args, **kwargs) -> None
```

### `__call__()` method

-   The tensor migrations to the operating device should be handled.
-   Will recieve the output from relevant [Learner](#learners) and the batch from the [datasource](#datasets). Each will be Python Dictionary objects mapping `str` to `torch.Tensor`
-   Must return a Python Dictionary objects mapping `str` to `torch.Tensor` with shape `torch.Size([])`
    -   There must be a key `"tot"` that contains the final loss. This will be used to initiate backpropagation.
    -   There can be any number of other key-value pairs, which will be used for loss analysis

```python
__call__(self, out: Dict[str, torch.Tensor | Sequence[torch.Tensor]], batch: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]
```

### Available losses

-   `mt_pipe` provides a number of losses out-of-the-box via its subpackage `mt_pipe.src.losses`
    -   `CrossEntropyLoss`
    -   `MMCRLoss`
    -   `ConcatLoss`: Used when multiple losses are combined together.

## Evaluators

-   Evaluators are used in the test loop.
-   Evaluators assess the performance of models and outputs the result. The outputs are done to the disk and as a string.
-   All evaluators must define the following methods.

### `__init__()` method

-   This method may accept any number of JSON/YAML serializable parameters.

```python
__init__(self, *args, **kwargs) -> None
```

### `set_out_path()` method

-   This method must set the disk output path of itself.
-   This method should not return anything.

```python
set_out_path(self, out_path: str) -> None
```

### `process_batch()` method

-   This method must return the results of inferencing of a single batch.
-   This method will recieve the `batch` from the [datasource](./2-Training.md#datasource) and `out` from the [learner](#learners)

```python
process_batch(self, batch: Dict[str, Tensor], out: Dict[str, Tensor]) -> Any
```

### `output()` method

-   This method must output the results to the disk and return the final report as a string.
-   This method will recieve a list of the results of each batch that was returned by `process_batch()`

```python
output(self, results: List[Any]) -> str
```
