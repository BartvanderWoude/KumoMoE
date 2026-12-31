# Kumo Tabular S sparse MoE upcycling design

**Status:** all waves implemented. This document is the brief for the implementation session.

## Purpose

Pretrained Kumo Tabular S (`KumoTabular(size="small")`, 27.46M parameters per task) uses a 4-layer interleaved row/column encoder (`RowEmbedding`, 128 channels) followed by a 12-layer dataset-wise in-context learning transformer (`ICLBlock`, 512 channels, hidden MLP width 1024). While Kumo Tabular S is fast and compact, its dense 512-channel feedforward blocks must compress heterogeneous tabular causal mechanisms—decision trees, Gaussian processes, smooth MLPs, heavy-tailed target warps, high-cardinality encodings, and structured missingness—into a single shared set of late-layer FFN parameters.

Sparse upcycling expands the model capacity of the last `ICLBlock` layers without retraining the model from scratch and without discarding the pretrained representation space. By duplicating the pretrained late-layer MLPs into **1 always-active shared ("standard") expert + 8 routed experts (`top_k=2`)**, rescaling `down_proj` so step-0 predictions match the pretrained checkpoint, injecting small relative RMS weight noise into the routed experts to break gradient symmetry, and training on Kumo's Stage-3 structural causal model (SCM) prior with a **DeepSeek-V3 auxiliary-loss-free sigmoid router and sign-step nudging bias**, the upcycled model gains specialized late-layer FFN capacity at modest active-parameter and training cost.

## Overview

The design adds a reusable Mixture-of-Experts FFN building block in `sdm.nn`, a `KumoTabularMoE` model subclass in `sdm.models.kumo.tabular`, an upcycling training pipeline on Kumo's synthetic SCM prior in `train/kumo/tabular/`, and a BeyondArena/TabArena adapter in `benchmark/tabular/`:

```mermaid
flowchart TD
    HF["Pretrained KumoTabular Small (classifier.pt / regressor.pt)"] --> UPC["upcycle_kumo_tabular (layers 8..11 of ICLBlock)"]
    UPC --> PREFIX["Frozen Trunk (RowEmbedding + ICLBlock layers 0..7) under torch.no_grad()"]
    PREFIX --> BLOCK["KumoTabularMoEBlock (layers 8..11): Frozen Attention + Trainable MoEMLP"]
    BLOCK --> NORM["Hoisted RMSNorm(512) from pretrained mlp[0]"]
    NORM --> ROUTER["DeepSeekRouter: s = sigmoid(W_r u), TopK(s + b, k=2), g = s_top / sum(s_top)"]
    NORM --> SHARED["Shared Expert (0.5x down_proj init, zero noise)"]
    NORM --> ROUTED["8 Routed Experts (0.5x down_proj init + 0.01 * rms(W) noise on W1, W2)"]
    ROUTER --> ROUTED
    SHARED --> SUM["Residual Output: shared(u) + sum_j g_j routed_j(u)"]
    ROUTED --> SUM
    SUM --> HEAD["Frozen ICLBlock RMSNorm + Output Head"]
```

During upcycling training (`train/kumo/tabular/train_moe.py`), synthetic datasets are sampled online from the full Stage-3 `make_prior` distribution (`400..10_240` rows by default, plus a fixed-`1024` `--compile` preset). Expert 2D/3D weight matrices are optimized with `BatchedMuon` (`lr=4e-5`), router projections are optimized with `AdamW` at `5x` learning rate (`2e-4`, `weight_decay=0.0`), and the non-gradient router nudging bias `expert_bias` updates at the end of each optimizer step (`gamma=1e-3` for the first 80% of steps, frozen to `0.0` for the final 20% cooldown).

## Formats and interfaces

### 1. MoE checkpoint file format (`.pt`)

`train/kumo/tabular/train_moe.py` writes standalone task checkpoints loadable directly by `KumoTabularMoE` without any `OneHotLinear` key-conversion step:

```python
{
    "model": {
        "row_embedding.cell_embedding.num_freq": Tensor,  # ... dense trunk keys
        "icl_block.layers.8.mlp.norm.weight": Tensor,  # [512]
        "icl_block.layers.8.mlp.router.proj.weight": Tensor,  # [8, 512]
        "icl_block.layers.8.mlp.router.expert_bias": Tensor,  # [8], persistent buffer
        "icl_block.layers.8.mlp.shared_expert.0.weight": Tensor,  # [1024, 512]
        "icl_block.layers.8.mlp.shared_expert.0.bias": Tensor,  # [1024]
        "icl_block.layers.8.mlp.shared_expert.2.weight": Tensor,  # [512, 1024]
        "icl_block.layers.8.mlp.shared_expert.2.bias": Tensor,  # [512]
        "icl_block.layers.8.mlp.w1": Tensor,  # [8, 1024, 512]
        "icl_block.layers.8.mlp.b1": Tensor,  # [8, 1024]
        "icl_block.layers.8.mlp.w2": Tensor,  # [8, 512, 1024]
        "icl_block.layers.8.mlp.b2": Tensor,  # [8, 512]
        # ... layers 9, 10, 11, icl_block.norm, icl_block.head
    },
    "task": "classification",  # or "regression"
    "size": "small",  # "small" | "medium" | "large"
    "precision": "bf16",  # "fp32" | "fp16" | "bf16"
    "moe_config": {
        "moe_layers": (8, 9, 10, 11),
        "num_routed_experts": 8,
        "top_k": 2,
    },
}
```

| Field        | Type                | Description                                                                                                                                       |
| ------------ | ------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------- |
| `model`      | `dict[str, Tensor]` | Complete `_KumoTabularMoE.state_dict()` including persistent `expert_bias` buffers and excluding non-persistent `_step_load` / telemetry buffers. |
| `task`       | `str`               | `"classification"` or `"regression"` (`sdm.Task.value`).                                                                                          |
| `size`       | `str`               | Base Kumo Tabular size key in `MODEL_KWARGS` (`"small"`, `"medium"`, or `"large"`).                                                               |
| `precision`  | `str`               | Resolved training precision (`"fp32"`, `"fp16"`, or `"bf16"`).                                                                                    |
| `moe_config` | `dict[str, Any]`    | Structural MoE hyperparameters (`moe_layers`, `num_routed_experts`, `top_k`) used to instantiate `_KumoTabularMoE`.                               |

Recovery checkpoints in `--checkpoint-dir` (`step-000000001000.pt`) store `{"model", "optimizers", "schedulers", "scaler", "step", "skipped_steps", "moe_config"}`.

### 2. Neural network modules (`sdm/nn/moe.py`)

```python
class RouterMetrics(NamedTuple):
    """Per-layer routing diagnostics computed without hot-path host syncs."""

    load_fractions: (
        Tensor  # [E], float32 share of routed assignments per expert
    )
    normalized_entropy: float  # H(load_fractions) / ln(E) in [0, 1]
    max_over_mean_load: float  # max_i(c_i) / mean(c), 1.0 is uniform
    active_experts: int  # count of experts with c_i > 0
    bias_min: float  # min(expert_bias)
    bias_max: float  # max(expert_bias)
    routed_to_shared_rms: (
        float  # rms(routed_out) / max(rms(shared_out), 1e-12)
    )


class DeepSeekRouter(torch.nn.Module):
    """Auxiliary-loss-free sigmoid top-k router with sign-step nudging bias."""

    def __init__(
        self,
        channels: int,
        num_experts: int,
        top_k: int = 2,
        init_std: float = 0.01,
        eps: float = 1e-9,
        device: torch.device | str | None = None,
        dtype: torch.dtype | None = None,
    ) -> None: ...

    def forward(
        self,
        x: Tensor,  # [..., D]
        *,
        token_mask: Tensor | None = None,  # [...], bool mask for load tracking
    ) -> tuple[Tensor, Tensor]:  # top_indices [..., k], gates [..., k]
        ...

    def reset_step_load(self) -> None: ...

    @torch.no_grad()
    def update_bias(
        self,
        rate: float,
        *,
        counts: Tensor
        | None = None,  # [E], optional pre-reduced global counts
    ) -> Tensor:  # [E], counts used for the update
        ...


class MoEMLP(torch.nn.Module):
    """Pre-norm Mixture-of-Experts MLP with 1 shared expert and E routed experts."""

    def __init__(
        self,
        channels: int,
        hidden_channels: int,
        num_routed_experts: int = 8,
        top_k: int = 2,
        router_init_std: float = 0.01,
        bias: bool = True,
        device: torch.device | str | None = None,
        dtype: torch.dtype | None = None,
    ) -> None: ...

    def forward(
        self,
        x: Tensor,  # [..., D]
        *,
        token_mask: Tensor | None = None,  # [...], bool mask for load tracking
    ) -> Tensor:  # [..., D]
        ...

    def last_metrics(
        self, *, counts: Tensor | None = None
    ) -> RouterMetrics: ...


def upcycle_mlp_to_moe(
    mlp: torch.nn.Sequential,
    *,
    num_routed_experts: int = 8,
    top_k: int = 2,
    routed_init_scale: float = 0.5,
    noise_std: float = 0.01,
    router_init_std: float = 0.01,
    generator: torch.Generator | None = None,
) -> MoEMLP:
    """Convert a Kumo Sequential(RMSNorm, Linear, GELU, Linear) into an MoEMLP."""
```

**Contracts:**

1. `DeepSeekRouter` registers `self.expert_bias: Tensor` (`[num_experts]`, `torch.float32`, `persistent=True`) initialized to zeros and `self._step_load: Tensor` (`[num_experts]`, `torch.int64`, `persistent=False`) initialized to zeros.
2. `DeepSeekRouter` validates `1 <= top_k <= num_experts` at construction (`ValueError` otherwise), since silent clamping would alter active expert counts.
3. `MoEMLP` owns `self.norm = RMSNorm(channels)`, `self.router = DeepSeekRouter(...)`, `self.shared_expert = Sequential(Linear(channels, hidden_channels, bias=bias), GELU(), Linear(hidden_channels, channels, bias=bias))`, and stacked routed parameters `self.w1` (`[E, hidden_channels, channels]`), `self.b1` (`[E, hidden_channels]` or `None`), `self.w2` (`[E, channels, hidden_channels]`), `self.b2` (`[E, channels]` or `None`).
4. `MoEMLP` stores non-persistent scalar `float32` buffers `self._last_shared_rms` and `self._last_routed_rms` (updated under `torch.no_grad()` only when `self.training` is `True`, using detached tensor norms on device with zero `.item()` syncs; converted to Python `float` only when `last_metrics()` is called at logging boundaries).
5. `upcycle_mlp_to_moe` expects a 4-element `Sequential(RMSNorm, Linear, GELU, Linear)` matching `KumoTabularTransformerBlock.mlp` (`TypeError` / `ValueError` if structure mismatches or `not (0.0 <= routed_init_scale <= 1.0)`).

### 3. Kumo Tabular MoE model (`sdm/models/kumo/tabular/moe.py`)

```python
DEFAULT_MOE_LAYERS: tuple[int, ...] = (8, 9, 10, 11)


class KumoTabularMoEBlock(KumoTabularTransformerBlock):
    """KumoTabularTransformerBlock whose MLP is an MoEMLP."""

    def forward(  # type: ignore[override]
        self,
        query: Tensor,
        key_value: Tensor | KVCacheEntry | None = None,
        seqused_key_value: Tensor | None = None,
        attn_mask: Tensor | None = None,
        query_rotation: tuple[Tensor, Tensor] | None = None,
        key_rotation: tuple[Tensor, Tensor] | None = None,
        *,
        is_causal: bool = False,
        return_key_value: bool | Literal["temporary"] = False,
        batch_size_limit: int | Literal["auto"] | None = None,
        out: Tensor | None = None,
        token_mask: Tensor | None = None,
    ) -> Tensor | tuple[Tensor, KVCacheEntry]: ...

    def peak_bytes_per_example(
        self,
        element_size: int,
        query_length: int,
        key_value_length: int | None = None,
    ) -> int: ...


class _KumoTabularMoE(_KumoTabular):
    def __init__(
        self,
        num_classes: int,
        num_quantiles: int,
        *,
        moe_layers: Sequence[int] = DEFAULT_MOE_LAYERS,
        num_routed_experts: int = 8,
        top_k: int = 2,
        **kwargs: Any,
    ) -> None: ...

    def set_train_scope(
        self,
        scope: Literal["moe_only", "moe_and_upper", "full"],
    ) -> None: ...

    def iter_moe_modules(self) -> Iterator[tuple[int, MoEMLP]]: ...


class KumoTabularMoE(KumoTabular):
    """Sparse Mixture-of-Experts variant of KumoTabular."""

    def __init__(
        self,
        task: TaskLike | Iterable[TaskLike] | None = None,
        size: Literal["small", "medium", "large"] = "small",
        *,
        moe_layers: Sequence[int] = DEFAULT_MOE_LAYERS,
        num_routed_experts: int = 8,
        top_k: int = 2,
        checkpoint: Path | str | Mapping[TaskLike, Path | str] | None = None,
        pretrained: bool = False,
        attention_backend: str
        | AttentionBackend
        | Mapping[str, str | AttentionBackend] = "torch",
        device: torch.device | str | None = None,
    ) -> None: ...

    @classmethod
    def from_pretrained_upcycle(
        cls,
        task: TaskLike | Iterable[TaskLike] | None = None,
        size: Literal["small", "medium", "large"] = "small",
        *,
        moe_layers: Sequence[int] = DEFAULT_MOE_LAYERS,
        num_routed_experts: int = 8,
        top_k: int = 2,
        routed_init_scale: float = 0.5,
        noise_std: float = 0.01,
        router_init_std: float = 0.01,
        generator: torch.Generator | None = None,
        attention_backend: str
        | AttentionBackend
        | Mapping[str, str | AttentionBackend] = "torch",
        device: torch.device | str | None = None,
    ) -> KumoTabularMoE: ...

    @classmethod
    def from_checkpoint(
        cls,
        checkpoint: Path | str | Mapping[TaskLike, Path | str],
        *,
        attention_backend: str
        | AttentionBackend
        | Mapping[str, str | AttentionBackend] = "torch",
        device: torch.device | str | None = None,
    ) -> KumoTabularMoE: ...


def upcycle_kumo_network(
    network: _KumoTabular,
    *,
    moe_layers: Sequence[int] = DEFAULT_MOE_LAYERS,
    num_routed_experts: int = 8,
    top_k: int = 2,
    routed_init_scale: float = 0.5,
    noise_std: float = 0.01,
    router_init_std: float = 0.01,
    generator: torch.Generator | None = None,
) -> _KumoTabularMoE:
    """Upcycle a dense _KumoTabular module into _KumoTabularMoE."""
```

**Contracts:**

1. `moe_layers` is normalized to a sorted tuple of unique indices `tuple(sorted(set(moe_layers)))`; any index outside `0 <= idx < num_icl_layers` or empty `moe_layers` raises `ValueError`.
2. `KumoTabularMoE(..., pretrained=True)` without `checkpoint` delegates to `upcycle_kumo_network` on freshly loaded pretrained `KumoTabular(task=task, size=size, pretrained=True)` networks with `noise_std=0.0` (exact dense-equivalent MoE), whereas `from_pretrained_upcycle` defaults to `noise_std=0.01` for training initialization. Passing both `checkpoint is not None` and `pretrained=True` raises `ValueError`.
3. `KumoTabularMoE.from_checkpoint` reads `task`, `size`, and `moe_config` directly from the checkpoint metadata so callers do not have to repeat architecture arguments.

### 4. Optimizer configuration (`train/kumo/tabular/optim.py`)

```python
def configure_moe_optimizers(
    model: torch.nn.Module,
    *,
    lr: float,
    router_lr_mult: float = 5.0,
    warmup_proportion: float,
    max_steps: int,
    lr_end_factor: float,
) -> tuple[
    list[torch.optim.Optimizer], list[torch.optim.lr_scheduler.LambdaLR]
]: ...
```

**Contracts:**

1. `BatchedMuon.step` supports both 2D (`[rows, cols]`) and 3D (`[E, rows, cols]`) parameters. For 3D parameters, updates of shape `[B_params, E, rows, cols]` are flattened to `[B_params * E, rows, cols]` before Newton-Schulz orthogonalization (`scale` computed from `(rows, cols)`), and reshaped back to `[B_params, E, rows, cols]` before `torch._foreach_add_`. If the `muon` parameter list is empty (for instance if only router weights require gradients), `BatchedMuon` is omitted from the returned `optimizers` list rather than constructing an empty optimizer.
2. `configure_moe_optimizers` partitions `parameter.requires_grad` tensors into:
   - **`BatchedMuon` (`lr=lr`, `weight_decay=0.01`, `adjust_lr_fn="match_rms_adamw"`):** `MoEMLP.w1`, `MoEMLP.w2`, `MoEMLP.shared_expert` `Linear.weight`s, and any other trainable 2D `Linear.weight` outside `.y_emb`, `.y_lin`, `.head`, `LogScale`, and `DeepSeekRouter`.
   - **`AdamW` group 1 (`lr=lr * router_lr_mult`, `weight_decay=0.0`):** all trainable `DeepSeekRouter.proj.weight` tensors.
   - **`AdamW` group 2 (`lr=lr`, `weight_decay=0.01`):** trainable `LogScale` parameters and remaining trainable `ndim >= 2` non-frequency parameters (such as `.head` weights or `Embedding.weight` when unfrozen).
   - **`AdamW` group 3 (`lr=lr`, `weight_decay=0.0`):** 1D norms (`RMSNorm.weight`), biases (`b1`, `b2`, `Linear.bias`), and `.num_freq` / `.cat_freq`.

### 5. Training CLI (`train/kumo/tabular/train_moe.py`)

| Flag                                    | Type           | Default                                       | Description                                                                                                                                                                                                                                                                                                                                                  |
| --------------------------------------- | -------------- | --------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| `--task`                                | `Task`         | `classification`                              | `classification` or `regression`.                                                                                                                                                                                                                                                                                                                            |
| `--size`                                | `str`          | `small`                                       | Base Kumo Tabular model size (`small`, `medium`, `large`).                                                                                                                                                                                                                                                                                                   |
| `--init-checkpoint`                     | `Path \| None` | `None`                                        | Optional local dense or MoE `.pt` checkpoint; if omitted, downloads Hugging Face `nvidia/Kumo-Tabular` (`v1.0.1`).                                                                                                                                                                                                                                           |
| `--resume`                              | `Path \| None` | `None`                                        | Resume full training state (`model`, `optimizers`, `schedulers`, `scaler`, `step`, `skipped_steps`).                                                                                                                                                                                                                                                         |
| `--checkpoint-dir`                      | `Path`         | `/data/KumoMoE/checkpoints/moe`               | Directory for recovery checkpoints saved every `--save-interval` steps (retains 5 newest).                                                                                                                                                                                                                                                                   |
| `--output`                              | `Path`         | `/data/KumoMoE/models/ckpt-kumo-small-moe.pt` | Final MoE checkpoint output path.                                                                                                                                                                                                                                                                                                                            |
| `--moe-layers`                          | `str`          | `8,9,10,11`                                   | Comma-separated `ICLBlock` layer indices to upcycle.                                                                                                                                                                                                                                                                                                         |
| `--num-routed-experts`                  | `int`          | `8`                                           | Number of routed experts `E` per MoE layer.                                                                                                                                                                                                                                                                                                                  |
| `--top-k`                               | `int`          | `2`                                           | Active routed experts `k` per row.                                                                                                                                                                                                                                                                                                                           |
| `--routed-init-scale`                   | `float`        | `0.5`                                         | Initial `down_proj` scale for routed experts (`1 - scale` applied to shared expert).                                                                                                                                                                                                                                                                         |
| `--noise-std`                           | `float`        | `0.01`                                        | Relative RMS Gaussian noise multiplier added to routed `w1, w2` at upcycling init.                                                                                                                                                                                                                                                                           |
| `--train-scope`                         | `str`          | `moe_only`                                    | `moe_only`, `moe_and_upper`, or `full`.                                                                                                                                                                                                                                                                                                                      |
| `--lr`                                  | `float`        | `4e-5`                                        | Base learning rate for experts and non-router parameters.                                                                                                                                                                                                                                                                                                    |
| `--router-lr-mult`                      | `float`        | `5.0`                                         | Multiplier applied to `--lr` for `DeepSeekRouter` projections (`2e-4` default).                                                                                                                                                                                                                                                                              |
| `--bias-update-rate`                    | `float`        | `1e-3`                                        | DeepSeek sign-step nudging rate `gamma`.                                                                                                                                                                                                                                                                                                                     |
| `--bias-freeze-proportion`              | `float`        | `0.8`                                         | Fraction of `--max-steps` after which `gamma` freezes to `0.0`.                                                                                                                                                                                                                                                                                              |
| `--max-steps`                           | `int`          | `20_000`                                      | Total optimizer steps.                                                                                                                                                                                                                                                                                                                                       |
| `--min-rows` / `--max-rows`             | `int`          | `400` / `10_240`                              | Sampled table row bounds (set both to `1024` with `--compile` for compiled fixed-length runs).                                                                                                                                                                                                                                                               |
| `--min-train-size` / `--max-train-size` | `float`        | `0.3` / `0.9`                                 | Context split fraction bounds.                                                                                                                                                                                                                                                                                                                               |
| `--replay-small` / `--no-replay-small`  | `bool`         | `True`                                        | Mix shorter tables into variable-length training (`BooleanOptionalAction`; auto-disabled if `min_rows == max_rows`).                                                                                                                                                                                                                                         |
| `--global-batch-size`                   | `int`          | `64`                                          | Datasets per optimizer update across all DDP ranks.                                                                                                                                                                                                                                                                                                          |
| `--group-size`                          | `int`          | `4`                                           | Datasets sharing a layout group per microbatch draw.                                                                                                                                                                                                                                                                                                         |
| `--mem-preserve-threshold`              | `int`          | `2048`                                        | Row threshold enabling activation checkpointing and microbatch shrinking (`0` disables).                                                                                                                                                                                                                                                                     |
| `--warmup-proportion`                   | `float`        | `0.05`                                        | Linear LR warmup fraction.                                                                                                                                                                                                                                                                                                                                   |
| `--lr-end-factor`                       | `float`        | `0.01`                                        | Final cosine LR multiplier.                                                                                                                                                                                                                                                                                                                                  |
| `--grad-clip`                           | `float`        | `1.0`                                         | Global gradient L2 norm clip threshold.                                                                                                                                                                                                                                                                                                                      |
| `--precision`                           | `str`          | `auto`                                        | `auto` (`bf16` on CUDA sm80+, `fp16` on CUDA < sm80, `fp32` on CPU), `fp32`, `fp16`, or `bf16`.                                                                                                                                                                                                                                                              |
| `--log-interval`                        | `int`          | `50`                                          | Step interval for printing loss and router diagnostics.                                                                                                                                                                                                                                                                                                      |
| `--save-interval`                       | `int`          | `1000`                                        | Step interval for saving recovery checkpoints.                                                                                                                                                                                                                                                                                                               |
| Stage-3 prior flags                     | `float`        | Stage-3 defaults                              | `correlated_block_prob=0.3`, `relabel_prob=0.1`, `coarsen_prob=0.1`, `high_cardinality_prob=0.05`, `y_heavy_tail_prob=0.2`, `structured_missingness_prob=0.2`, `mcar_missingness_prob=0.01`, `near_empty_missingness_prob=0.05`, `latent_driver_missingness_prob=0.03`, `softmax_argmax_prob=0.15`, `keep_trivial_prob=0.5`, `min_regression_train_std=0.1`. |

## Behaviour and algorithms

### 1. Upcycling initialization and step-0 functional preservation

Given a pretrained dense `KumoTabularTransformerBlock.mlp` of the form `Sequential(norm_pre, fc1, GELU(), fc2)` where `fc1: Linear(D, 2D)` and `fc2: Linear(2D, D)`:

1. Copy `norm_pre.weight` into `moe.norm.weight`.
2. Copy `(fc1.weight, fc1.bias)` into `moe.shared_expert[0]` and tile across all `E` slices of `(moe.w1, moe.b1)`.
3. Copy `(fc2.weight, fc2.bias)` scaled by `(1.0 - routed_init_scale)` (`0.5`) into `moe.shared_expert[2]`, and copy `(fc2.weight, fc2.bias)` scaled by `routed_init_scale` (`0.5`) into all `E` slices of `(moe.w2, moe.b2)`.
4. If `noise_std > 0.0`, perturb **only** `moe.w1` and `moe.w2` (after step 3's scaling) per expert $e \\in {0, \\dots, E - 1}$:
   $$\\operatorname{rms}(W_e) = \\sqrt{\\frac{1}{|W_e|} \\sum W_e^2}, \\qquad W_e \\leftarrow W_e + \\eta \\cdot \\operatorname{rms}(W_e) \\cdot \\varepsilon_e, \\quad \\varepsilon_e \\sim \\mathcal{N}(0, 1)$$
   drawn using `generator` (if provided) on CPU or the target device consistently. `moe.b1`, `moe.b2`, and `moe.shared_expert` receive zero noise.

When `noise_std == 0.0`, for any routing gate vector satisfying $\\sum\_{j=1}^k g_j = 1$:
$$y\_{\\text{MoE}}(x) = (1 - \\alpha) f\_{\\text{pre}}(u) + \\sum\_{j=1}^k g_j \\left(\\alpha f\_{\\text{pre}}(u)\\right) = f\_{\\text{pre}}(u)$$
preserving the dense pretrained network's forward predictions up to floating-point rounding.

### 2. DeepSeek-V3 sigmoid routing and load counting

For input tensor `x` of shape `[..., D]`:

1. Normalize once: `u = self.norm(x)` (`[..., D]`).
2. Cast `u` to `torch.float32` for router projection: `logits = F.linear(u.float(), self.proj.weight.float())` (`[..., E]`), `scores = logits.sigmoid()` (`[..., E]`).
3. Compute biased selection scores without altering `scores`: `selection_scores = scores + self.expert_bias` (`[..., E]`).
4. Select `top_indices = selection_scores.topk(self.top_k, dim=-1).indices` (`[..., k]`).
5. Gather true affinities `top_scores = scores.gather(dim=-1, index=top_indices)` (`[..., k]`) and normalize:
   $$g = \\frac{s\_{\\text{top}}}{\\sum\_{j=1}^k s\_{\\text{top}, j} + \\epsilon}$$
   Cast `gates = g.to(u.dtype)`.
6. If `self.training` is `True`:
   - Flatten `top_indices` to `[N, k]`. If `token_mask is not None`, index/filter rows with `token_mask.reshape(-1)`—wait: to avoid dynamic boolean indexing host syncs (`x[mask]` triggers nonzero stream sync on CUDA!), compute masked load counts without boolean indexing by mapping masked-out tokens to a sentinel bin `E`:
     ```python
     valid = token_mask.reshape(-1, 1)  # [N, 1] bool
     bins = torch.where(valid, top_indices.reshape(-1, k), num_experts)
     counts = torch.bincount(bins.reshape(-1), minlength=num_experts + 1)[
         :num_experts
     ]
     self._step_load.add_(counts)
     ```
     This counts only valid supervised tokens while performing **zero** host-device synchronizations and remaining `torch.compile(fullgraph=True)` compatible.

### 3. Vectorized expert execution (grouped GEMM + zero-sync two-GEMM fallback)

Given flattened `u_flat` of shape `[N, D]`, `top_indices` `[N, k]`, and `gates` `[N, k]`:

- **Empty input (`N == 0`, e.g. final `ICLBlock` layer during `fit()`):** Return `u_flat.new_zeros(u.shape)` immediately (adding a zero-multiplied parameter sum when `torch.is_grad_enabled()` so autograd graphs stay connected).
- **CUDA grouped-GEMM fast path (`_can_use_grouped_mm`):** Active when `hasattr(torch, "_grouped_mm")`, `u_flat.is_cuda`, `u_flat.dtype in (torch.bfloat16, torch.float16)`, and `torch.cuda.get_device_capability(u_flat.device)[0] >= 8`:
  1. Flatten `M = N * k`, `flat_experts = top_indices.reshape(-1)`, `flat_gates = gates.reshape(-1)`.
  2. `perm = flat_experts.argsort()`, `sorted_experts = flat_experts.index_select(0, perm)`, `token_ids = perm.div(k, rounding_mode="floor")`, `x_perm = u_flat.index_select(0, token_ids)` (`[M, D]`).
  3. `offs = torch.bincount(flat_experts, minlength=E).cumsum(0).to(torch.int32)` (`[E]`, on device).
  4. `_GroupedLinear.apply(x_perm, self.w1, offs)` computes `torch._grouped_mm(x_perm, self.w1.transpose(-1, -2), offs=offs)` (`[M, 2D]`), with custom backward computing `grad_x = torch._grouped_mm(grad_out, w, offs=offs)` and `grad_w = torch._grouped_mm(x_perm.T, grad_out, offs=offs).transpose(-1, -2)`.
  5. Add `self.b1.index_select(0, sorted_experts)` (if `b1 is not None`), apply `F.gelu`, run `_GroupedLinear.apply(h, self.w2, offs)`, add `self.b2.index_select(0, sorted_experts)` (if `b2 is not None`), multiply by `flat_gates.unsqueeze(-1)`, and scatter-sum back into `routed_out = u_flat.new_zeros((N, D))` via `routed_out.index_add_(0, token_ids, y_perm)`.
- **Universal zero-sync chunked two-GEMM fallback (FP32, sm75 Turing, MPS, CPU):**
  Processes `u_flat` in slices of at most `_FALLBACK_CHUNK_TOKENS = 2048` rows (bounding temporary workspace to `<= 32 MB` in FP16/BF16):
  1. Build dense sparse-gate matrix `weights = u_chunk.new_zeros((C_n, E)).scatter_(1, idx_chunk, gates_chunk)` (`[C_n, E]`, exact because `top_k` indices per row are distinct).
  2. Run one fused up-projection GEMM: `h = F.gelu(F.linear(u_chunk, self.w1.flatten(0, 1), None if self.b1 is None else self.b1.flatten())).view(C_n, E, 2 * D)`.
  3. Weight post-activation hidden states by `weights.unsqueeze(-1)` and flatten to `[C_n, E * 2 * D]`.
  4. Run one fused down-projection GEMM: `y_chunk = F.linear(h, self.w2.permute(1, 0, 2).reshape(D, E * 2 * D))`, plus `weights @ self.b2` when `self.b2 is not None`.
     Because $\\sum_e w\_{n,e} (W\_{2,e} h\_{n,e} + b\_{2,e}) = \\sum_e W\_{2,e}(w\_{n,e} h\_{n,e}) + \\sum_e w\_{n,e} b\_{2,e}$, this fallback is algebraically identical to the grouped-GEMM path, triggers zero host syncs, and compiles cleanly with `torch.compile(fullgraph=True)`.

Finally, `shared_out = self.shared_expert(u_flat)`, and `MoEMLP.forward` returns `(shared_out + routed_out).view_as(x)`. When `self.training` is `True`, detached RMS norms of `shared_out` and `routed_out` are written to `self._last_shared_rms` and `self._last_routed_rms` under `torch.no_grad()`.

### 4. End-of-step DDP load reduction and nudging-bias schedule

In `train/kumo/tabular/train_moe.py`:

1. **Start of step:** Call `router.reset_step_load()` on all MoE layers alongside `optimizer.zero_grad(set_to_none=True)`. Doing this at the start of every step guarantees that if the previous step skipped its optimizer update due to a non-finite gradient norm, stale counts never carry over.
2. **Microbatch accumulation:** `_step_load` accumulates across all `groups` and microbatches of the global step.
3. **Skipped non-finite step:** If `not norm.isfinite()`, `scaler.update()` runs and the loop `continue`s **without** updating `expert_bias`.
4. **Bias update (after `scaler.step(optimizer)`):**
   - Stack `[moe.router._step_load for _, moe in model.iter_moe_modules()]` into `loads: Tensor` of shape `[L_moe, E]`.
   - If `world_size > 1`, run a single `dist.all_reduce(loads, op=dist.ReduceOp.SUM)`.
   - Determine current bias rate:
     $$\\gamma(t) = \\begin{cases} \\gamma_0 & \\text{if } t < \\lfloor p\_{\\text{freeze}} \\cdot T\_{\\max} \\rfloor \\ 0.0 & \\text{otherwise} \\end{cases}$$
     where $t$ is the 0-indexed step before incrementing (`--bias-update-rate` $\\gamma_0 = 10^{-3}$, `--bias-freeze-proportion` $p\_{\\text{freeze}} = 0.8$).
   - For each MoE layer $l$ with global count vector $c = \\text{loads}[l].\\text{float}()$:
     - If $\\gamma(t) > 0$ and $\\sum_i c_i > 0$, let $\\bar{c} = \\frac{1}{E} \\sum\_{i=1}^E c_i$ and update:
       $$b_i \\leftarrow b_i + \\gamma(t) \\cdot \\operatorname{sign}(\\bar{c} - c_i), \\qquad b \\leftarrow b - \\frac{1}{E} \\sum\_{j=1}^E b_j$$

### 5. Frozen prefix under `torch.no_grad()` and last-layer compile mask

`_KumoTabularMoE` subclasses `_KumoTabular` and uses `_MoEICLBlock(ICLBlock)`:

1. `set_train_scope(scope)` sets `requires_grad` across the model:
   - `"moe_only"`: `requires_grad = False` everywhere except `icl_block.layers[i].mlp` for `i in moe_layers`.
   - `"moe_and_upper"`: `requires_grad = False` before `first_moe = min(moe_layers)`, and `requires_grad = True` for `icl_block.layers[first_moe:]`, `icl_block.norm`, and `icl_block.head` (plus any `MoEMLP` in `moe_layers`).
   - `"full"`: `requires_grad = True` on all floating-point trainable parameters (keeping `RotaryEmbedding` buffers frozen as in dense `_KumoTabular`).
2. `_KumoTabularMoE` computes `_frozen_prefix_layers: int`: when no parameter in `row_embedding`, `row_project`, `icl_block.y_emb`, `icl_block.y_lin`, or `icl_block.layers[:first_moe]` has `requires_grad=True`, `_frozen_prefix_layers = first_moe`; otherwise `0` (if `row_embedding`/`row_project` are frozen while `first_moe == 0`, `row_embedding` and `row_project` still run under `torch.no_grad()`).
3. In `_KumoTabularMoE.forward_train`, when `row_embedding` and `row_project` have no trainable parameters, they execute inside `with torch.no_grad():`, and `_MoEICLBlock.forward` runs `y_emb`/`y_lin` plus `self.layers[:_frozen_prefix_layers]` inside `with torch.no_grad():`, detaching `x` cleanly at the boundary before entering layer `_frozen_prefix_layers`. Because no parameter upstream of that boundary requires gradients, all gradients for trainable parameters downstream are mathematically exact while eliminating `RowEmbedding`'s 3D cell-token activation graph.
4. In `_MoEICLBlock.forward`, on `last_layer` (`i == len(self.layers) - 1`), when `context_mask is not None` (`train_size is not None` under `--compile`) and `isinstance(layer, KumoTabularMoEBlock)`, `_MoEICLBlock` passes `token_mask=~context_mask` to `layer(...)` so unsupervised context rows `< train_size` do not pollute `last_layer`'s router `_step_load`.

### 6. Checkpoint loading compatibility (`Embedding` vs `OneHotLinear`)

Pretrained Hugging Face `nvidia/Kumo-Tabular` checkpoints store `row_embedding.y_emb.weight` and `icl_block.y_emb.weight` as standard `torch.nn.Embedding(10, D)` tensors of shape `[10, D]`. Unlike from-scratch `train/kumo/tabular/train.py`, `train_moe.py` keeps `torch.nn.Embedding` directly so upcycled checkpoints match `KumoTabularMoE`'s inference `state_dict` 1-to-1. If a user supplies `--init-checkpoint` pointing to a raw `train.py` recovery checkpoint containing `OneHotLinear` keys (`*.y_emb.bias` of shape `[D]` and `*.y_emb.weight` of shape `[D, 10]`), the loader folds `weight.T.contiguous() + bias` automatically before calling `load_state_dict`.

## Changes to existing modules

### `sdm/nn/__init__.py`

Export `RouterMetrics`, `DeepSeekRouter`, `MoEMLP`, and `upcycle_mlp_to_moe` in dependency order after `SwiGLU`.

### `sdm/models/kumo/tabular/batching.py`

In `_row_bytes`, inspect all `icl.layers` (taking `max(layer.peak_bytes_per_example(...))` across `icl.layers` instead of only `icl.layers[0]`) so `estimate_fit_batch_size` and `estimate_predict_batch_size` reflect the larger workspace of late-layer `KumoTabularMoEBlock`s while remaining identical for dense `KumoTabular`.

### `sdm/models/kumo/tabular/__init__.py`, `sdm/models/kumo/__init__.py`, `sdm/models/__init__.py`

Export `KumoTabularMoE` alongside `KumoTabular` in dependency order (`KumoTabular` first, then `KumoTabularMoE`).

### `train/kumo/tabular/optim.py`

1. Extend `BatchedMuon.step` to handle 3D parameter tensors `[E, rows, cols]` alongside 2D `[rows, cols]` tensors without changing 2D update math.
2. Add `configure_moe_optimizers` implementing differential router LR (`lr * router_lr_mult`, `weight_decay=0.0` in `AdamW`) and `BatchedMuon` assignment for 2D/3D expert matrices.

### `benchmark/tabular/model.py` and `benchmark/tabular/beyondarena/main.py`

1. Add `SDMKumoTabularSmallMoEModel(SDMKumoTabularSmallModel)` (`ag_key = "SDM-KUMO-TABULAR-SMALL-MOE"`, `ag_name = "SDMKumoTabularSmallMoE"`) and `"kumo-tabular-small-moe"` in `MODEL_CONFIGS`, resolving task checkpoints from model hyperparameters (`moe_cls_checkpoint`, `moe_reg_checkpoint`) or environment variables (`SDM_KUMO_MOE_CLS_CKPT`, `SDM_KUMO_MOE_REG_CKPT`), falling back to zero-noise `KumoTabularMoE.from_pretrained_upcycle(noise_std=0.0)` only when explicitly requested via `allow_untrained_upcycle=True` (raising a clear `ValueError` otherwise so benchmarks never accidentally evaluate an untrained model).
2. Add `--moe-cls-checkpoint` and `--moe-reg-checkpoint` CLI options to `benchmark/tabular/beyondarena/main.py` forwarded into `config` when `--model kumo-tabular-small-moe` is selected.

### `train/kumo/tabular/README.md`

Add a pointer to `docs/MOE_DESIGN.md` during design mode, and expand with runnable classification, regression, and `--compile` upcycling commands in Wave 4.

## Randomness, determinism, and conventions

- **Upcycling seed control:** `upcycle_mlp_to_moe`, `upcycle_kumo_network`, and `KumoTabularMoE.from_pretrained_upcycle` accept an optional `generator: torch.Generator | None`. In `train_moe.py`, rank 0 and all DDP ranks initialize upcycling noise with `torch.Generator(device="cpu").manual_seed(args.seed)` (before moving/casting or generating on CPU and copying to device) so all DDP ranks start with bit-identical initial expert weights even before `DDP` broadcasts parameters.
- **Auto precision selection:** `--precision auto` resolves to `"bf16"` when `device.type == "cuda"` and `torch.cuda.get_device_capability(device)[0] >= 8`, `"fp16"` (with `GradScaler` enabled) when `device.type == "cuda"` and capability `< 8` (such as Turing sm75 GPUs where FP16 uses Tensor Cores), and `"fp32"` on CPU.
- **CUDA hot-path discipline (`AGENTS.md`):** No `.item()`, `.cpu()`, `.numpy()`, or dynamic boolean indexing (`tensor[mask]`) inside `DeepSeekRouter.forward`, `MoEMLP.forward`, or `_KumoTabularMoE.forward` / `forward_train`. Host reads occur only inside `last_metrics()` and logging blocks on `step % args.log_interval == 0`.
- **Code & style conventions:** Every new `.py` file starts with the two-line NVIDIA Apache-2.0 SPDX header (`verify-copyright`), obeys Ruff 79-character line limits and absolute imports, passes `ty` type checks, orders `__init__.py` `__all__` in dependency order, and avoids hard line wraps inside Markdown list items.

## Decisions and alternatives considered

| Topic                                                     | Chosen                                                                                                                                                | Alternatives considered                                                                                                             | Why                                                                                                                                                                                                                         |
| --------------------------------------------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------- | ----------------------------------------------------------------------------------------------------------------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Upcycled layers                                           | Last 4 `ICLBlock` layers (`moe_layers=(8, 9, 10, 11)` of `0..11`), configurable                                                                       | Last 6 `ICLBlock` layers (`6..11`); also upcycling `icl_block.head` or `RowEmbedding`                                               | Concentrates capacity in late dataset-level reasoning while keeping layers `0..7` and `RowEmbedding` frozen under `torch.no_grad()`.                                                                                        |
| Routing granularity                                       | Per-row (token-level) routing on normalized row states `u`                                                                                            | Dataset-level mean-pooled context routing; hybrid row + context summary                                                             | Per-row states in layers `8..11` already encode dataset context via cross-attention, allow within-table specialization, and preserve 100% `forward()` vs `fit()`/`predict()` KV-cache equivalence without changing `Cache`. |
| Expert topology                                           | `1` shared + `8` routed experts, `top_k=2` (`3` active MLPs/row, `+29.41M` params)                                                                    | `1` shared + `4` routed (`top_k=1`); `1` shared + `8` routed (`top_k=1`)                                                            | Gives rich combinatorial expert pairs ($\\binom{8}{2} = 28$ combinations) alongside a stable shared anchor while keeping total model size ~56.9M.                                                                           |
| Step-0 residual scaling                                   | Bake `0.5 / 0.5` split into `down_proj` (`W2, b2`) at init with normalized top-$k$ gates ($\\sum g_j = 1$)                                            | Equal `1 / (1 + top_k)` share (`1/3` each); `1.0x` shared + near-zero routed `down_proj`; unscaled `1 + 1`                          | Avoids doubling residual norm across 4 blocks at step 0, retains full pretrained `W1` and `W2` feature directions in all experts, and imposes no permanent output cap during training.                                      |
| Symmetry-breaking noise                                   | Relative RMS Gaussian noise `0.01 * rms(W) * N(0, 1)` on routed `w1, w2` weights only; biases & shared expert untouched                               | Noise on weights and biases; multiplicative weight noise `W * (1 + eps)`                                                            | Breaks router zero-gradient symmetry across layers of different scales, perturbs near-zero entries unlike multiplicative noise, and avoids shifting activation thresholds or corrupting the shared anchor.                  |
| Router & load balancing                                   | DeepSeek-V3 sigmoid affinities, `TopK(s + b, k)`, normalized `s_top / sum(s_top)`, sign-step `b` update + mean-centering                              | Softmax before top-$k$; auxiliary sequence-level balance loss                                                                       | Sigmoid avoids competition with unselected experts, auxiliary-loss-free bias balancing avoids gradient interference with the prediction loss, and mean-centering keeps `expert_bias` bounded.                               |
| Bias step-size schedule                                   | `gamma = 1e-3` for first 80% of steps, frozen to `0.0` for final 20% cooldown                                                                         | Constant `1e-3` throughout; cosine decay of `gamma`                                                                                 | Matches DeepSeek-V3 practice: active load balancing while representations specialize, then stationary routing boundaries while LR cools down.                                                                               |
| Trainable parameter scope                                 | `moe_only` default with exact `torch.no_grad()` prefix `< min(moe_layers)`, configurable `--train-scope {moe_only, moe_and_upper, full}`              | `moe_and_upper` default; two-phase router-only warmup then expert unfreezing                                                        | Eliminates ~80% activation VRAM (`RowEmbedding` cell tensors), anchors pretrained attention KV caches against forgetting, and still supports upper-layer co-adaptation ablations via CLI.                                   |
| Optimizer & router LR                                     | Extended 3D `BatchedMuon` for expert weights + `AdamW` (`5x` LR, `0.0` weight decay) for routers                                                      | Pure `AdamW` for all parameters                                                                                                     | Preserves Kumo Tabular's native Newton-Schulz matrix optimization on expert FFNs while letting randomly initialized routers form boundaries rapidly without orthogonalization distortion.                                   |
| Tasks, prior & sequence length                            | Both `classification` & `regression`, full Stage-3 prior transforms, `400..10_240` rows default + fixed-`1024` `--compile` preset                     | Fixed-`1024` only; simplified Stage-1 prior; classification only                                                                    | Pretrained Kumo-S is post-Stage-3; full Stage-3 transforms prevent capability regression and supply the causal diversity needed for expert specialization.                                                                  |
| Public `sdm` exposure                                     | Dedicated `KumoTabularMoE(KumoTabular)` subclass + `MoEMLP` in `sdm/nn/moe.py`                                                                        | Adding `moe_*` kwargs directly to `KumoTabular`; keeping MoE private to `train/`                                                    | Keeps upstream `KumoTabular` untouched while inheriting `ICLModel` `fit`/`predict`, `compile`, `ECOC`, and `default_recipe` contracts cleanly.                                                                              |
| Diagnostics & evaluation                                  | Per-layer router telemetry in training logs + BeyondArena/TabArena benchmark adapter                                                                  | Training telemetry only; periodic synthetic validation loop during training                                                         | Surfaces dead experts, bias saturation, or shared-expert dominance immediately during runs and plugs trained checkpoints directly into SDM's benchmark suite.                                                               |
| Training entrypoint                                       | Dedicated `train/kumo/tabular/train_moe.py`                                                                                                           | In-place `--moe-*` flags in `train/kumo/tabular/train.py`                                                                           | Keeps reference from-scratch pretraining script clean and avoids `OneHotLinear` vs HF `Embedding` friction.                                                                                                                 |
| Default hyperparameters                                   | `lr=4e-5` (`2e-4` router), `20_000` steps, `batch_size=64`, `group_size=4`, `warmup=5%`, `grad_clip=1.0`, `precision=auto`                            | Stage-2 `40_000` steps / `batch_size=128` / `bf16` fixed; Stage-3 `lr=1e-5`                                                         | Tuned for pretrained FFN upcycling with fast router convergence and hardware-aware `bf16`/`fp16` Tensor Core selection.                                                                                                     |
| Design document location                                  | `docs/MOE_DESIGN.md`                                                                                                                                  | `sdm/models/kumo/tabular/MOE_DESIGN.md`; repo root `MOE_DESIGN.md`                                                                  | User's choice; sits cleanly in `docs/` outside Sphinx's `docs/source/` directory.                                                                                                                                           |
| Checkpoint device init & GQA `train_size` masking         | Materialize `_KumoTabularMoE` on target device before `load_state_dict`; mask both GQA passes (`context_mask` / `~context_mask`) under `train_size`   | Meta-device init + `assign=True` (leaves non-persistent buffers on `meta`); masking only `last_layer` under GQA                     | Keeps non-persistent `_step_load` / RMS buffers on target device and makes GQA compiled load counts match unpadded execution across all layers.                                                                             |
| BeyondArena / TabArena MoE checkpoint cache directory key | Format MoE checkpoint paths in `result_dir` variant subdirectory as `<stem>-<sha256(resolved_path)[:8]>`                                              | Raw full path string (introduces `/` nested paths) or omitting checkpoint from `result_dir` (collides in TabArena positional cache) | Keeps BeyondArena / TabArena output flat under `outer_model/<variant>` for `evaluate.py` discovery while avoiding collisions across checkpoints.                                                                            |
| Long-term storage root (`/data/KumoMoE`)                  | Default recovery checkpoints, final `.pt` models, logs, and BeyondArena/TabArena evaluations to `/data/KumoMoE/{checkpoints,models,logs,evaluations}` | Writing checkpoints and benchmark results inside the repository working tree                                                        | User's choice; stores large checkpoints and evaluation artifacts on the server's `/data` long-term storage volume.                                                                                                          |

## Implementation phases

Phases form a dependency graph and are grouped into waves. Every phase in a wave depends only on phases in earlier waves and owns a disjoint set of files, so a wave can run in parallel (one sub agent per phase, "run wave N") or phase by phase. A wave is one commit and leaves the full test suite passing. Status: `[ ]` to do, `[x]` done (a wave with its commit hash).

### Task graph

| Phase | Title                                            | Depends on | Wave | Owns files                                                                                                                                                                            |
| ----- | ------------------------------------------------ | ---------- | ---- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| 1     | MoE MLP and DeepSeek router in `sdm.nn`          | none       | 1    | `sdm/nn/moe.py`, `sdm/nn/__init__.py`, `test/nn/test_moe.py`                                                                                                                          |
| 2     | `KumoTabularMoE` model and upcycling initializer | 1          | 2    | `sdm/models/kumo/tabular/moe.py`, `test/models/kumo/tabular/test_moe.py`                                                                                                              |
| 3     | 3D `BatchedMuon` and MoE optimizer configuration | 1          | 2    | `train/kumo/tabular/optim.py`, `test/models/kumo/tabular/test_moe_optim.py`                                                                                                           |
| 4     | Package exports and batch-size estimation        | 2          | 3    | `sdm/models/kumo/tabular/__init__.py`, `sdm/models/kumo/__init__.py`, `sdm/models/__init__.py`, `sdm/models/kumo/tabular/batching.py`, `test/models/kumo/tabular/test_moe_exports.py` |
| 5     | Upcycling training loop and router diagnostics   | 2, 3       | 3    | `train/kumo/tabular/train_moe.py`, `test/models/kumo/tabular/test_train_moe.py`                                                                                                       |
| 6     | BeyondArena and TabArena benchmark adapter       | 2          | 3    | `benchmark/tabular/model.py`, `benchmark/tabular/beyondarena/main.py`                                                                                                                 |
| 7     | End-to-end integration tests and training docs   | 4, 5, 6    | 4    | `test/models/kumo/tabular/test_moe_integration.py`, `train/kumo/tabular/README.md`                                                                                                    |

### Wave 1: MoE neural building blocks [x] (ba24d96)

Phases: 1. Parallel: single phase. Integration check after the wave: `.venv/bin/python -m pytest test/nn/test_moe.py`.

#### Phase 1: MoE MLP and DeepSeek router in `sdm.nn` [x]

- **Goal:** Provide `RouterMetrics`, `DeepSeekRouter`, `MoEMLP`, and `upcycle_mlp_to_moe` in `sdm.nn` with grouped-GEMM / zero-sync two-GEMM execution, step-0 preservation, RMS symmetry-breaking noise, and sign-step bias updates.
- **Depends on:** none.
- **Owns files:** `sdm/nn/moe.py`, `sdm/nn/__init__.py`, `test/nn/test_moe.py`.
- **Contracts used:** `RMSNorm` from `sdm.nn.rms_norm`, module signatures in [Neural network modules](#2-neural-network-modules-sdmnnmoepy), and algorithms in [Behaviour and algorithms](#behaviour-and-algorithms) sections 1–3.
- **Work:** Implement `RouterMetrics`, `DeepSeekRouter`, `_GroupedLinear(torch.autograd.Function)` around `torch._grouped_mm` (gated on sm80+ CUDA FP16/BF16), the chunked two-GEMM zero-sync fallback (`_FALLBACK_CHUNK_TOKENS = 2048`), `MoEMLP`, and `upcycle_mlp_to_moe` in `sdm/nn/moe.py`; re-export public symbols in `sdm/nn/__init__.py` in dependency order.
- **Tests:** Add `test/nn/test_moe.py` covering step-0 exact output preservation (`noise_std=0.0`), routed weight RMS perturbation scale with untouched biases/shared expert, nudging bias affecting selection indices without changing un-nudged gate ratios, masked load counting (`token_mask`), sign-step `update_bias` + mean-centering, empty-token `(0, D)` forward/backward, grouped-GEMM vs fallback forward/backward parity, and `torch.compile(fullgraph=True)` execution.
- **Done when:** `.venv/bin/python -m pytest test/nn/test_moe.py` passes on CPU and CUDA (if available) with zero Ruff or `ty` errors.
- **Out of scope:** `KumoTabularMoE` model wrapper, training scripts, and benchmark adapters.

### Wave 2: Model wrapper and 3D Muon optimizer [x] (59189bc)

Phases: 2, 3. Parallel: yes. Integration check after the wave: `.venv/bin/python -m pytest test/nn/test_moe.py test/models/kumo/tabular/test_moe.py test/models/kumo/tabular/test_moe_optim.py`.

#### Phase 2: `KumoTabularMoE` model and upcycling initializer [x]

- **Goal:** Implement `KumoTabularMoEBlock`, `_MoEICLBlock`, `_KumoTabularMoE`, `KumoTabularMoE`, and `upcycle_kumo_network` with exact `torch.no_grad()` frozen-prefix execution, checkpoint serialization, and full `ICLModel` `fit`/`predict`/`compile` support.
- **Depends on:** 1.
- **Owns files:** `sdm/models/kumo/tabular/moe.py`, `test/models/kumo/tabular/test_moe.py`.
- **Contracts used:** `MoEMLP` and `upcycle_mlp_to_moe` from `sdm.nn`, `KumoTabular` and `_KumoTabular` from `sdm.models.kumo.tabular.model`, `ICLBlock` from `sdm.models.kumo.tabular.icl`, `KumoTabularTransformerBlock` from `sdm.models.kumo.tabular.block`, and interfaces in [Kumo Tabular MoE model](#3-kumo-tabular-moe-model-sdmmodelskumotabularmoepy).
- **Work:** Implement `sdm/models/kumo/tabular/moe.py` including `DEFAULT_MOE_LAYERS = (8, 9, 10, 11)`, `KumoTabularMoEBlock` (forwarding `token_mask` to `MoEMLP` and scaling `peak_bytes_per_example` for active experts), `_MoEICLBlock` (running frozen prefix layers under `torch.no_grad()` and passing `token_mask=~context_mask` on the final layer when `train_size is not None`), `_KumoTabularMoE` (`set_train_scope`, `iter_moe_modules`), `upcycle_kumo_network`, and `KumoTabularMoE` (`__init__`, `from_pretrained_upcycle`, `from_checkpoint`, and `OneHotLinear` key folding when loading legacy checkpoints).
- **Tests:** Add `test/models/kumo/tabular/test_moe.py` checking dense-to-MoE zero-noise parity across classification (including >10 classes via `ECOC`) and regression, one-shot `forward()` vs `fit()`/`predict()` KV-cache parity, `set_train_scope` (`moe_only`, `moe_and_upper`, `full`) exact gradient parity against an unfrozen reference forward/backward, last-layer `train_size` load masking, checkpoint round-tripping via `from_checkpoint`, and `model.compile(fullgraph=True)`.
- **Done when:** `.venv/bin/python -m pytest test/models/kumo/tabular/test_moe.py` passes and Ruff / `ty` report no issues.
- **Out of scope:** Top-level `sdm.models` `__init__.py` re-exports, `batching.py` edits, optimizer code, and CLI training scripts.

#### Phase 3: 3D `BatchedMuon` and MoE optimizer configuration [x]

- **Goal:** Extend `BatchedMuon` to orthogonalize 3D stacked expert tensors `[E, rows, cols]` and add `configure_moe_optimizers` with differential router `AdamW` learning rate.
- **Depends on:** 1.
- **Owns files:** `train/kumo/tabular/optim.py`, `test/models/kumo/tabular/test_moe_optim.py`.
- **Contracts used:** `DeepSeekRouter` and `MoEMLP` from `sdm.nn`, `LogScale` from `sdm.nn`, and contracts in [Optimizer configuration](#4-optimizer-configuration-trainkumotabularoptimpy).
- **Work:** Update `BatchedMuon.step` in `train/kumo/tabular/optim.py` so 3D parameters `[E, rows, cols]` unbind/flatten across `(B_params, E)` into `[B_params * E, rows, cols]` for batched Newton-Schulz iterations (using `(rows, cols)` for transpose and `match_rms_adamw` scale) and reshape updates back to `[E, rows, cols]`; implement `configure_moe_optimizers` routing 2D/3D expert weights to `BatchedMuon`, `DeepSeekRouter.proj.weight` to `AdamW(lr=lr * router_lr_mult, weight_decay=0.0)`, and remaining trainable parameters to `AdamW(lr=lr)` decay/no-decay groups while omitting `BatchedMuon` if no Muon parameters require gradients.
- **Tests:** Add `test/models/kumo/tabular/test_moe_optim.py` verifying that 3D `BatchedMuon` produces identical updates to running 2D `BatchedMuon` on each expert slice independently, that `configure_moe_optimizers` assigns `MoEMLP` and `DeepSeekRouter` parameters to the exact expected optimizer groups and learning rates, and that frozen parameters (`requires_grad=False`) are excluded.
- **Done when:** `.venv/bin/python -m pytest test/models/kumo/tabular/test_moe_optim.py` passes and existing `configure_optimizers` behavior remains intact.
- **Out of scope:** `sdm/models/` files and `train_moe.py`.

### Wave 3: Exports, training pipeline, and benchmark adapter [x] (ebeb7b2)

Phases: 4, 5, 6. Parallel: yes. Integration check after the wave: `.venv/bin/python -m pytest test/nn/test_moe.py test/models/kumo/tabular/test_moe.py test/models/kumo/tabular/test_moe_optim.py test/models/kumo/tabular/test_moe_exports.py test/models/kumo/tabular/test_train_moe.py`.

#### Phase 4: Package exports and batch-size estimation [x]

- **Goal:** Expose `KumoTabularMoE` at public package roots (`sdm.models`, `sdm.models.kumo`, `sdm.models.kumo.tabular`) and update batch-size memory estimation for mixed dense/MoE `ICLBlock` stacks.
- **Depends on:** 2.
- **Owns files:** `sdm/models/kumo/tabular/__init__.py`, `sdm/models/kumo/__init__.py`, `sdm/models/__init__.py`, `sdm/models/kumo/tabular/batching.py`, `test/models/kumo/tabular/test_moe_exports.py`.
- **Contracts used:** `KumoTabularMoE` and `KumoTabularMoEBlock` from `sdm.models.kumo.tabular.moe`, and `_row_bytes` in `sdm/models/kumo/tabular/batching.py`.
- **Work:** Re-export `KumoTabularMoE` in `sdm/models/kumo/tabular/__init__.py`, `sdm/models/kumo/__init__.py`, and `sdm/models/__init__.py` in dependency order; update `_row_bytes` in `sdm/models/kumo/tabular/batching.py` to take the maximum `peak_bytes_per_example` across all `icl.layers` rather than only `icl.layers[0]`.
- **Tests:** Add `test/models/kumo/tabular/test_moe_exports.py` asserting public import paths (`from sdm.models import KumoTabularMoE`) and verifying `estimate_fit_batch_size` / `estimate_predict_batch_size` return valid positive capacities on `KumoTabularMoE` (and reflect higher workspace bytes than dense `KumoTabular` when `top_k >= 1`).
- **Done when:** `.venv/bin/python -m pytest test/models/kumo/tabular/test_moe_exports.py test/models/kumo/tabular/test_batching.py` passes.
- **Out of scope:** Training scripts and benchmark files.

#### Phase 5: Upcycling training loop and router diagnostics [x]

- **Goal:** Implement `train/kumo/tabular/train_moe.py` supporting single-GPU and DDP sparse upcycling on the Stage-3 SCM prior for classification and regression, recovery/output checkpointing, nudging-bias scheduling, and per-layer router diagnostics.
- **Depends on:** 2, 3.
- **Owns files:** `train/kumo/tabular/train_moe.py`, `test/models/kumo/tabular/test_train_moe.py`.
- **Contracts used:** `_KumoTabularMoE`, `KumoTabularMoE`, and `upcycle_kumo_network` from `sdm.models.kumo.tabular.moe`, `configure_moe_optimizers` from `train.kumo.tabular.optim`, `PriorDataset` from `train.kumo.tabular.loader`, `make_prior` from `train.kumo.tabular.prior`, and CLI/algorithm contracts in [Training CLI](#5-training-cli-trainkumotabulartrain_moepy) and [Behaviour and algorithms](#behaviour-and-algorithms) sections 4–6.
- **Work:** Build `train/kumo/tabular/train_moe.py` with all specified CLI flags, `--precision auto` hardware detection, deterministic CPU-seeded `upcycle_kumo_network` initialization (from HF `nvidia/Kumo-Tabular` or `--init-checkpoint`), `set_train_scope`, optional activation checkpointing on trainable blocks when `num_rows > mem_preserve_threshold`, start-of-step `reset_step_load()`, DDP `all_reduce` of `_step_load`, 80%-freeze `update_bias` schedule, periodic recovery checkpoints, final standalone MoE checkpoint saving, and structured router telemetry formatting (`entropy`, `max/mean`, `active`, `bias[min,max]`, `routed/shared_rms`). Expose helper functions (`resolve_precision`, `bias_rate_at_step`, `step_router_biases`, `format_router_diagnostics`) for direct unit testing.
- **Tests:** Add `test/models/kumo/tabular/test_train_moe.py` testing `resolve_precision`, `bias_rate_at_step` (active before 80%, zero at/after 80%), `step_router_biases`, skipped non-finite step handling (ensuring `expert_bias` does not drift and `_step_load` resets on the next step), and a short end-to-end synthetic smoke run (classification and regression, saving and resuming a recovery checkpoint plus loading the final output checkpoint into `KumoTabularMoE.from_checkpoint`).
- **Done when:** `.venv/bin/python -m pytest test/models/kumo/tabular/test_train_moe.py` passes.
- **Out of scope:** Benchmark adapters and `README.md` documentation updates.

#### Phase 6: BeyondArena and TabArena benchmark adapter [x]

- **Goal:** Register `SDMKumoTabularSmallMoEModel` (`kumo-tabular-small-moe`) in `benchmark/tabular/model.py` and expose MoE checkpoint CLI flags in `benchmark/tabular/beyondarena/main.py`.
- **Depends on:** 2.
- **Owns files:** `benchmark/tabular/model.py`, `benchmark/tabular/beyondarena/main.py`.
- **Contracts used:** `KumoTabularMoE` from `sdm.models.kumo.tabular.moe` and `SDMKumoTabularSmallModel` / `MODEL_CONFIGS` in `benchmark/tabular/model.py`.
- **Work:** Add `_load_kumo_moe_network`, `SDMKumoTabularSmallMoEModel` (resolving task checkpoint paths from `moe_cls_checkpoint` / `moe_reg_checkpoint` hyperparameters or `SDM_KUMO_MOE_CLS_CKPT` / `SDM_KUMO_MOE_REG_CKPT` environment variables, using `SharedWeights` keyed on `("task", "checkpoint_path")`), and `"kumo-tabular-small-moe"` in `MODEL_CONFIGS`; add `--moe-cls-checkpoint` and `--moe-reg-checkpoint` flags to `benchmark/tabular/beyondarena/main.py` (raising `ValueError` if passed when `--model != "kumo-tabular-small-moe"`).
- **Tests:** Covered by import/config smoke verification in Phase 6 and full integration tests in Phase 7 (since `benchmark/` optionally depends on `autogluon`/`tabarena`).
- **Done when:** `ruff check benchmark/tabular/model.py benchmark/tabular/beyondarena/main.py` and `ty` checks pass cleanly.
- **Out of scope:** Core `sdm` package files and `train/kumo/tabular/` files.

### Wave 4: End-to-end integration and documentation [x] (d5eb24c)

Phases: 7. Parallel: single phase. Integration check after the wave: `.venv/bin/python -m pytest test/nn/test_moe.py test/models/kumo/tabular/`.

#### Phase 7: End-to-end integration tests and training docs [x]

- **Goal:** Verify the complete dense-to-upcycled-to-trained-to-`fit`/`predict` lifecycle across both tasks and document runnable MoE upcycling and benchmarking commands in `train/kumo/tabular/README.md`.
- **Depends on:** 4, 5, 6.
- **Owns files:** `test/models/kumo/tabular/test_moe_integration.py`, `train/kumo/tabular/README.md`.
- **Contracts used:** Public `sdm.models.KumoTabularMoE`, `train/kumo/tabular/train_moe.py` CLI, and `benchmark/tabular/beyondarena/main.py` CLI.
- **Work:** Add `test/models/kumo/tabular/test_moe_integration.py` exercising dense `_KumoTabular` creation → `upcycle_kumo_network` → multi-step `train_moe` optimization with `BatchedMuon` + `AdamW` + DeepSeek bias updates (verifying loss decreases on a learnable synthetic table, frozen trunk parameters stay bit-identical, routed experts diverge from each other, and saved checkpoints reload via `sdm.models.KumoTabularMoE.from_checkpoint` with matching `forward()` and `fit()`/`predict()` outputs); document variable-length, fixed-`1024` `--compile`, and BeyondArena evaluation commands in `train/kumo/tabular/README.md`.
- **Tests:** `test/models/kumo/tabular/test_moe_integration.py` plus the full Kumo Tabular and `sdm.nn` test suite.
- **Done when:** `.venv/bin/python -m pytest test/nn/test_moe.py test/models/kumo/tabular/` and Ruff / `ty` / `mdformat --check` pass cleanly.
- **Out of scope:** Upcycling Medium/Large checkpoints or `RowEmbedding` MoE layers.

## Tests

- **`test/nn/test_moe.py`:** Asserts `upcycle_mlp_to_moe(..., noise_std=0.0)` matches the source dense `Sequential` output identically; verifies `noise_std=0.01` perturbs routed `w1, w2` by ~1% RMS while leaving `b1, b2` and `shared_expert` untouched; verifies `expert_bias` shifts top-$k$ expert selection without entering forward gating ratios; verifies `token_mask` excludes masked positions from `_step_load` without host syncs; verifies `update_bias` sign steps and zero-mean centering; verifies `(0, D)` empty inputs, `_GroupedLinear` vs fallback forward/backward parity, and `torch.compile(fullgraph=True)`.
- **`test/models/kumo/tabular/test_moe.py`:** Asserts zero-noise `KumoTabularMoE` matches dense `KumoTabular` predictions for classification (\<=10 and >10 ECOC classes) and regression; verifies `model(x_ctx, y_ctx, x_qry)` equals `model.fit(x_ctx, y_ctx)` + `model.predict(x_qry)`; verifies `set_train_scope("moe_only")` and `set_train_scope("moe_and_upper")` with `torch.no_grad()` prefix produce identical gradients on trainable weights to running without `no_grad`; verifies `from_checkpoint` restoration and `model.compile(fullgraph=True)`.
- **`test/models/kumo/tabular/test_moe_optim.py`:** Asserts 3D `BatchedMuon` updates on `[E, out, in]` tensors match independent 2D `BatchedMuon` updates per expert; verifies `configure_moe_optimizers` places expert weights in `BatchedMuon`, router weights in `AdamW` at `5x` LR with `0.0` weight decay, and norms/biases in `AdamW` no-decay.
- **`test/models/kumo/tabular/test_moe_exports.py`:** Asserts `KumoTabularMoE` is importable from `sdm.models`, `sdm.models.kumo`, and `sdm.models.kumo.tabular`, and verifies `estimate_fit_batch_size` / `estimate_predict_batch_size` account for late-layer MoE block memory.
- **`test/models/kumo/tabular/test_train_moe.py`:** Verifies `resolve_precision`, 80%-freeze `bias_rate_at_step`, skipped non-finite gradient step invariance on `expert_bias` and `_step_load`, recovery checkpoint resume, and standalone checkpoint export on synthetic prior batches.
- **`test/models/kumo/tabular/test_moe_integration.py`:** End-to-end dense → upcycle → train → save → `KumoTabularMoE.from_checkpoint` → `fit`/`predict` test confirming trunk invariance, expert divergence, router bias centering, and `forward` vs `fit`/`predict` parity.

## Open issues

- **Medium and Large upcycling recipes:** `KumoTabularMoE` supports `size="medium"` and `size="large"` structurally (where `ICLBlock` has 24 layers and `num_icl_key_value_heads_for_query=2`), but default `moe_layers=(8, 9, 10, 11)` and learning rates are tuned for 12-layer `size="small"`.
- **Fine-grained expert splitting:** This design duplicates full-width (`2 * channels = 1024`) pretrained MLPs; splitting hidden neurons into smaller fine-grained experts (e.g. 16 half-width experts with `top_k=4`) is left for future comparison.
- **Custom Triton grouped-GEMM kernel for pre-Ampere GPUs:** Pre-sm80 GPUs (such as Turing sm75) use the exact chunked two-GEMM cuBLAS fallback rather than a custom Triton grouped-GEMM kernel.
- **RowEmbedding MoE:** `RowEmbedding` (`col_blocks` and `row_blocks` at `128` channels) remains dense and frozen to preserve cell-level memory efficiency.
