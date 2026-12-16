from typing import NamedTuple


class _DRVI_MODULE_KEYS(NamedTuple):
    # per-split decoder scale logits before aggregation, consumed by the interpretability mixin.
    # Value is a tensor of shape ``(*, n_split, n_genes)`` in inspect mode, else ``None``.
    PX_UNAGGREGATED_PARAMS_KEY: str = "px_unaggregated_params"


class _DRVI_EMBED_KEYS(NamedTuple):
    # ``embed.obs`` column set by ``set_latent_dimension_and_cell_stats``: each cell's total
    # decoder output before the softmax, in log space.
    DECODER_LOG_TOTAL_KEY: str = "drvi_decoder_log_total"


DRVI_MODULE_KEYS = _DRVI_MODULE_KEYS()
DRVI_EMBED_KEYS = _DRVI_EMBED_KEYS()
