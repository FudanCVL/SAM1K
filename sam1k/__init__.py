"""SAM1K: Tracking over a Thousand Objects with Frozen SAM."""
import os

# All results of the paper use expandable allocator segments, which the CUDA graphs of the windowed trackers rely on.
# Import sam1k before the first CUDA allocation for this to take effect.
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

from .api import SAM1K  # noqa: E402,F401
