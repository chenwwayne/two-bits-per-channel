"""CE-CLIP reproduction for cloud GPU and RK3588 NPU."""

from .backbone import FrozenCLIPBackbone
from .msn import CECLIPSideNetwork

__all__ = ["FrozenCLIPBackbone", "CECLIPSideNetwork"]
__version__ = "0.1.0"

