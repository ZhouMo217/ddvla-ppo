"""OpenVLA backbone + GR00T flow-matching action head, and its ReinFlow PPO integration.

``head`` is framework-free (torch + diffusers) and is used by both the environment-A SFT
trainer (via ``scripts/launch/sft_finetune_entry.py``) and the RLinf policy in ``policy``.
"""

from openvla_flow.head import FlowActionHead, FlowHeadConfig

__all__ = ["FlowActionHead", "FlowHeadConfig"]
