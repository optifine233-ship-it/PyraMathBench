# irpo_config.py
from dataclasses import dataclass, field
from typing import Optional

from trl import GRPOConfig


@dataclass
class IRPOConfig(GRPOConfig):
    """
    Configuration for IRPOTrainer. Extends GRPOConfig with IRPO-specific fields.

    New fields:
        irpo_tools: Tool functions passed to the tool-augmented generation stream.
        pmb_accuracy_path: Path to JSON file mapping PMB subtask names to
            precomputed per-subtask accuracy values (float 0-1). If None,
            a fixed accuracy of 0.5 is used for all subtasks.
        initial_theta: Initial model proficiency estimate theta for Component 3
            of the tool-call reward. Updated each batch as mean base-stream
            accuracy. Default: 0.5.
    """
    irpo_tools: list = field(default_factory=list)
    pmb_accuracy_path: Optional[str] = None
    initial_theta: float = 0.5
