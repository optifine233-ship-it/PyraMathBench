# irpo_trainer.py
"""
IRPOTrainer: dual-stream GRPO trainer for tool-augmented math reasoning.

Architecture
------------
IRPOTrainer subclasses GRPOTrainer and overrides three methods:

  __init__                          — load IRPO params; register answer-reward fn
  _generate_and_score_completions   — serial dual-stream (base then tool) + joint advantage normalization
  _compute_loss                     — average base-stream and tool-stream GRPO losses
"""
import json
import warnings
from typing import Any

import torch

from irpo_config import IRPOConfig
from irpo_rewards import (
    score_answer,
    compute_tool_call_reward,
    build_per_token_advantages,
)

from trl import GRPOTrainer


class IRPOTrainer(GRPOTrainer):
    """
    IRPO (Iterative Relative Policy Optimization) trainer.

    Trains an LLM to solve math problems by calling external tools. Two streams
    are sampled each batch from the same model:

    - **Base stream** (no tools):  G direct answers per question.
      Reward = answer accuracy via score_answer().
    - **Tool stream** (with tools): G multi-turn trajectories per question.
      Intermediate turns rewarded by compute_tool_call_reward();
      final turn by score_answer().

    Advantages are normalized jointly across both streams.

    Args:
        model: Model name/path or PreTrainedModel instance.
        reward_funcs: Optional. If None, an internal answer-accuracy reward is
            used (requires the dataset to have an "answer" column).
        args (IRPOConfig): IRPO config.  Falls back to a default IRPOConfig if None.
        train_dataset: Training dataset. Must have a "prompt" column and an
            "answer" column (for the default internal reward).
        **kwargs: All other kwargs are forwarded to GRPOTrainer.__init__.
    """

    def __init__(
        self,
        model,
        reward_funcs=None,
        args: IRPOConfig | None = None,
        train_dataset=None,
        eval_dataset=None,
        processing_class=None,
        reward_processing_classes=None,
        callbacks=None,
        optimizers=(None, None),
        peft_config=None,
        rollout_func=None,
        environment_factory=None,
    ):
        if args is None:
            args = IRPOConfig(output_dir="irpo_output")

        self.irpo_tools: list = list(args.irpo_tools or [])
        self.theta: float = args.initial_theta

        # Load PMB accuracy table
        if args.pmb_accuracy_path is not None:
            with open(args.pmb_accuracy_path) as fh:
                self.pmb_acc: dict = json.load(fh)
        else:
            self.pmb_acc = {}
        self.pmb_set: set = set(self.pmb_acc.keys())

        self._irpo_tool_output: dict | None = None

        if reward_funcs is None:
            def _answer_reward(prompts, completions, answer, **kwargs):
                """Score each completion against the expected answer."""
                return [score_answer(c, a) for c, a in zip(completions, answer)]

            reward_funcs = _answer_reward

        super().__init__(
            model=model,
            reward_funcs=reward_funcs,
            args=args,
            train_dataset=train_dataset,
            eval_dataset=eval_dataset,
            processing_class=processing_class,
            reward_processing_classes=reward_processing_classes,
            callbacks=callbacks,
            optimizers=optimizers,
            peft_config=peft_config,
            tools=None,
            rollout_func=rollout_func,
            environment_factory=environment_factory,
        )


    def _swap_tools(self, tools: list | None) -> None:
        """Replace the active tool list on the trainer."""
        # GRPOTrainer stores tools as self.tools (set in __init__ after joining
        # with environment methods, which is empty here).
        self.tools = tools or []


    def _generate_and_score_completions(
        self, inputs: list[dict[str, Any]]
    ) -> dict[str, torch.Tensor | Any]:
        """
        Run base (no-tool) and tool streams serially, then re-normalize
        advantages jointly so that cross-stream comparisons are meaningful.
        """
        self._swap_tools(None)
        base_output = super()._generate_and_score_completions(inputs)

        # Update θ = mean base-stream accuracy for this batch (clamped [0,1]).
        base_adv = base_output["advantages"]
        mean_r_base = float(base_adv.mean().clamp(0.0, 1.0).item())
        self.theta = mean_r_base

        if self.irpo_tools:
            self._swap_tools(self.irpo_tools)
            tool_output = super()._generate_and_score_completions(inputs)
            self._swap_tools(None)

            # Pool all advantage values from both streams, compute global
            b_adv = base_output["advantages"].float()
            t_adv = tool_output["advantages"].float()
            all_adv = torch.cat([b_adv.flatten(), t_adv.flatten()])
            g_mean = all_adv.mean()
            g_std = all_adv.std() + 1e-4

            base_output["advantages"] = (b_adv - g_mean) / g_std
            tool_output["advantages"] = (t_adv - g_mean) / g_std

            if "tool_mask" in tool_output:
                tool_mask = tool_output["tool_mask"]  # (B, T) int, 0=tool-result
                # Build a flat list of per-sequence advantage scalars as
                # single-turn advantage lists (multi-turn extension is future work).
                turn_advantages = [
                    [tool_output["advantages"][b].item()]
                    for b in range(tool_output["advantages"].shape[0])
                ]
                per_token_adv = build_per_token_advantages(tool_mask, turn_advantages)
                per_token_adv = per_token_adv.to(tool_output["advantages"].device)
                # Replace scalar advantages with per-token tensor (shape B, T)
                tool_output["advantages"] = per_token_adv

            self._irpo_tool_output = tool_output
        else:
            # No tools configured — run base stream only.
            self._irpo_tool_output = None

        return base_output


    def _compute_loss(self, model, inputs):
        """
        Average the GRPO losses from the base stream and the tool stream.

        Base stream:  super()._compute_loss on the standard inputs dict.
        Tool stream:  super()._compute_loss on self._irpo_tool_output.
        If no tool output is available (e.g. irpo_tools=[]), only the base
        loss is returned.
        """
        loss_base = super()._compute_loss(model, inputs)

        tool_output = self._irpo_tool_output
        if tool_output is not None:
            loss_tool = super()._compute_loss(model, tool_output)
            return (loss_base + loss_tool) / 2.0

        return loss_base
