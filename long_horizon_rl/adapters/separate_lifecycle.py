"""Validate dataset agent names before starting dedicated rollout workers."""

import logging
import os

logger = logging.getLogger(__name__)
logger.setLevel(os.getenv("VERL_LOGGING_LEVEL", "INFO"))


class DedicatedRolloutLifecycleMixin:
    def _init_dataloader(self):
        from omegaconf import OmegaConf
        from verl.experimental.agent_loop.agent_loop import _agent_loop_registry
        from verl.utils.import_utils import resolve_config_path
        from long_horizon_rl.diagnostics.agent_preflight import validate_dataset_agents

        super()._init_dataloader()
        agent = self.config.actor_rollout_ref.rollout.agent
        allowed = set(_agent_loop_registry)
        if agent.agent_loop_config_path:
            loops = OmegaConf.load(resolve_config_path(agent.agent_loop_config_path))
            allowed.update(loop.name for loop in loops)
        for name in ("train_dataset", "val_dataset"):
            dataset = getattr(self, name, None)
            if not validate_dataset_agents(dataset, allowed, agent.default_agent_loop):
                logger.warning(
                    "Custom dataset has no static dataframe; agent-name preflight unavailable"
                )
