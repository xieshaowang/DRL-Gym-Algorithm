from typing import Dict, List, Optional

from .models import Algorithm


def _a(key, name, family, training, actions, on_policy, paper, impl, summary):
    return Algorithm(key, name, family, training, tuple(actions), on_policy, paper, impl, summary)


_ENTRIES = (
    _a("iql", "Independent Q-Learning", "independent_learning", "decentralized", ["discrete"], False,
       "https://arxiv.org/abs/1511.08779", "https://github.com/oxwhirl/pymarl",
       "Each agent learns its own Q-function; a strong simple baseline."),
    _a("ippo", "Independent PPO", "independent_learning", "decentralized", ["discrete", "continuous"], True,
       "https://arxiv.org/abs/2011.09533", "https://github.com/marlbenchmark/on-policy",
       "Applies PPO independently with parameter sharing commonly used."),
    _a("vdn", "Value-Decomposition Networks", "value_decomposition", "CTDE", ["discrete"], False,
       "https://arxiv.org/abs/1706.05296", "https://github.com/oxwhirl/pymarl",
       "Adds per-agent utilities to obtain a joint action-value."),
    _a("qmix", "QMIX", "value_decomposition", "CTDE", ["discrete"], False,
       "https://arxiv.org/abs/1803.11485", "https://github.com/oxwhirl/pymarl",
       "Monotonic mixing network combines agent utilities."),
    _a("qtran", "QTRAN", "value_decomposition", "CTDE", ["discrete"], False,
       "https://arxiv.org/abs/1905.05408", "https://github.com/oxwhirl/pymarl",
       "Uses consistency constraints for more general value factorisation."),
    _a("qplex", "QPLEX", "value_decomposition", "CTDE", ["discrete"], False,
       "https://arxiv.org/abs/2008.01062", "https://github.com/wjh720/QPLEX",
       "Duplex dueling decomposition for expressive joint values."),
    _a("wqmix", "Weighted QMIX", "value_decomposition", "CTDE", ["discrete"], False,
       "https://arxiv.org/abs/2006.10800", "https://github.com/oxwhirl/wqmix",
       "Weights projection errors to improve QMIX expressiveness."),
    _a("maddpg", "MADDPG", "actor_critic", "CTDE", ["continuous"], False,
       "https://arxiv.org/abs/1706.02275", "https://github.com/openai/maddpg",
       "Decentralized actors trained against centralized critics."),
    _a("matd3", "MATD3", "actor_critic", "CTDE", ["continuous"], False,
       "https://arxiv.org/abs/1910.01465", "https://github.com/Emmanuel-Naive/MATD3",
       "Multi-agent TD3 variant using twin critics and delayed updates."),
    _a("masac", "Multi-Agent SAC", "actor_critic", "CTDE", ["continuous"], False,
       "https://arxiv.org/abs/1801.01290", "https://github.com/thu-rllab/joyrl-offline",
       "Entropy-regularized actor-critic adapted to multiple agents."),
    _a("coma", "COMA", "actor_critic", "CTDE", ["discrete"], True,
       "https://arxiv.org/abs/1705.08926", "https://github.com/oxwhirl/pymarl",
       "Counterfactual baseline provides multi-agent credit assignment."),
    _a("mappo", "MAPPO", "actor_critic", "CTDE", ["discrete", "continuous"], True,
       "https://arxiv.org/abs/2103.01955", "https://github.com/marlbenchmark/on-policy",
       "PPO with centralized value functions; a robust cooperative baseline."),
    _a("happo", "HAPPO", "actor_critic", "CTDE", ["discrete", "continuous"], True,
       "https://arxiv.org/abs/2109.11251", "https://github.com/PKU-MARL/HARL",
       "Sequential policy updates for heterogeneous agents."),
    _a("hatrpo", "HATRPO", "actor_critic", "CTDE", ["discrete", "continuous"], True,
       "https://arxiv.org/abs/2109.11251", "https://github.com/PKU-MARL/HARL",
       "Trust-region variant for heterogeneous-agent policy updates."),
    _a("maa2c", "Multi-Agent A2C", "actor_critic", "CTDE", ["discrete", "continuous"], True,
       "https://arxiv.org/abs/1602.01783", "https://github.com/thu-rllab/joyrl-offline",
       "Synchronous advantage actor-critic used as a compact baseline."),
    _a("maven", "MAVEN", "exploration", "CTDE", ["discrete"], False,
       "https://arxiv.org/abs/1910.07483", "https://github.com/AnujMahajanOxf/MAVEN",
       "Latent variables induce committed, diverse team exploration."),
    _a("maser", "MASER", "exploration", "CTDE", ["discrete"], False,
       "https://arxiv.org/abs/2110.15512", "https://github.com/AnujMahajanOxf/MASER",
       "Subgoal-based episodic replay for sparse cooperative rewards."),
    _a("mean_field", "Mean Field MARL", "large_population", "CTDE", ["discrete", "continuous"], False,
       "https://arxiv.org/abs/1802.05438", "https://github.com/mlii/mfrl",
       "Approximates interactions through a population mean action."),
    _a("mfac", "Mean Field Actor-Critic", "large_population", "CTDE", ["discrete", "continuous"], False,
       "https://arxiv.org/abs/1802.05438", "https://github.com/mlii/mfrl",
       "Actor-critic realization of mean-field learning."),
    _a("qatten", "Qatten", "value_decomposition", "CTDE", ["discrete"], False,
       "https://arxiv.org/abs/2002.03939", "https://github.com/long-horizon-marl/Qatten",
       "Attention-based decomposition motivated by local joint Q structure."),
    _a("transformer_marl", "Multi-Agent Transformer", "sequence_model", "CTDE", ["discrete", "continuous"], True,
       "https://arxiv.org/abs/2205.14953", "https://github.com/PKU-MARL/Multi-Agent-Transformer",
       "Autoregressive transformer represents a cooperative joint policy."),
)

ALGORITHMS: Dict[str, Algorithm] = {item.key: item for item in _ENTRIES}


def get_algorithm(key: str) -> Algorithm:
    """Return an algorithm by case-insensitive key."""
    normalized = key.strip().lower()
    try:
        return ALGORITHMS[normalized]
    except KeyError as exc:
        raise KeyError(f"Unknown algorithm {key!r}; choose from: {', '.join(ALGORITHMS)}") from exc


def list_algorithms(*, family: Optional[str] = None, training: Optional[str] = None,
                    action_space: Optional[str] = None, on_policy: Optional[bool] = None) -> List[Algorithm]:
    """Return deterministically sorted entries matching all supplied filters."""
    entries = ALGORITHMS.values()
    if family is not None:
        entries = (x for x in entries if x.family.casefold() == family.casefold())
    if training is not None:
        entries = (x for x in entries if x.training.casefold() == training.casefold())
    if action_space is not None:
        entries = (x for x in entries if action_space.casefold() in {a.casefold() for a in x.action_spaces})
    if on_policy is not None:
        entries = (x for x in entries if x.on_policy is on_policy)
    return sorted(entries, key=lambda x: x.key)
