# 多智能体强化学习算法指南

## 训练范式

- **独立学习**：IQL、IPPO 把其他智能体视为环境的一部分。实现简单、扩展容易，
  但环境对单个学习器而言是非平稳的。
- **集中训练、分散执行（CTDE）**：训练时 critic 或 mixing network 可以读取全局状态，
  执行时每个 agent 只使用局部观测。QMIX、MAPPO、MADDPG 等主流方法采用此范式。
- **大规模群体近似**：Mean Field MARL 用邻居平均行为近似大量两两交互。

## 按问题选择

| 场景 | 建议先做的基线 | 可继续比较 |
|---|---|---|
| 合作、离散动作 | IQL、VDN、QMIX | QPLEX、Weighted QMIX、Qatten |
| 合作、离散或连续动作 | IPPO、MAPPO | HAPPO、Multi-Agent Transformer |
| 连续控制 | IPPO、MAPPO、MADDPG | MATD3、MASAC |
| 异构智能体 | MAPPO | HAPPO、HATRPO |
| 稀疏奖励/探索困难 | QMIX | MAVEN、MASER |
| 智能体数量很大 | IPPO | Mean Field Q/Actor-Critic |
| 需要显式信用分配 | VDN、QMIX | COMA、QTRAN、QPLEX |

“更复杂”不等于“更好”。应先统一环境版本、观测/状态定义、参数共享方式、训练步数、
评估 episode 数和随机种子，再报告均值与置信区间。合作任务通常至少保留 IQL/IPPO、
QMIX 和 MAPPO 三类基线。

## 算法族

### 独立学习

- **IQL**：每个智能体独立做 Q-learning，适用于离散动作。
- **IPPO**：独立 PPO；参数共享时对同质智能体尤其方便。

### 值分解

- **VDN**：联合价值是各 agent utility 之和。
- **QMIX**：用满足单调约束的 mixing network 组合 utility。
- **Weighted QMIX**：重新加权近似误差，提高非单调任务上的表达能力。
- **QTRAN**：用最优性约束将联合价值变换为可分解形式。
- **QPLEX**：dueling 结构分解 advantage，表达能力更强。
- **Qatten**：用 attention 建模 agent 对联合价值的贡献。

### Actor-Critic / Policy Gradient

- **COMA**：集中 critic 与反事实 baseline 做信用分配。
- **MADDPG / MATD3 / MASAC**：分别对应 DDPG、TD3、SAC 的多智能体连续控制路线。
- **MAPPO**：集中 value、分散 policy 的 PPO，是常用的通用合作基线。
- **HAPPO / HATRPO**：顺序更新异构 agent，分别使用 PPO/TRPO 风格约束。
- **Multi-Agent Transformer (MAT)**：自回归地生成联合动作。

### 探索与大规模群体

- **MAVEN**：用 episode 级潜变量形成一致且多样的联合探索。
- **MASER**：从 replay 中提取子目标，改善稀疏奖励探索。
- **Mean Field MARL / MFAC**：以邻域平均动作近似群体交互。

## 工程接口建议

所有训练器应统一暴露 `act`、`update`、`state_dict`、`load_state_dict`；环境适配层统一返回
agent id 到 observation/action/reward 的映射，并显式提供 `global_state` 和
`available_actions`。on-policy buffer 按 rollout 保存 advantage/return；off-policy replay
保存完整 episode，避免 RNN 序列被随机切断。算法论文与参考实现链接可通过
`python -m cug_rl.marl_catalog show <key>` 查询。

## 常用生态

- [PettingZoo](https://pettingzoo.farama.org/)：多智能体环境 API。
- [SMAC](https://github.com/oxwhirl/smac)：星际争霸 II 合作微操基准。
- [MARLlib](https://github.com/Replicable-MARL/MARLlib)：基于 RLlib 的 MARL 算法库。
- [PyMARL](https://github.com/oxwhirl/pymarl)：值分解算法常用研究代码库。
- [HARL](https://github.com/PKU-MARL/HARL)：异构智能体算法实现。
