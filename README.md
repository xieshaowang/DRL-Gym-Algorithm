# 分层强化学习：Key-Door 示例

这是一个可以直接运行的两层强化学习（Hierarchical RL）示例：

* **Manager（高层）**选择“拿钥匙”或“去出口”子目标；
* **Worker（低层）**根据当前子目标选择上、右、下、左动作；
* 两层分别使用表格 Q-learning，高层按照持续多步的 option 使用 SMDP 更新；
* 自带 `KeyDoorEnv` 环境，接口兼容 Gymnasium 的 `reset`/`step` 返回格式，但不强制依赖 Gymnasium。

环境中智能体从左下角出发，必须先取得地图中央的钥匙，再到达右上角出口。墙上的两个缺口使低层学到的导航策略具有复用价值。

## 快速开始

```bash
python hierarchical_rl.py --episodes 2000 --eval-episodes 100 --seed 7
```

该示例只需要 Python 3.10+，无需安装第三方包。训练结束会输出最近训练成功率、无探索评估成功率和平均步数，并将两个 Q 表保存到 `hierarchical_q_tables.json`。常用参数：

```bash
python hierarchical_rl.py --help
python hierarchical_rl.py --episodes 3000 --save my_agent.json
```

也可以作为 Python 模块使用：

```python
from hierarchical_rl import HierarchicalQLearning, KeyDoorEnv

env = KeyDoorEnv(size=7, max_steps=100, seed=42)
agent = HierarchicalQLearning(env, option_horizon=30, seed=42)
training_stats = agent.train(episodes=2000)
evaluation_stats = agent.evaluate(episodes=100)

print(evaluation_stats.success_rate)
print(env.render())
agent.save("agent.json")
```

## 环境接口

```python
state, info = env.reset(seed=42)
next_state, reward, terminated, truncated, info = env.step(action)
```

状态是 `(x, y, has_key)`；动作 `0/1/2/3` 分别表示上/右/下/左。每步有少量时间惩罚，拿到钥匙和成功开门会获得奖励。到达最大步数时 `truncated=True`。

## 测试

```bash
python -m unittest discover -s tests -v
```
