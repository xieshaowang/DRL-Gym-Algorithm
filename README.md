# CUG RL Lib

一个按算法范式组织的强化学习资料与代码库。当前仓库首先提供**多智能体强化学习
（MARL）算法目录**：每个条目包含算法类别、训练范式、动作空间、论文与实现入口，
可以通过 Python API 或命令行检索。原有 AirSim 视频流示例移动到了
[`examples/airsim_stream.py`](examples/airsim_stream.py)。

> 状态说明：`marl_catalog` 是算法索引和选型工具，并不宣称复现目录中的论文。
> 后续算法实现应放在 `cug_rl/algorithms/<family>/<algorithm>/`，公共网络、经验回放、
> 环境适配器分别放入 `cug_rl/modules/`、`cug_rl/buffers/`、`cug_rl/envs/`。

## 目录

```text
cug_rl/
  marl_catalog/       # 可检索的 MARL 算法元数据
docs/
  marl_algorithms.md  # 算法分类、选型建议和资料链接
examples/
  airsim_stream.py    # AirSim 相机 Flask 推流示例
tests/                # 无第三方依赖的目录测试
```

## 快速使用

```bash
python -m cug_rl.marl_catalog list
python -m cug_rl.marl_catalog list --family value_decomposition
python -m cug_rl.marl_catalog show qmix
```

```python
from cug_rl.marl_catalog import get_algorithm, list_algorithms

qmix = get_algorithm("qmix")
centralized_training = list_algorithms(training="CTDE")
```

算法选型与完整清单见 [MARL 算法指南](docs/marl_algorithms.md)。

## 开发

```bash
python -m unittest discover -s tests -v
```

建议每个新增实现同时提交：独立配置、最小训练示例、固定随机种子的测试、论文引用和
复现实验结果。这样目录可扩展，而不会把环境相关代码和算法核心耦合在一起。
