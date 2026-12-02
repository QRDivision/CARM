# CARM — 上下文审计与风险受限混合器（参考实现）

本仓库是论文所述方法 **CARM** 的参考实现，用于重复零和正规形博弈。方法把
**多尺度对手建模** 与 **累计风险分配** 解耦：每轮构造十个候选响应，用全信息奖励反馈
对其加权，再把混合策略交给累计信用闸门部署，使任意前缀上的累计条件奖励都不低于
预设下界。

本仓库**只包含本文方法**。论文中作为对照的方法（Hedge、动作级 fixed share、
safe-vertex / SPS 响应、贝叶斯策略复用及其增长库变体）以及全部实验数据**均不包含**，
需要复现对照结果请使用实验归档包。

## 方法概要

| 环节 | 做法 |
| --- | --- |
| **候选响应** | 每轮由冻结的神经预测器、四个经验频率窗口（4 / 16 / 64 / 全历史）、带共轭平滑的一阶转移模型，以及三个累计收益加权响应，共十个候选；最小最大策略作为混合中的一个独立分量保留。 |
| **上下文审计** | 比较短窗与长窗预测的总变差距离，当距离超过阈值且短窗已满时改用短上下文。这是两种上下文的**选择**，不涉及在线重训。 |
| **奖励加权** | 以指数权重加 fixed-share 底价，用已实现奖励更新。收益矩阵已知且每轮后能观测对手动作，因此**所有候选**对当轮实际动作的收益都可直接算出，无需梯度或在线更新网络。 |
| **累计信用闸门** | 记 `R_{t-1}` 为累计已实现奖励，预算 `B_t = R_{t-1} + epsilon * t`；提案只按 `lambda_t = min(1, B_t / rho_t)` 暴露，`rho_t` 为提案的瞬时最坏损失，其余配额分配给最小最大策略。 |

部署策略为 `p_t = lambda_t * x_t + (1 - lambda_t) * p0`，因此
`min_t (1/t) * sum_{s<=t} p_s^T A e_{b_s} >= -epsilon` 由构造保证。

## 安装

```bash
git clone https://github.com/QRDivision/CARM.git
cd CARM
python -m pip install -r requirements.txt
```

需要 Python 3.9+ 与 NumPy。SciPy 只在求解非对称博弈的最小最大规划时用到
（`carm.random_game`）；对称标准博弈自带均匀安全策略，主路径只依赖 NumPy。

## 快速开始

```bash
python scripts/run_demo.py --game RPS --condition switch --episodes 12 --seed 5101
```

脚本会现场训练一个预测器（数秒），回放一批切换型对手，打印指标，并把
`results/demo/episodes.csv` 与解析后的配置写到输出目录。

可选博弈：`MatchingPennies`、`RPS`、`RPS_half`、`Cyclic5`、`Cyclic5_weighted`，或
`Random<行>x<列>` 生成非对称博弈。可选对手过程：`stationary`、`switch`、`fast4`、
`drift`、`cycle`、`spike`、`abrupt2/4/8/16`、`learningH`、`learningFP`。

## 代码调用

```python
from carm import CARM, CARMConfig, NeuralPredictor, standard_games
from carm.opponents import make_episodes

game = standard_games()["RPS"]
predictor = NeuralPredictor(game.observations, seed=5101)
predictor.train(seed=5102)

config = CARMConfig.from_json("carm/configs/paper.json")
batch = make_episodes(game.observations, "switch", 12, seed=5101)
result = CARM(config, predictor).run(game, batch.actions)
print(result.summary())
```

`result` 同时保留 `reward_trace`、`audit_trace`、`weights`、`exposures`、
`uncertainty` 与 `history`，便于做诊断性分析。对手可以回放（`opponent="fixed"`）、
按收益最小化采样（`"greedy"`），或使用两种学习规则（`"learningH"`、`"learningFP"`）。

## 参数文件

`carm/configs/paper.json` 为论文锁定的取值：

| 字段 | 取值 | 含义 |
| --- | --- | --- |
| `beta` | 0.03 | 响应的收益 softmax 温度 |
| `eta` | 2.0 | 奖励加权混合的学习率 |
| `share` | 0.02 | fixed-share 混合权重 |
| `audit_window` | 4 | 短上下文长度 `w` |
| `audit_threshold` | 0.2 | 总变差阈值 `tau` |
| `epsilon` | 0.05 | 累计风险配额 |
| `horizon` | 128 | 每条回合的轮数 |
| `long_window` | 64 | 长上下文长度 |
| `expert_stages` | 0.08 / 0.23 / 0.70 | 三个累计收益响应的软化系数 |

## 目录结构

```
carm/
  games.py        重复零和博弈、最小最大求解、标准博弈集
  opponents.py    对手过程与动作采样
  predictor.py    冻结神经预测器及其离线训练
  agent.py        CARM：候选响应、奖励加权、信用闸门
  configs/        锁定的超参数
scripts/
  run_demo.py     单博弈演示，输出指标与 CSV
  train_predictor.py  训练并保存预测器（.npz）
tests/
  test_carm.py    前缀下界、可复现性、闸门行为、配置读写
```

## 测试

```bash
python -m unittest discover -s tests -v
```

## 适用范围

本实现面向**收益矩阵已知、每轮后可观测对手动作**的重复正规形零和博弈。正因为如此，
全部候选的反事实收益可以直接计算，全信息奖励更新才成立。收益不确定、一般和博弈、
以及不完美信息扩展式博弈不在本代码的范围内。

## 许可

MIT，见 `LICENSE`。
