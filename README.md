# LLM-MADDPG

LLM-MADDPG 用于干扰环境下的多无人机轨迹规划与计算卸载。训练时，大语言模型根据无人机位置、飞行目标和可见用户给出建议的飞行方向范围。各无人机学习选择飞行方向、速度、服务用户、通信信道和卸载比例。评估时直接运行本地策略。

## 目录结构

```text
LLM-MADDPG/
├── online.py             # 训练、评估和结果汇总入口
├── requirements.txt      # Python 依赖
└── training/
    ├── config.py         # 场景参数与训练超参数
    ├── environment.py    # 无人机移动、信道干扰、任务卸载与能耗
    ├── teacher.py        # 模型请求、提示词、方向约束与缓存
    ├── maddpg.py         # MADDPG、分层策略与方向约束损失
    ├── baselines.py      # 独立 SAC 和随机策略
    ├── experiments.py    # 方法组合和场景参数遍历
    ├── runner.py         # 训练、模型保存与评估
    └── report.py         # 多种子统计和绘图
```

## 环境与安装

使用 Python 3.9 和 PyTorch 2.8，可在 CPU 上运行。在项目根目录安装[依赖](requirements.txt)。

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

## 快速开始

### 离线运行

仿真器按随机种子生成场景和计算任务，无需下载数据集。默认场景包含 4 架无人机、30 个用户、6 条信道和 1 台干扰机，每回合最多 50 个时隙。场景和训练参数见 [config.py](training/config.py)。

先运行 H-MADDPG、MADDPG、ISAC 和 Random，检查训练、评估和结果输出。以下命令可离线完成。

```bash
python online.py --experiment baselines --episodes 8 --eval-episodes 2 --seed 42
```

### 在线训练

在当前终端配置所选模型的 API 密钥。默认方法 `full` 使用 GLM。开启 `--live` 后，训练程序会向模型服务发送仿真状态，调用可能产生费用。以下训练示例将每条命令的请求总数限制为 100 或 300 次，实际用量取决于缓存命中率。

| 引导方式 | `--methods` | 默认模型 | 密钥环境变量 |
| --- | --- | --- | --- |
| 完整引导与提示词消融 | `full`、`no-ue`、`no-rule` | `glm-4.5-air` | `ZHIPUAI_API_KEY` |
| DeepSeek | `deepseek` | `deepseek-chat` | `DEEPSEEK_API_KEY` |
| OpenAI | `gpt` | `gpt-4o-mini` | `OPENAI_API_KEY` |
| 几何规则 | `heuristic` | 本地计算 | 无需密钥 |

```bash
# 发送一次请求，检查四架无人机的方向范围
python online.py --live

# 使用完整引导训练 12 回合，再评估 2 回合
python online.py --methods full --live \
  --episodes 12 --eval-episodes 2 --seed 42 --max-requests 100
```

## 对比与消融

用 `--methods` 指定同一场景下运行的方法。`no-ue` 从提示词中移除用户信息，同时从缓存键中去掉用户分布，`no-rule` 移除飞行阶段和方向范围规则。`heuristic` 根据目标方位和飞行阶段计算方向范围。

```bash
# 在同一场景中比较五种策略
python online.py --methods full h-maddpg maddpg isac random --live \
  --episodes 12 --eval-episodes 2 --seed 42 --max-requests 100

# 比较不同提示词
python online.py --methods full no-ue no-rule --live \
  --episodes 12 --eval-episodes 2 --seed 42 --max-requests 300

# 比较不同模型与几何规则
python online.py --methods full deepseek gpt heuristic --live \
  --episodes 12 --eval-episodes 2 --seed 42 --max-requests 300
```

### 批量实验

[实验配置](training/experiments.py) 包含时延权重、用户数、无人机数、干扰机数和信道估计误差等设置。`--experiment all` 会合并同一配置、方法和种子下的重复训练任务。

```bash
# 预览一个种子下的全部任务
python online.py --experiment all --plan --seed 42

# 批量运行三种离线学习方法
python online.py --experiment all --methods h-maddpg maddpg isac \
  --episodes 8 --eval-episodes 2 --seed 42
```

| 参数 | 用法 |
| --- | --- |
| `--episodes` | 每个任务的训练回合数，长程训练可设为 `30000` |
| `--eval-episodes` | 每种评估场景的测试回合数，默认 `20` |
| `--seeds` | 指定多个随机种子，例如 `--seeds 42 43 44 45 46` |
| `--plan` | 仅列出任务，适合在批量运行前检查配置 |
| `--max-requests` | 在线训练必填，整条命令共用请求上限。缓存命中时直接复用结果 |
| `--deepseek-model` | 指定 DeepSeek 接口使用的模型名 |

## 输出与评估

训练或评估时，程序会在 `outputs/` 下建立独立目录。先查看 `jobs.csv` 中的任务状态。学习方法积累 256 条联合样本后开始更新网络。若状态为 `warmup`，可增加训练回合数。若请求预算用尽，可在任务记录中查看中断或跳过的原因。

| 文件 | 内容 |
| --- | --- |
| `settings.json`、`jobs.csv` | 运行参数、任务列表和执行状态 |
| `seed_means.csv`、`summary.csv` | 各种子的评估均值、跨种子均值和样本标准差 |
| `job_*/metrics.csv`、`job_*/evaluation.csv` | 训练和评估的逐回合奖励、时延、能耗及到达目标的无人机数 |
| `job_*/actors.pt`、`job_*/trajectory.npz` | 更新后的策略权重、默认场景首个评估回合的轨迹 |

将示例路径替换为终端打印的权重文件或包含 `jobs.csv` 的运行目录。

```bash
python online.py --evaluate /path/to/actors.pt --eval-episodes 20 --seed 42
python online.py --report /path/to/run_directory
```
