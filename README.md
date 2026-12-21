# LLM-MADDPG

**Collaborative Trajectory and Resource Optimization in Multi-UAV MEC Under Jamming: An LLM-Guided MARL Framework**

运行入口为 [online.py](online.py)。主场景包含 4 架 UAV、30 个用户、6 个信道、1 台干扰机。各方法共享环境、奖励、训练样本预算和评估场景。仿真按种子生成位置、任务和信道，不需要外部数据集。

## 安装与离线检查

本地测试使用 Python 3.9.25 和 CPU。在项目根目录执行以下命令。

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python online.py --experiment baselines --episodes 8 --eval-episodes 2 --seeds 42 43
```

上面的命令用种子 42 和 43 分别运行四种基线，每组运行 8 回合，每回合最多 50 步。学习算法积累 256 条联合样本后，每 5 步更新一次网络。训练结束时仍处于预热阶段的任务标记为 `warmup`。

## 论文实验索引

| 论文位置 | `--experiment` | 实验内容 |
| --- | --- | --- |
| 图 4 | `fig4` | Full，时延权重 ω 取 0.1、0.3、0.5、0.7、0.9 |
| 图 5 | `fig5` | LLM-MADDPG、H-MADDPG、MADDPG、ISAC、Random 的训练奖励 |
| 图 6 | `fig6` | 四种学习方法，用户数从 15 到 40，间隔 5 |
| 图 7 | `fig7` | 四种学习方法，无人机数从 2 到 6 |
| 图 8 | `fig8` | 四种学习方法，干扰机数从 1 到 5 |
| 图 9 | `fig9` | 按 ε = 0.2 训练 Full，同组权重评估 ε 从 0 到 0.30，间隔 0.05 |
| 图 10 | `fig10` | Full 的四机飞行轨迹，取第一个种子的首个评估回合 |
| 表 III | `table3` | Full、No-UE、No-Rule |
| 表 IV | `table4` | GLM-4.5-Air、DeepSeek-Chat、GPT-4o-mini、几何规则 |
| 全部 | `all` | 相同配置、方法和种子的训练只执行一次。表 III 的 Full 与表 IV 的 GLM 共享结果 |

用 `--plan` 可以在运行前查看任务列表。每个种子对应 66 个独立任务。`fig9` 和 `all` 默认采用 42–46 五个示例种子，其余实验默认 42。可用 `--seeds` 统一指定，使用 `--methods` 选择实验中的部分方法。

```bash
python online.py --experiment all --plan --seed 42
python online.py --experiment fig6 --methods h-maddpg maddpg isac --episodes 8 --eval-episodes 2
python online.py --experiment table4 --methods heuristic --episodes 8 --eval-episodes 2
```

## 在线实验

在本机安全配置相应的环境变量，勿将密钥写进工程。`--live` 允许向所选服务发送仿真状态，可能产生费用。训练仅在缓存未命中时发送请求。评估仅使用本地策略。

| 方法参数 | 模型 | 环境变量 |
| --- | --- | --- |
| `full`、`no-ue`、`no-rule` | `glm-4.5-air` | `ZHIPUAI_API_KEY` |
| `deepseek` | `deepseek-chat` | `DEEPSEEK_API_KEY` |
| `gpt` | `gpt-4o-mini` | `OPENAI_API_KEY` |

以下各行独立运行。第一行仅检查一次 GLM 联合请求。其后为短程对比和消融示例。

```bash
python online.py --live
python online.py --experiment fig5 --live --episodes 12 --eval-episodes 2 --seed 42 --max-requests 100
python online.py --experiment table3 --live --episodes 12 --eval-episodes 2 --seed 42 --max-requests 300
python online.py --experiment table4 --live --episodes 12 --eval-episodes 2 --seed 42 --max-requests 300
```

图 5 采用 30,000 个训练回合。多种子运行前先检查预算。以下示例把整条命令的请求总量限制为 1,000 批，实际调用数取决于缓存命中率。执行全套实验可将 `fig5` 换成 `all`，计算和调用量会明显增加。

```bash
python online.py --experiment fig5 --live --episodes 30000 --seeds 42 43 44 45 46 --eval-episodes 20 --max-requests 1000
```

`--max-requests` 限制整条命令的请求总数。缺少密钥、接口异常、响应无效或达到上限时，程序会跳过或中止相关任务，继续运行其他任务。任务状态和原因见 `jobs.csv`。

模型可用性见 [DeepSeek 更新日志](https://api-docs.deepseek.com/updates/) 和 [OpenAI 停用公告](https://developers.openai.com/api/docs/deprecations)。如需替换已停用的 `deepseek-chat`，可通过 `--deepseek-model` 指定模型，表 IV 会记录所用模型的名称。

## 对比与消融定义

- [MADDPG 和 H-MADDPG](training/maddpg.py) 都使用集中式 Critic。MADDPG 无教师损失。H-MADDPG 的高层选择用户和信道，低层根据高层选择及观测输出方向、速度和卸载率。
- [ISAC 和 Random](training/baselines.py) 分别采用独立的随机 Actor、局部双 Critic 和可学习温度，以及可见范围内随机调度和随机连续控制。Random 不训练网络。
- [Full](training/teacher.py) 使用三阶段方向区间、语义缓存和每条回放样本对应的越界损失。No-UE 移除提示中的用户信息及缓存键中的用户分布位图，保留 Actor 数值观测。No-Rule 移除提示中的阶段、扇区宽度及方向规则，解析时不强制目标包含或指定宽度。两者保留相同的输出格式和学习流程。
- `heuristic` 直接用目标方位及三阶段角宽构造方向区间，无模型请求。其余学习超参数与 Full 相同。

## 输出、评估和重绘

每次运行的结果保存在 `outputs/` 下的独立目录中。将下列示例路径替换为终端打印的权重文件或运行目录路径。

```bash
python online.py --evaluate /path/to/actors.pt --episodes 20 --seed 42
python online.py --experiment fig9 --evaluate /path/to/full/actors.pt --eval-episodes 20
python online.py --report /path/to/run_directory
```

- `settings.json`、`jobs.csv` 记录运行参数、任务状态和缺失原因。每个任务保存 `run.json`、逐回合指标、训练奖励数组及首条评估轨迹。有参数更新时保存 `actors.pt`，仅供评估。
- `seed_means.csv` 先对每个种子的评估回合求平均，`summary.csv` 和各图表 CSV 再对种子等权汇总，报告样本标准差。单种子标准差留空。图 6–8 的误差带需要至少两个种子。
- 图 5 先将每回合四架无人机的奖励相加，再对各个种子取平均，最后计算滑动平均。窗口长度为 `max(1, min(100, 总回合数 // 5))`。曲线数据见 `fig5_curves.csv`。
- 图 9 默认每个种子评估 20 回合，每回合最多 30 步。各指标相对变化率为 `(当前均值 − 零误差均值) / |零误差均值| × 100%`。
- 图 10 从 `trajectory.npz` 读取各时隙的无人机位置，绘制四条飞行轨迹。
