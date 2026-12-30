# 经典强化学习论文解读

该部分是蘑菇书的扩展内容，**整理&总结&解读强化学习领域的经典论文**。主要有DQN类、策略梯度类、模仿学习类、分布式强化学习、多任务强化学习、探索策略、分层强化学习以及其他技巧等方向的论文。后续会配有视频解读（与WhalePaper合作），会陆续上线[Datawhale B站公众号](https://space.bilibili.com/431850986?spm_id_from=333.337.0.0)。

每周更新5篇左右的论文，欢迎关注。

如果在线阅读Markdown文件有问题（例如公式编译错误、图片显示较慢等），请下载到本地阅读。

**转发请加上链接&来源[Easy RL项目](https://github.com/datawhalechina/easy-rl)**

| 类别               | 论文题目                                                     | 原文链接                                                     | 视频解读 |
| ------------------ | ------------------------------------------------------------ | ------------------------------------------------------------ | -------- |
| Value-based        | Playing Atari with Deep Reinforcement Learning (**DQN**) [[Markdown]](https://github.com/datawhalechina/easy-rl/blob/master/papers/DQN/Playing%20Atari%20with%20Deep%20Reinforcement%20Learning.md) | https://arxiv.org/abs/1312.5602                              |          |
|                    | **DRQN**: Deep Recurrent Q-Learning for Partially Observable MDPs [[Markdown]](https://github.com/datawhalechina/easy-rl/blob/master/papers/DQN/Deep%20Recurrent%20Q-Learning%20for%20Partially%20Observable%20MDPs.md) | https://arxiv.org/abs/1507.06527                             |          |
|                    | Dueling Network Architectures for Deep Reinforcement Learning (**Dueling DQN**) [[Markdown]](https://github.com/datawhalechina/easy-rl/blob/master/papers/DQN/Dueling%20Network%20Architectures%20for%20Deep%20Reinforceme.md) | https://arxiv.org/abs/1511.06581                             |          |
|                    | Deep Reinforcement Learning with Double Q-learning (**Double DQN**) [[Markdown]](https://github.com/datawhalechina/easy-rl/blob/master/papers/DQN/Deep%20Reinforcement%20Learning%20with%20Double%20Q-learning.md) | https://arxiv.org/abs/1509.06461                             |          |
|                    | **NoisyDQN**                                                 | https://arxiv.org/abs/1706.10295                             |          |
|                    | QRDQN                                                        | https://arxiv.org/abs/1710.10044                             |          |
|                    | CQL                                                          | https://arxiv.org/abs/2006.04779                             |          |
|                    | Prioritized Experience Replay (**PER**) [[Markdown]](https://github.com/datawhalechina/easy-rl/blob/master/papers/DQN/Prioritized%20Experience%20Replay.md) | https://arxiv.org/abs/1511.05952                             |          |
|                    | Rainbow: Combining Improvements in Deep Reinforcement Learning (**Rainbow**) [[Markdown]](https://github.com/datawhalechina/easy-rl/blob/master/papers/DQN/Rainbow_Combining%20Improvements%20in%20Deep%20Reinforcement%20Learning.md) | https://arxiv.org/abs/1710.02298                             |          |
|                    | A Distributional Perspective on Reinforcement Learning (**C51**) [[Markdown]](https://github.com/datawhalechina/easy-rl/blob/master/papers/Policy_gradient/A%20Distributional%20Perspective%20on%20Reinforcement%20Learning.md) | https://arxiv.org/abs/1707.06887                             |          |
| Policy -based      | Asynchronous Methods for Deep Reinforcement Learning (**A3C**) [[Markdown]](https://github.com/datawhalechina/easy-rl/blob/master/papers/Policy_gradient/Asynchronous%20Methods%20for%20Deep%20Reinforcement%20Learning.md) | https://arxiv.org/abs/1602.01783                             |          |
|                    | Trust Region Policy Optimization (**TRPO**) [[Markdown]](https://github.com/datawhalechina/easy-rl/blob/master/papers/Policy_gradient/Trust%20Region%20Policy%20Optimization.md) | https://arxiv.org/abs/1502.05477                             |          |
|                    | High-Dimensional Continuous Control Using Generalized Advantage Estimation (**GAE**) [[Markdown]](https://github.com/datawhalechina/easy-rl/blob/master/papers/Policy_gradient/High-Dimensional%20Continuous%20Control%20Using%20Generalized%20Advantage%20Estimation.md) | https://arxiv.org/abs/1506.02438                             |          |
|                    | Proximal Policy Optimization Algorithms (**PPO**) [[Markdown]](https://github.com/datawhalechina/easy-rl/blob/master/papers/Policy_gradient/Proximal%20Policy%20Optimization%20Algorithms.md) | https://arxiv.org/abs/1707.06347                             |          |
|                    | Emergence of Locomotion Behaviours in Rich Environments (**PPO-Penalty**) [[Markdown]](https://github.com/datawhalechina/easy-rl/blob/master/papers/Policy_gradient/Emergence%20of%20Locomotion%20Behaviours%20in%20Rich%20Environments.md) | https://arxiv.org/abs/1707.02286                             |          |
|                    | Scalable trust-region method for deep reinforcement learning using Kronecker-factored approximation (**ACKTP**) [[Markdown]](https://github.com/datawhalechina/easy-rl/blob/master/papers/Policy_gradient/Scalable%20trust-region%20method%20for%20deep%20reinforcement%20learning%20using%20Kronecker-factored.md) | https://arxiv.org/abs/1708.05144                             |          |
|                    | Sample Efficient Actor-Critic with Experience Replay (**ACER**) | https://arxiv.org/abs/1611.01224                             |          |
|                    | Deterministic Policy Gradient Algorithms (**DPG**) [[Markdown]](https://github.com/datawhalechina/easy-rl/blob/master/papers/Policy_gradient/Deterministic%20Policy%20Gradient%20Algorithms.md) | https://proceedings.mlr.press/v32/silver14.html              |          |
|                    | Continuous Control With Deep Reinforcement Learning (**DDPG**) | https://arxiv.org/abs/1509.02971                             |          |
|                    | Addressing Function Approximation Error in Actor-Critic Methods (**TD3**) [[Markdown]](https://github.com/datawhalechina/easy-rl/blob/master/papers/Policy_gradient/Addressing%20Function%20Approximation%20Error%20in%20Actor-Critic%20Methods.md) | https://arxiv.org/abs/1802.09477                             |          |
|                    |                                                              |                                                              |          |
|                    | Q-Prop: Sample-Efficient Policy Gradient with An Off-Policy Critic (**Q-Prop**) | https://arxiv.org/abs/1611.02247                             |          |
|                    | Action-depedent Control Variates for Policy Optimization via Stein’s Identity (**Stein Control Variates**) [[Markdown]](https://github.com/datawhalechina/easy-rl/blob/master/papers/Policy_gradient/Action-depedent%20Control%20Variates%20for%20Policy%20Optimization%20via%20Stein%E2%80%99s%20Identity.md) | https://arxiv.org/abs/1710.11198                             |          |
|                    | The Mirage of Action-Dependent Baselines in Reinforcement Learning [[Markdown]](https://github.com/datawhalechina/easy-rl/blob/master/papers/Policy_gradient/The%20Mirage%20of%20Action-Dependent%20Baselines%20in%20Reinforcement%20Learning.md) | https://arxiv.org/abs/1802.10031                             |          |
|                    | Bridging the Gap Between Value and Policy Based Reinforcement Learning (**PCL**) [[Markdown]](https://github.com/datawhalechina/easy-rl/blob/master/papers/Policy_gradient/Bridging%20the%20Gap%20Between%20Value%20and%20Policy%20Based%20Reinforcement%20Learning.md) | https://arxiv.org/abs/1702.08892                             |          |
| MaxEntropy RL      | Soft Q learning                                              | https://arxiv.org/abs/1702.08165                             |          |
|                    | Soft Actor-Critic: Off-Policy Maximum Entropy Deep Reinforcement Learning with a Stochastic Actor (**SAC**) [[Markdown]](https://github.com/datawhalechina/easy-rl/blob/master/papers/Policy_gradient/Soft%20Actor-Critic_Off-Policy%20Maximum%20Entropy%20Deep%20Reinforcement%20Learning%20with%20a%20Stochastic%20Actor.md) | https://arxiv.org/abs/1801.01290                             |          |
| Multi-Agent        | IQL                                                          | https://doi.org/10.1016/B978-1-55860-307-3.50049-6           |          |
|                    | VDN                                                          | https://arxiv.org/abs/1706.05296                             |          |
|                    | QTRAN                                                        | https://proceedings.mlr.press/v97/son19a.html                |          |
|                    | QMIX                                                         | https://arxiv.org/abs/1803.11485                             |          |
|                    | Weighted QMIX                                                | https://arxiv.org/abs/2006.10800                             |          |
|                    | COMA                                                         | https://arxiv.org/abs/1705.08926                             |          |
|                    | MAPPO                                                        | https://arxiv.org/abs/2103.01955                             |          |
|                    | MADDPG                                                       |                                                              |          |
| Sparse reward      | Hierarchical DQN                                             | https://arxiv.org/abs/1604.06057                             |          |
|                    | ICM                                                          | https://arxiv.org/abs/1705.05363                             |          |
|                    | HER                                                          | https://arxiv.org/abs/1707.01495                             |          |
| Imitation Learning | GAIL                                                         | https://arxiv.org/abs/1606.03476                             |          |
|                    | TD3+BC                                                       | https://arxiv.org/abs/2106.06860                             |          |
| Model based        | Dyna Q                                                       | https://arxiv.org/abs/1801.06176                             |          |



