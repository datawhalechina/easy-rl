[![GitHub issues](https://img.shields.io/github/issues/datawhalechina/easy-rl)](https://github.com/datawhalechina/easy-rl/issues) [![GitHub stars](https://img.shields.io/github/stars/datawhalechina/easy-rl)](https://github.com/datawhalechina/easy-rl/stargazers) [![GitHub forks](https://img.shields.io/github/forks/datawhalechina/easy-rl)](https://github.com/datawhalechina/easy-rl/network) ![Downloads](https://img.shields.io/github/downloads/datawhalechina/easy-rl/total)
<a rel="license" href="http://creativecommons.org/licenses/by-nc-sa/4.0/"><img alt="知识共享许可协议" style="border-width:0" src="https://img.shields.io/badge/license-CC%20BY--NC--SA%204.0-lightgrey" /></a>


# 蘑菇书EasyRL

《Easy RL》主要结合两门课程的内容编写而成。一门是**李宏毅老师**主讲的[《深度强化学习》](http://speech.ee.ntu.edu.tw/~tlkagk/courses_MLDS18.html)，另一门是 **Sergey Levine 老师**在加州大学伯克利分校主讲的 [CS 285《深度强化学习》](https://rail.eecs.berkeley.edu/deeprlcourse-sp26/)。

李宏毅老师善于用生动的例子讲解抽象的算法。比如，在 Atari 乒乓球游戏中，面对迎面飞来的球，智能体该向上移动、向下移动，还是留在原地？本书从这类问题出发，介绍策略梯度、价值函数和深度 Q 网络（DQN）。进阶部分结合 Sergey Levine 老师的课件与课堂讲解，深入讨论基于模型的强化学习、离线强化学习、多任务与分层强化学习等主题。

本书还参考了周博磊老师的[《强化学习纲要》](https://github.com/zhoubolei/introRL)和李科浇老师的[《世界冠军带你从零实践强化学习》](https://aistudio.baidu.com/aistudio/education/group/info/1335)等课程资料。

本教程也称为“蘑菇书”，寓意是希望此书能够为读者注入活力，让读者“吃”下这本蘑菇之后，能够饶有兴致地探索强化学习，像马里奥那样愈加强大，继而在人工智能领域觅得意外的收获。

## 贡献者

<table border="0">
  <tbody>
    <tr align="center" >
      <td>
         <a href="https://github.com/qiwang067"><img width="70" height="70" src="https://github.com/qiwang067.png?s=40" alt="pic"></a><br>
         <a href="https://github.com/qiwang067">Qi Wang</a> 
        <p>第 1–13 章、第 15–31 章教程设计<br>CS 285 实战与配套代码整理<br> 中科院自动化所助理研究员<br> 上海交通大学博士</p>
      </td>
      <td>
         <a href="https://github.com/yyysjz1997"><img width="70" height="70" src="https://github.com/yyysjz1997.png?s=40" alt="pic"></a><br>
         <a href="https://github.com/yyysjz1997">Yiyuan Yang</a> 
        <p>习题设计与第 14 章 <br> 牛津大学博士生<br> 清华大学硕士</p>
      </td>
      <td>
         <a href="https://github.com/JohnJim0816"><img width="70" height="70" src="https://github.com/JohnJim0816.png?s=40" alt="pic"></a><br>
         <a href="https://github.com/JohnJim0816">John Jim</a>
         <p>算法实战<br> 北京大学硕士</p>
      </td>
    </tr>
  </tbody>
</table>


## 在线阅读(内容实时更新)

地址：https://datawhalechina.github.io/easy-rl/

## 内容导航

| 章节                                                         | 习题                                                         | 相关项目                                                     | 配套代码                                                     |
| ------------------------------------------------------------ | ------------------------------------------------------------ | ------------------------------------------------------------ | ------------------------------------------------------------ |
| [第一章 强化学习基础](https://datawhalechina.github.io/easy-rl/#/chapter1/chapter1) | [第一章 习题](https://datawhalechina.github.io/easy-rl/#/chapter1/chapter1_questions&keywords) |                                                              |                                                              |
| [第二章 马尔可夫决策过程 (MDP)](https://datawhalechina.github.io/easy-rl/#/chapter2/chapter2) | [第二章 习题](https://datawhalechina.github.io/easy-rl/#/chapter2/chapter2_questions&keywords) |                                                              | [值迭代算法](https://github.com/datawhalechina/easy-rl/blob/master/notebooks/Value%20Iteration/value_iteration.ipynb) |
| [第三章 表格型方法](https://datawhalechina.github.io/easy-rl/#/chapter3/chapter3) | [第三章 习题](https://datawhalechina.github.io/easy-rl/#/chapter3/chapter3_questions&keywords) | [Q-learning算法实战](https://datawhalechina.github.io/easy-rl/#/chapter3/project1) | [Q-learning](https://github.com/datawhalechina/easy-rl/tree/master/notebooks/Q-learning)，[Sarsa](https://github.com/datawhalechina/easy-rl/blob/master/notebooks/Sarsa.ipynb)，[蒙特卡洛](https://github.com/datawhalechina/easy-rl/blob/master/notebooks/MonteCarlo.ipynb) |
| [第四章 策略梯度](https://datawhalechina.github.io/easy-rl/#/chapter4/chapter4) | [第四章 习题](https://datawhalechina.github.io/easy-rl/#/chapter4/chapter4_questions&keywords) |                                                              | [策略梯度](https://github.com/datawhalechina/easy-rl/blob/master/notebooks/PolicyGradient.ipynb) |
| [第五章 近端策略优化 (PPO) 算法](https://datawhalechina.github.io/easy-rl/#/chapter5/chapter5) | [第五章 习题](https://datawhalechina.github.io/easy-rl/#/chapter5/chapter5_questions&keywords) |                                                              | [PPO](https://github.com/datawhalechina/easy-rl/blob/master/notebooks/PPO.ipynb) |
| [第六章 DQN (基本概念)](https://datawhalechina.github.io/easy-rl/#/chapter6/chapter6) | [第六章 习题](https://datawhalechina.github.io/easy-rl/#/chapter6/chapter6_questions&keywords) |                                                              | [DQN](https://github.com/datawhalechina/easy-rl/blob/master/notebooks/DQN.ipynb) |
| [第七章 DQN (进阶技巧)](https://datawhalechina.github.io/easy-rl/#/chapter7/chapter7) | [第七章 习题](https://datawhalechina.github.io/easy-rl/#/chapter7/chapter7_questions&keywords) | [DQN算法实战](https://datawhalechina.github.io/easy-rl/#/chapter7/project2) | [Double DQN](https://github.com/datawhalechina/easy-rl/blob/master/notebooks/DoubleDQN.ipynb)，[Dueling DQN](https://github.com/datawhalechina/easy-rl/blob/master/notebooks/DuelingDQN.ipynb)，[PER DQN](https://github.com/datawhalechina/easy-rl/blob/master/notebooks/PER_DQN.ipynb)，[Noisy DQN](https://github.com/datawhalechina/easy-rl/blob/master/notebooks/NoisyDQN.ipynb) |
| [第八章 DQN (连续动作)](https://datawhalechina.github.io/easy-rl/#/chapter8/chapter8) | [第八章 习题](https://datawhalechina.github.io/easy-rl/#/chapter8/chapter8_questions&keywords) |                                                              |                                                              |
| [第九章 演员-评论员算法](https://datawhalechina.github.io/easy-rl/#/chapter9/chapter9) | [第九章 习题](https://datawhalechina.github.io/easy-rl/#/chapter9/chapter9_questions&keywords) |                                                              | [A2C](https://github.com/datawhalechina/easy-rl/blob/master/notebooks/A2C.ipynb) |
| [第十章 演员与评论员的训练方法](https://datawhalechina.github.io/easy-rl/#/chapter24/chapter24) | | | |
| [第十一章 稀疏奖励](https://datawhalechina.github.io/easy-rl/#/chapter10/chapter10) | [第十一章 习题](https://datawhalechina.github.io/easy-rl/#/chapter10/chapter10_questions&keywords) |                                                              |                                                              |
| [第十二章 模仿学习](https://datawhalechina.github.io/easy-rl/#/chapter11/chapter11) | [第十二章 习题](https://datawhalechina.github.io/easy-rl/#/chapter11/chapter11_questions&keywords) |                                                              |                                                              |
| [第十三章 深度确定性策略梯度 (DDPG) 算法](https://datawhalechina.github.io/easy-rl/#/chapter12/chapter12) | [第十三章 习题](https://datawhalechina.github.io/easy-rl/#/chapter12/chapter12_questions&keywords) | [DDPG算法实战](https://datawhalechina.github.io/easy-rl/#/chapter12/project3) | [DDPG](https://github.com/datawhalechina/easy-rl/blob/master/notebooks/DDPG.ipynb) |
| [第十四章 AlphaStar 论文解读](https://datawhalechina.github.io/easy-rl/#/chapter13/chapter13) |                                                              |                                                              |                                                              |
| [第十五章 多任务与分层强化学习](https://datawhalechina.github.io/easy-rl/#/chapter17/chapter17) | | | |
| [第十六章 基于模型的强化学习](https://datawhalechina.github.io/easy-rl/#/chapter18/chapter18) | | | |
| [第十七章 序列与大语言模型中的强化学习](https://datawhalechina.github.io/easy-rl/#/chapter19/chapter19) | | [GRPO 实战](https://datawhalechina.github.io/easy-rl/#/GRPO) | [组相对策略优化起始代码](https://github.com/datawhalechina/easy-rl/tree/master/docs/hw4) |
| [第十八章 行为的监督学习（一）行为克隆与分布偏移](https://datawhalechina.github.io/easy-rl/#/chapter21/chapter21) | | | |
| [第十九章 行为的监督学习（二）历史信息与多峰动作分布](https://datawhalechina.github.io/easy-rl/#/chapter22/chapter22) | | [模仿学习实战](https://datawhalechina.github.io/easy-rl/#/HW1) | [模仿学习起始代码](https://github.com/datawhalechina/easy-rl/tree/master/docs/hw1) |
| [第二十章 离线强化学习](https://datawhalechina.github.io/easy-rl/#/chapter23/chapter23) | | [离线强化学习实战](https://datawhalechina.github.io/easy-rl/#/HW5) | [离线强化学习起始代码](https://github.com/datawhalechina/easy-rl/tree/master/docs/hw5) |
| [第二十一章 强化学习中的探索](https://datawhalechina.github.io/easy-rl/#/chapter25/chapter25) | | | |
| [第二十二章 变分推断](https://datawhalechina.github.io/easy-rl/#/chapter26/chapter26) | | | |
| [第二十三章 强化学习中的变分推断与控制即推断](https://datawhalechina.github.io/easy-rl/#/chapter27/chapter27) | | | |
| [第二十四章 最大熵强化学习与逆强化学习](https://datawhalechina.github.io/easy-rl/#/chapter28/chapter28) | | | |
| [第二十五章 强化学习理论](https://datawhalechina.github.io/easy-rl/#/chapter29/chapter29) | | | |
| [第二十六章 从重要性采样到 PPO 裁剪](https://datawhalechina.github.io/easy-rl/#/chapter30/chapter30) | | | |
| [第二十七章 策略改进、信赖域与自然策略梯度](https://datawhalechina.github.io/easy-rl/#/chapter31/chapter31) | | | |
| [第二十八章 迁移学习与元强化学习](https://datawhalechina.github.io/easy-rl/#/chapter32/chapter32) | | | |
| [第二十九章 从模仿学习到强化学习](https://datawhalechina.github.io/easy-rl/#/chapter34/chapter34) | | | |
| [第三十章 强化学习的挑战与开放问题](https://datawhalechina.github.io/easy-rl/#/chapter20/chapter20) | | | |
| [第三十一章 深度强化学习前沿与科研方法](https://datawhalechina.github.io/easy-rl/#/chapter33/chapter33) | | | |
| [ICLR'25 Oral 强化学习玩MineCraft](https://datawhalechina.github.io/easy-rl/#/chapter14/ls-imagine) |                                                              |                                                              |                                                              |
| [视觉强化学习论文清单（Awesome Visual RL）](https://github.com/qiwang067/awesome-visual-rl) |                                                              |                                                              |                                                              |
| [世界模型的本质](https://datawhalechina.github.io/easy-rl/#/chapter16/chapter16) |                                                              |                                                              |                                                              |

## 使用说明

* 第 4 至 9 章、第 11 章和第 12 章为[李宏毅《深度强化学习》](http://speech.ee.ntu.edu.tw/~tlkagk/courses_MLDS18.html)的部分；
* 第 1 章和第 2 章根据[《强化学习纲要》](https://github.com/zhoubolei/introRL)整理而来；
* 第 3 章和第 13 章根据[《世界冠军带你从零实践强化学习》](https://aistudio.baidu.com/aistudio/education/group/info/1335) 整理而来。
* 第 10 章、第 15 至 27 章、第 29 章和第 30 章根据 Sergey Levine 老师在加州大学伯克利分校主讲的 [CS 185/285《深度强化学习》（2026 年春季）](https://rail.eecs.berkeley.edu/deeprlcourse-sp26/) 的课件与课堂字幕整理而成。第 16.4 节还参考了 CS 285（2023 年）第 10 讲《最优控制与规划》。
* 第 28 章根据 Sergey Levine 老师主讲的 CS 285（2023 年）第 22 讲《元学习与迁移学习》的课件与课堂字幕整理而成。
* 第 31 章根据 Chelsea Finn 老师在斯坦福大学主讲的 [CS 224R《深度强化学习》（2025 年春季）](https://cs224r.stanford.edu/spring_2025/) 第 18 讲的课件与课堂字幕整理，并结合[2026 年课件](https://cs224r.stanford.edu/slides/18_cs224r_frontiers_how_to_research_2026.pdf)补充算法回顾和 Hi Robot 案例。

## 纸质版

<img src="https://raw.githubusercontent.com/datawhalechina/easy-rl/master/docs/res/mogu.png" width="300">

推荐购买链接：[京东](https://item.jd.com/13075567.html) | [当当](http://product.dangdang.com/29374163.html) 

<table border="0">
  <tbody>
    <tr align="center" >
      <td>
         <img width="120" height="120" src="https://raw.githubusercontent.com/datawhalechina/easy-rl/master/docs/res/qrcode_jingdong.jpg" alt="pic">
        <br>
        <p>推荐京东扫码购买</p>
              </td>
    <td>
    <img width="120" height="120" src="https://raw.githubusercontent.com/datawhalechina/easy-rl/master/docs/res/qrcode_dangdang.png" alt="pic"><br>
    <p>当当扫码购买</p>
      </td>
    </tr>
  </tbody>
</table>


豆瓣评分：https://book.douban.com/subject/35781275/

> [!IMPORTANT]
**勘误修订表**：https://datawhalechina.github.io/easy-rl/#/errata

## PDF 下载

> **阅读提示**　PDF 版已很久没有更新，部分新增章节和修订内容仅收录在在线版中。建议优先阅读[在线版](https://datawhalechina.github.io/easy-rl/)。

地址：https://github.com/datawhalechina/easy-rl/releases

国内地址：链接: https://pan.baidu.com/s/1isqQnpVRWbb3yh83Vs0kbw 提取码: us6a

压缩版(推荐网速较差的读者使用，文件小，图片分辨率较低)：链接: https://pan.baidu.com/s/1mUECyMKDZp-z4-CGjFhdAw 提取码: tzds

## 纸质版和PDF版的区别

PDF版本是全书初稿，人民邮电出版社的编辑老师们对初稿进行了反复修缮，最终诞生了纸质书籍，在此向人民邮电出版社的编辑老师的认真严谨表示衷心的感谢！（附：校对样稿）

<center class="half"><img src="https://raw.githubusercontent.com/datawhalechina/easy-rl/master/docs/res/yanggao.png" width="680"></center>

## 算法实战

如果刚开始使用 PyTorch，可以先读 [CS 285 PyTorch 中文教程（2023 年秋季）](https://github.com/datawhalechina/easy-rl/blob/master/notebooks/CS_285_Fa23_PyTorch_Tutorial.ipynb)，从张量和自动微分学起，再用专家数据训练一个高斯策略。[在 Colab 中运行](https://colab.research.google.com/github/datawhalechina/easy-rl/blob/master/notebooks/CS_285_Fa23_PyTorch_Tutorial.ipynb)

* [蘑菇书附书代码](https://github.com/datawhalechina/easy-rl/tree/master/notebooks)
* [JoyRL离线版](https://github.com/johnjim0816/rl-tutorials/tree/master/joyrl)
* [JoyRL上线版](https://github.com/datawhalechina/joyrl)

## 经典强化学习论文解读

[点击](https://github.com/datawhalechina/easy-rl/tree/master/papers)或者网页点击```papers```文件夹进入经典强化学习论文解读

## 扩展资源
- 对**强化学习玩我的世界（Minecraft）游戏**感兴趣的读者，可阅读 [LS-Imagine](https://github.com/qiwang067/LS-Imagine)
- 对**视觉强化学习**感兴趣的读者，可阅读[Awesome Visual RL](https://github.com/qiwang067/awesome-visual-rl)
- 对**深度学习**感兴趣的读者，可阅读[李宏毅深度学习教程LeeDL-Tutorial](https://github.com/datawhalechina/leedl-tutorial)

## 相关视频内容

* [《Datawhale强化学习教程》出版](https://www.bilibili.com/video/BV1rb4y1x7Zd/?spm_id_from=333.999.0.0&vd_source=642fa389e9e78cff4881c038963ac312)
* [蘑菇书起源与RL入门指南](https://www.bilibili.com/video/BV1HZ4y1v7eX/?spm_id_from=333.999.0.0&vd_source=642fa389e9e78cff4881c038963ac312)
* [蘑菇书开源组队学习活动](https://www.bilibili.com/video/BV1Ha41197Pg/?spm_id_from=333.999.0.0&vd_source=642fa389e9e78cff4881c038963ac312)
* [蘑菇书开源学习与成长](https://www.bilibili.com/video/BV1xW4y1B72o/?spm_id_from=333.999.0.0&vd_source=642fa389e9e78cff4881c038963ac312)


## 引用信息

```
王琦，杨毅远，江季，Easy RL：强化学习教程，人民邮电出版社，https://github.com/datawhalechina/easy-rl, 2022.
Qi Wang, Yiyuan Yang, Ji Jiang，Easy RL: Reinforcement Learning Tutorial，Posts & Telecom Press，https://github.com/datawhalechina/easy-rl, 2022.
```

```bibtex
@book{wang2022easyrl,
title = {Easy RL：强化学习教程},
publisher = {人民邮电出版社},
year = {2022},
author = {王琦，杨毅远，江季},
address = {北京},
isbn = {9787115584700},
url = {https://github.com/datawhalechina/easy-rl}
}
```

```bibtex
@book{wang2022easyrl,
title = {Easy RL: Reinforcement Learning Tutorial},
publisher = {Posts & Telecom Press},
year = {2022},
author = {Qi Wang, Yiyuan Yang, Ji Jiang},
address = {Beijing},
isbn = {9787115584700},
url = {https://github.com/datawhalechina/easy-rl}
}
```

如果您需要转载该教程的内容，请注明出处：[https://github.com/datawhalechina/easy-rl](https://github.com/datawhalechina/easy-rl)。

## 致谢

特别感谢 [@Sm1les](https://github.com/Sm1les)、[@LSGOMYP](https://github.com/LSGOMYP) 对本项目的帮助与支持。

另外，十分感谢大家对于Easy-RL的关注。
[![Stargazers repo roster for @datawhalechina/easy-rl](https://reporoster.com/stars/datawhalechina/easy-rl)](https://github.com/datawhalechina/easy-rl/stargazers)
[![Forkers repo roster for @datawhalechina/easy-rl](https://reporoster.com/forks/datawhalechina/easy-rl)](https://github.com/datawhalechina/easy-rl/network/members)

## 关注我们
扫描下方二维码关注公众号：Datawhale，回复关键词“Easy-RL”，即可加入“Easy-RL读者交流群”
<div align=center><img src="https://raw.githubusercontent.com/datawhalechina/easy-rl/master/docs/res/qrcode.jpeg" width = "250" height = "270" alt="Datawhale是一个专注AI领域的开源组织，以“for the learner，和学习者一起成长”为愿景，构建对学习者最有价值的开源学习社区。关注我们，一起学习成长。"></div>

## LICENSE
<a rel="license" href="http://creativecommons.org/licenses/by-nc-sa/4.0/"><img alt="知识共享许可协议" style="border-width:0" src="https://img.shields.io/badge/license-CC%20BY--NC--SA%204.0-lightgrey" /></a><br />本作品采用<a rel="license" href="http://creativecommons.org/licenses/by-nc-sa/4.0/">知识共享署名-非商业性使用-相同方式共享 4.0 国际许可协议</a>进行许可。

## Star History
[![Star History](https://api.star-history.com/svg?repos=datawhalechina/easy-rl)](https://star-history.com/#datawhalechina/easy-rl&Date)
