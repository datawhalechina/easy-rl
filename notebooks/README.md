# 蘑菇书附书代码

## PyTorch 入门

[CS 285 PyTorch 中文教程（2023 年秋季）](./CS_285_Fa23_PyTorch_Tutorial.ipynb) · [在 Colab 中运行](https://colab.research.google.com/github/datawhalechina/easy-rl/blob/master/notebooks/CS_285_Fa23_PyTorch_Tutorial.ipynb)

教程从 NumPy 广播和张量形状讲起，演示自动微分、正弦曲线拟合与高斯策略的行为克隆。用 CPU 即可完成两个训练示例。在本地运行需要 Jupyter、NumPy、Matplotlib 和 PyTorch，无需安装 Gym。

## 附书算法代码安装说明

目前支持Python 3.7和Gym 0.25.2版本。

创建Conda环境（需先安装Anaconda）
```bash
conda create -n joyrl python=3.7
conda activate joyrl
pip install -r requirements.txt
```

安装Torch：

```bash
# CPU
conda install pytorch==1.10.0 torchvision==0.11.0 torchaudio==0.10.0 cpuonly -c pytorch
# GPU
conda install pytorch==1.10.0 torchvision==0.11.0 torchaudio==0.10.0 cudatoolkit=11.3 -c pytorch -c conda-forge
# GPU镜像安装
pip install torch==1.10.0+cu113 torchvision==0.11.0+cu113 torchaudio==0.10.0 --extra-index-url https://download.pytorch.org/whl/cu113
```
