# Copyright © 2026 Zhejiang Runhe Cloud Intelligence Technology Co., Ltd

# PPU

## 简介

Slime-for-SAIL 基于开源 slime v0.3.0 针对平头哥发布的 AI 加速芯片（真武 PPU）进行适配，不包含独立的 slime 版本，适配产物为补丁与 Dockerfile（均已提交在仓库 `docker/` 目录下）。本教程介绍其在真武 PPU 平台上的安装与使用。

## Docker 镜像

Slime-for-SAIL v0.3.0 暂不提供官方 Docker 镜像，需在真武 PPU 平台上自行构建。构建所需文件均在仓库内：`docker/Dockerfile.ppu` 与 `docker/ppu_patch/latest/sglang.patch`，构建过程自动完成全部依赖安装与 PPU 兼容性补丁。

### 前置条件

- 真武 PPU 平台设备 810E 或 M890 可用，并且已安装驱动
- Docker 环境，支持 `--privileged` 模式
- 构建机需能访问 GitHub、阿里云 PyPI 与 flytiger PyPI（`pkg.flytiger-eco.com`）；若经代理，通过 `--build-arg` 传入
- 2v2 SDK 基础镜像已拉取到本地（`docker/Dockerfile.ppu` 的 `FROM` 引用该镜像）：

```bash
# SDK 2.2.0 配套 rlbase 基础镜像（20261008 版本）
docker pull pkg.flytiger-eco.com/docker_release/llm:sdk2.2.0-pytorch2.10.0-ubuntu24.04-cuda13.0-rlbase0.5.12-py312-20261008
```

### 构建镜像

在 slime 仓库根目录（`v0.3.0_v0.1.0_release` 分支）执行以下命令构建镜像：

```bash
# 克隆仓库并切到 release 分支（已有仓库可跳过）
git clone -b v0.3.0_v0.1.0_release https://github.com/flytiger-eco/slime-for-sail.git
cd slime
docker build -f docker/Dockerfile.ppu -t slime-sail:v0.3.0 \
    --network=host \
    .
```

若构建机经代理访问外网，追加 `--build-arg http_proxy=$http_proxy --build-arg https_proxy=$https_proxy --build-arg no_proxy=$no_proxy`。

该镜像基于开源 slime v0.3.0，构建过程参考 slime 官方 Dockerfile（[docker/Dockerfile @ v0.3.0](https://github.com/THUDM/slime/blob/v0.3.0/docker/Dockerfile)），针对 PPU 环境适配。构建过程会自动完成以下步骤：

- 配置构建环境：跳过 SSL 证书校验，GitHub 克隆直连
- 安装 PPU 相关依赖：Transformer Engine 2.16 与 apex、ray、nvidia-modelopt、onnxscript、typer、Megatron-Bridge、mbridge、sgl-router、TMS、Triton
- 拉取 Megatron-LM 并应用 slime 仓库自带的 `megatron.patch`
- 应用 SGLang PPU 适配补丁 `docker/ppu_patch/latest/sglang.patch`（42 个文件）：基于 slime 官方 [sglang patch](https://github.com/THUDM/slime/blob/v0.3.0/docker/patch/v0.5.12.post1/sglang.patch)，针对 [PPU SGLang 0.5.12+v0.1.0](https://github.com/flytiger-eco/sglang-for-sail/tree/0.5.12%2Bv0.1.0) 适配；包含 Endpoint 修复、权重接口与 PD 分离传输适配等
- 安装官方 slime v0.3.0（含 `requirements.txt`）
- 更换线性注意力内核包：移除冲突的内建 `fla 1.0.0`，安装 `pla==1.0.0` 与 `flash_linear_attention==0.4.1`（PPU SAIL 内核）
- 移除 `flash_attn_4`（FA4）包：其在 PPU 上不可用，移除后 TE 回退到 FA3（`flash_attn_3`）
- 应用 PPU 兼容补丁（slime 源码）：权重更新 gloo barrier（Patch 1）、Megatron-Bridge 权重转换 2 元组兼容（Patch 2）

## 快速开始

### 环境准备

基于构建好的 `slime-sail:v0.3.0` 镜像启动容器：

```bash
export IMAGE_NAME=slime-sail:v0.3.0

docker run -d --name slime-sail \
  -e HOST_HOSTNAME=$(hostname) -e IMAGE_NAME=${IMAGE_NAME} \
  --privileged --shm-size=64g \
  --ulimit memlock=-1 --ulimit stack=67108864 --ulimit nofile=262144:262144 --init --pid=host \
  --device=/dev/infiniband --device=/dev/alixpu_ctl --device=/dev/alixpu \
  -v <path to host>:<path to container> -w <path to your workspace> \
  ${IMAGE_NAME} \
  sleep infinity
```

后续所有命令均在容器内执行：

```bash
docker exec -it slime-sail bash
```

### 验证环境

容器启动后，可运行以下单元测试用例验证环境（默认需要 4 张 PPU 卡）：

```bash
cd /root/slime
# 若无法直连 HuggingFace，可先设置镜像端点：
# export HF_ENDPOINT=https://hf-mirror.com
CUDA_VISIBLE_DEVICES=0,1,2,3 python3 tests/test_qwen3.5_0.8B_gsm8k_short.py
```

更多用法请参考 slime [官方使用指南](https://github.com/THUDM/slime/blob/v0.3.0/docs/zh/get_started/quick_start.md)。
