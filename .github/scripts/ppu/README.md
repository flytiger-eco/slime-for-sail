# slime PPU CI overlay

本目录是 slime v0.4.0 的 PPU（SAIL）CI overlay，提供两个追加工作流（不改原生
`pr-test.yml` / `pr-test.yml.j2` 等）：

- `.github/workflows/ppu-docker-build.yml`：基于 `docker/Dockerfile.ppu` 构建并推送
  `ghcr.io/<owner>/slime-for-sail` 镜像（仅登录 GHCR，不引用 base registry secrets）。
- `.github/workflows/ppu-linux-810-test.yml`：CPU/agent 单测在 `ubuntu-latest` 运行；
  GPU 套件按原生 label 门控，通过 `flytiger-eco/shared-workflows/cluster-task@main`
  在 Zhenwu 810E 队列运行。

## 测试清单来源

`.github/scripts/ppu/ci_cases.py` 在运行时解析原生 `.github/workflows/pr-test.yml`
的 matrix，不维护第二份清单：

- CPU（`num_gpus == 0`）按 `test_file` 去重，共 90 个（82 `cpu-unittest` + 5
  `agent-test` + 2 `e2e-test-sglang-config` + 1 `e2e-test-precision`），全部由
  `run_cpu_cases.sh` 在 `ubuntu-latest` 顺序执行（依赖安装方式与原生 cpu-unittest 一致）。
- GPU（`num_gpus > 0`）按 `(test_file, test_args, use_deepep, use_fp8_rollout,
  enable_eval)` 去重，共 48 条，与 `ppu-ut-20261215/inventory.json` 对齐。
  各个 GPU job 按原生 `jobs` 成员关系取子集：`e2e-test-sglang-config` 4、
  `e2e-test-megatron` 44、`e2e-test-precision` 1、`e2e-test-ckpt` 5（与原生 label
  语义一致，重叠用例在多个 label 同时存在时会各自运行）。
- `prepare` job 输出各 GPU 组的 matrix JSON；`ci_cases.py` 也支持本地查看：
  - `python3 .github/scripts/ppu/ci_cases.py --summary`
  - `python3 .github/scripts/ppu/ci_cases.py --job e2e-test-megatron --format matrix`
  - `python3 .github/scripts/ppu/ci_cases.py --compare-inventory ppu-ut-20261215/inventory.json`

## 已知失败基线

`.github/scripts/ppu/known_failures.txt` 每行 `test_file<TAB>category<TAB>reason`：

- `known1`：PPU 精度门控断言失败（8 条）；
- `known2`：nixl 传输段错误 / Ray object-release 回调崩溃（2 条）；
- `border`：允许 pass/fail 的边界用例（`test_qwen2.5_0.5B_fanout_short.py`）。

判定由 `.github/scripts/ppu/classify_result.py` 完成，复刻已验证的分类规则：

- 仅当失败日志命中对应类别的 signature 时才按 expected-fail 放行（GitHub notice，退出码 0）；
- `border` 用例失败也放行；known/border 用例通过记为 positive deviation，不报错；
- 超时（timeout）一律判失败，即使用例属于 known/border；
- 基线外失败（包括 known 用例出现不匹配的 signature）一律判红，不新增白名单。

更新基线时同时更新 `known_failures.txt` 并确认 `classify_result.py` 的分类规则；
不要修改测试断言或 `--ci-test` 门禁。

## Zhenwu 810E 挂载与模型/数据集视图

- `HOST_VOLUMES: /nas_aisw:/nas_aisw`（Zhenwu 810E 与 Zhenwu M890 共享）。
- `run_test_cases.sh` 在 pod 内创建可写 `/root/models`、`/root/datasets` 目录，并把
  共享存储里的模型/数据集软链到测试期望的路径：
  - `/root/models/<name>` → `/nas_aisw/datasets/checkpoints/LLM/<org>/<version>/<name>`（12 个模型）
  - `/root/datasets/<name>` → `/nas_aisw/datasets/datasets/LLM/zhuzilin/v1.0/<name>`（gsm8k / dapo-math-17k / aime-2024）
- `/root/models` 保持真实可写目录，供 checkpoint 测试（`Qwen3-4B_slime_*`）和
  `*_torch_dist` 转换写入；`/dev/shm` 会尝试 remount 到 128G 以容纳 Qwen3.5-0.8B 转换。
- 单集环境适配（沿用 UT 实测配置）：`HF_HUB_OFFLINE=1`、unset `WANDB_API_KEY`、
  `SGLANG_HOST_IP=127.0.0.1`、`DEEPEP_DISABLE_NETWORK=1`、PD/mooncake/external_pd
  用例 `MC_FORCE_TCP=1`、fanout 用例 dummy proxy、独立 `RAY_TMPDIR`；用例结束清理 pod
  内残留的 ray/sglang 进程。单用例 timeout 默认 3600s。
- 若 checkout 中存在 `docker/ppu_patch/*/slime.patch`，脚本会将其应用到 checkout 并通过
  `PYTHONPATH` 优先使用 checkout 源码；不存在时使用镜像内已打 patch 的 `/root/slime`
  （与原生不同的唯一原因：避免 `pip install -e .` 覆盖镜像里的 PPU slime 修复）。
- 镜像已预装 `straw-queue==0.1.2`，pod 内不联网重装依赖，仅在 `STRAW=true` 用例做 import 自检。

## 触发与镜像解析

- GPU job 触发条件：`workflow_dispatch`，或 PR 带有原生 label：
  `run-ci-sglang-config` / `run-ci-megatron` / `run-ci-precision` / `run-ci-ckpt`；
  CPU job 始终运行。
- `docker/Dockerfile.ppu` 存在性守卫：当前 `v0.4.0-ci` 基于纯 `v0.4.0` 尚未包含
  Dockerfile，工作流会跳过 Zhenwu 810E 步骤并在 step summary 说明；cherry-pick PPU
  Dockerfile/patch commit 后自动激活。
- `workflow_dispatch` 可选输入 `image` 可覆盖镜像解析（用于 Dockerfile 未合入前手动验证）；
  否则通过 `ppu-docker-build.yml` 的 `ppu-image-publication-<run_attempt>` artifact
  解析同 commit 发布的 digest 镜像，并回退到分支最近一次成功发布。
- 日志：CPU cases 日志保存在 `/tmp/ppu-cpu-logs` 并上传 artifact；GPU 日志通过 pod
  stdout 输出到 job log（分类结果打印 `::notice` / `::error` annotation）。

## 本地校验

```bash
python3 -m py_compile .github/scripts/ppu/ci_cases.py .github/scripts/ppu/classify_result.py
bash -n .github/scripts/ppu/run_cpu_cases.sh .github/scripts/ppu/run_test_cases.sh
python3 -c "import yaml; [yaml.safe_load(open(p)) for p in ['.github/workflows/ppu-docker-build.yml', '.github/workflows/ppu-linux-810-test.yml']]"
python3 .github/scripts/ppu/ci_cases.py --summary
python3 .github/scripts/ppu/ci_cases.py --compare-inventory /cpfs/share/mentu.ljw/ppu-ut-20261215/inventory.json
```
