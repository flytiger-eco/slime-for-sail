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

- CPU（`num_gpus == 0`）按 `test_file` 去重，共 90 个：其中 87 个属于始终运行的
  原生 `cpu-unittest`（82）+ `agent-test`（5），由 `run_cpu_cases.sh` 在 `ubuntu-latest`
  顺序执行（依赖安装方式与原生 cpu-unittest 一致）；其余 3 个零 GPU 用例
  （`utils/test_sglang_arguments.py`、`utils/test_sglang_config.py`、
  `test_glm5_indexer_q_norm.py`）原生属于 label 门控的 `e2e-test-sglang-config` /
  `e2e-test-precision`，依赖镜像内 sglang/megatron，随对应镜像组运行
  （`cluster-task` 的 `nproc_per_node` 用 `matrix.num_gpus || 1` 申请 1 卡）。
- GPU（`num_gpus > 0`）按 `(test_file, test_args, use_deepep, use_fp8_rollout,
  enable_eval)` 去重，共 48 条，与 `ppu-ut-20261215/inventory.json` 对齐。各个 GPU job
  按原生 `jobs` 成员关系取子集（含上述 3 条零 GPU 镜像用例，组间重叠的用例在多个
  label 共存时各自运行）：`e2e-test-sglang-config` 6、`e2e-test-megatron` 44、
  `e2e-test-precision` 2、`e2e-test-ckpt` 5。
- `prepare` job 输出各 GPU 组的 matrix JSON；`ci_cases.py` 也支持本地查看：
  - `python3 .github/scripts/ppu/ci_cases.py --summary`
  - `python3 .github/scripts/ppu/ci_cases.py --job e2e-test-megatron --format matrix`
  - `python3 .github/scripts/ppu/ci_cases.py --compare-inventory ppu-ut-20261215/inventory.json`

## 已知失败基线

`.github/scripts/ppu/known_failures.txt` 每行 `test_file<TAB>category<TAB>reason`：

- `known1`：PPU 精度门控断言失败（8 条）；
- `known2`：nixl 传输段错误 / Ray object-release 回调崩溃（2 条）；
- `known3`：810E 暂不支持：FP8 rollout 的 MoE 专家需要 DeepGEMM 的 FP8 分组 GEMM，PPU `deep_gemm`
  wheel 在 810E 上没有这个内核（`Support for AIU_LOAD has not been enabled`）。共 2 条：
  `test_qwen3_30B_A3B.py`、`test_qwen3_30B_A3B_r3.py`（`use_fp8_rollout=1` + `use_deepep=1`）。
  根因与所需条件见 `docker/ppu_patch/v0.5.15.post1/PATCH-LOG.md` 的 "Not fixable by a patch"；
  wheel 补齐后用例会通过，按 positive deviation 报出，届时把这两行从基线删除；
- `known4`：810E 暂不支持：确定性推理栈在 PPU wheel 中缺失（`deep_gemm.set_batch_invariant`、
  `deep_ep` 的 `align_fp8_quantization`），用例的前置探针让 pytest 自行 skip（rc=0）。共 2 条：
  `test_glm52_layerwise_zero_e2e.py`、`test_glm52_6layer_deterministic_e2e.py`。根因见同一个
  "Not fixable by a patch"；wheel 补齐后用例会真正执行。
- `border`：允许 pass/fail 的边界用例（`test_qwen2.5_0.5B_fanout_short.py`）。

判定由 `.github/scripts/ppu/classify_result.py` 完成：

- `load_known_failures` 与 `ci_cases.py` 共用，校验 malformed 行、未知 category 与
  冲突 category，并对 key 做规范化（去掉 `./` 与 `tests/` 前缀，查表不再只看 basename）。
- `known1` 仅接受真实精度断言：`AssertionError` + `assert log_dict["train/kl_loss"]`
  或 `train/ppo_kl` `< 1e-8`，或 `assert abs(reduced_log_dict["rollout/log_probs"] -
  reduced_log_dict["rollout/ref_log_probs"]) < 1e-8`。
- `known2` 仅接受 Ray object-release 回调崩溃链（`free_actor_object_callback` +
  `PyTraceBack_Here`/`PyException_GetTraceback` + `SYSTEM_ERROR`），或
  `SYSTEM_ERROR` + `nixl`；裸 `Segmentation fault`/`SIGSEGV` 不再放行。
- `known3` 仅接受完整日志中出现 DeepGEMM 的设备断言原文
  `Support for AIU_LOAD has not been enabled for PPU0015_AIU_LOAD_IMPL`（该断言在日志里出现
  几千行、且远在末尾 600 行之前，所以不按 tail 匹配）。
- `known4` 仅接受 pytest 自行 skip 且日志同时含 `deterministic stack unavailable` 与
  `AssertionError: DeepGEMM lacks set_batch_invariant` 的运行（rc=0，`skipped > 0`），
  记 `FAIL-KNOWN-4` 放行；其它 skip 仍判 `FAIL-SKIPPED`。
- 仅当失败日志命中对应类别的 signature 时才按 expected-fail 放行（GitHub notice，退出码 0）；
- `border` 用例失败也放行；known/border 用例通过记为 positive deviation，不报错；
- 超时（timeout）一律判失败，即使用例属于 known/border；
- GPU 模式 `rc == 0` 时若 pytest 汇总显示 `skipped > 0` 判 `FAIL-SKIPPED`（退出码 1，
  避免被 skip 的用例误判通过），若 `passed == 0` 判 `FAIL-NO-TESTS`；CPU 模式仍只看
  rc，skipped 仅记录在日志；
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
  用例 `MC_FORCE_TCP=1`、fanout 用例 dummy proxy、短路径 `RAY_TMPDIR`
  （`/tmp/ppu-ray-XXXXXX`，避免超 Unix socket 107 字节限制）；用例结束清理 pod
  内残留的 ray/sglang 进程。单用例 timeout 默认 3600s。
- 若 checkout 中存在 `docker/ppu_patch/*/slime.patch`，脚本会将其应用到 checkout 并通过
  `PYTHONPATH` 优先使用 checkout 源码；patch 既不能 reverse 也不能 forward 应用时
  视为 setup failure（输出 ERROR 并 `exit 2`），不再静默回退镜像内 slime。不存在 patch
  时使用镜像内已打 patch 的 `/root/slime`（与原生不同的唯一原因：避免
  `pip install -e .` 覆盖镜像里的 PPU slime 修复）。
- 镜像预装 `straw-queue==0.1.2`；`ci.yml` 与 `ppu-linux-810-test.yml` 的 hosted CPU
  依赖安装也固定 `straw-queue==0.1.2`（PyPI cp310 wheel），避免未固定版本漂移；pod 内
  不联网重装依赖，仅在 `STRAW=true` 用例做 import 自检。

## 触发与镜像解析

- GPU job 触发条件：`workflow_dispatch`，或**同仓 PR**（
  `pull_request.head.repo.full_name == github.repository`）带有原生 label：
  `run-ci-sglang-config` / `run-ci-megatron` / `run-ci-precision` / `run-ci-ckpt`；
  fork PR 即使携带持久 label 也不会进入自托管 PPU 集群；CPU job 始终运行。
- `docker/Dockerfile.ppu` 存在性守卫与镜像解析统一由 `ubuntu-latest` 上的共享
  `resolve-image` job 完成：checkout 一次、判断 Dockerfile 存在性、处理
  `workflow_dispatch` 手动 `image` 覆盖、解析已发布的 digest 镜像（同 commit 构建
  的 `ppu-image-publication-<run_attempt>` artifact，校验 `publishedImage`，必要时
  回退分支最近成功发布；初始等待构建注册为 6×10s，找到构建后最长等待 210 分钟）。
  Dockerfile 缺失时输出空 `image` 并写一次 step summary；4 个 GPU job 通过
  `needs: [prepare, resolve-image]` 复用该输出。
- `workflow_dispatch` 可选输入 `image` 可覆盖镜像解析（用于 Dockerfile 未合入前手动验证）。
- 日志：CPU cases 日志保存在 `/tmp/ppu-cpu-logs` 并上传 artifact；GPU 日志通过 pod
  stdout 输出到 job log（分类结果打印 `::notice` / `::error` annotation）。

## 本地校验

```bash
python3 -m py_compile .github/scripts/ppu/ci_cases.py .github/scripts/ppu/classify_result.py
for f in .github/scripts/ppu/run_cpu_cases.sh .github/scripts/ppu/run_test_cases.sh; do bash -n "$f"; done
python3 -c "import yaml; [yaml.safe_load(open(p)) for p in ['.github/workflows/ci.yml', '.github/workflows/ppu-docker-build.yml', '.github/workflows/ppu-linux-810-test.yml']]"
python3 .github/scripts/ppu/ci_cases.py --summary
python3 .github/scripts/ppu/ci_cases.py --compare-inventory /cpfs/share/mentu.ljw/ppu-ut-20261215/inventory.json
```
