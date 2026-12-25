# DeepSeek V4.1 TK300 Decode 移植记录

目标分支 `dev/dsv4.1_tk300_decode_v035` 以官方 `v0.35.0`
（`4cc0dd4cb9`）为基线。来源是 `dev/dsv4.1_tk300_decode`
的 `v0.33.0..7f5292de0d`；按移植审阅稿第二版和 245 条源提交台账复核。
目标部署是 **DEP8 Full-Prefill Mooncake → TK300 DEP32 Decode**，保留
DSpark、NVFP4 主 KV 与 MXFP4 Indexer KV。这里记录移植范围、算子版本与 TK300 实测结果。

## 已移植的功能

| 功能 | 来源与目标落点 |
| --- | --- |
| SM120 Indexer adaptive metadata | `fc77da7b30` E；回补上游 #65527，vLLM `b31c175e44`。按设备上的真实请求边界展平验证行。 |
| DSpark DP 对齐后回填 | `fc77da7b30` F；回补 #70191，vLLM `5042d7b78a`。只在最终的可变长 decode 图有余量时补回已提案的 draft。 |
| DSpark DP 投票前预算 | `c8329e353c` → vLLM `5042d7b78a`；DEP32 EP、SM120、DSpark n5、TP/PP/PCP/DCP=1。满足彩样条件且每请求有一个固定行时，≤16/19/22 请求分别投票至多 40/48/64 行。不会增加代价模型给出的预算。 |
| DSpark trailing context KV | `fc77da7b30` C、`4d059212de` → vLLM `e743a867f7`；v0.35.0 已有 stacked WKV 和 tail allocation。只在同窗且不供前缀缓存和 P 端传输复用的 draft groups 裁剪；保留所有短验证行，并为长段保留窗口和 allocator 的拒绝余量。 |
| TopK bounds 与映射复用 | `1f6221974f` 经 `524ef30e09` 校验逻辑行列并紧凑输出。跨层复用来自 `fc77da7b30` A，见 `18aa9e63ab`。SM120 Decode 同一 Indexer producer、压缩 KV source、页宽和 token map 共用本步映射，每组独立套用 SWA 有效行掩码。 |
| SWA sibling metadata | `e1725ba340` / #64253 → vLLM `1b4196e47d`；SM120 FlashInfer target 的同规格 causal decode groups 共用一次 sibling 填充，各自读物理 block table 和 slot mapping。排除 draft、prefill、capture build 与 CP。 |
| Mixed resumed replay graph | `fc77da7b30` D → vLLM `7438519ba3`；复用 dedicated replay manager，给混有 resumed prefill 和 Decode 的 eager 批次选图。TP/PP/PCP/DCP=1、FULL_DECODE_ONLY，关闭 ubatching；所有 DP rank 必须持有相同已捕获 bucket，缺图时保留 eager trim。 |
| NVFP4 主 KV | `ea47d6336b`、`10f4c49bea`、`2583aa484b`；vLLM `a2d727d3ba` 对接 FlashInfer mixed Cake，SWA MXFP8 与 compressed NVFP4 分开寻址。T32/T40 CUDA specialization 源于 `342ac1664c`。SWA 与压缩 KV 的 packed 索引在一次 kernel launch 中换算。 |
| MXFP4 Indexer KV | `288d35fc47`、`608f23824f`、`601cd724bd`、`cfbb5c26a6`、`33d1b4cac2`；vLLM `588d316a08` 对接 pinned DeepGEMM 的 SM120 packed MXFP4 与 64-token kernel pages。 |
| SM120 candidate Indexer | `fc77da7b30` B、`ee63f2714c`、`b2c314a29a`、`b8b9a1c08f`、`564f36050b` → vLLM `fb1a3a010f`。FlashInfer 原生 FP8/MXFP4 scoring 加有界 cutoff repair。TP1 非 padding 的单 token 行才能进原生路径，包括满足契约的 DSpark 展平行；其他形状用原评分器。vLLM fallback 限制 candidate 评分和掩码的遍历范围。 |
| Mooncake 混合页 | `115c41c29e` → vLLM `9384168be4`：保留 64/128 混合原生页与现有 wire 格式。若某组需要物理拆页，要验证或升级双端协议。 |
| Mooncake 热 APC 与占位清理 | `ed8c063d3c` → vLLM `7e873e0578`。可恢复全部 replay groups 时，D 端把本地命中上限压到 N−2，以触发 N−1 远端前缀的 SWA 导入。`17ad943029` → vLLM `2b8bb9451d`。P 端可为 D-first 无主占位设置独立 TTL；P 认领后恢复原生命周期。 |
| MoE 与终端 prompt tail | vLLM `155e0aa42b`、IAAS `4688457f04`，取代 `8342483176` 等旧 Magic/R35/native0 实现。IAAS wheel 提供 SM120a interleaved AOT，直接接 EP NCCL group；主模型支持 Flash EP32 Decode 和符合 `3e0142fd06` 语义的终端单 token tail，图容量至多 256 个 padded token。DSpark 使用独立的 top-3 AOT 二进制，支持 128 专家、零冗余专家、至多 96 个 padded token 的完整图。普通 Prefill、eager 和超出准入条件的批次沿用原 MoE。 |
| Mooncake Prefill EOS | vLLM `9111f85a27`；Prefill 生成 EOS 后，仍发布 Decode 所需的 KV。 |
| 启动修复 | `c384b1b2ea` → vLLM `acb07ceef7`，TCPStore 使用分布式 timeout。`b8e3566cb5` → vLLM `2ba83231e7`，在 profile 阶段预热 EPLB 实际使用的 P2P communicator。 |
| Humming projections 与 mHC | `aa8a311c6e`、`38561a0680`、`e40eb4aaed`、`1b51a9fe37` 和五个 projection schedules 归 Humming，vLLM 部分见 `67f0e0ff54`。`eb8dce16ea` 的 T32/T40 mHC 调优归 DeepGEMM，vLLM 部分见 `cf6b7d0af4`，负责选择算子、预热、处理六个输出及回退。 |

## 算子版本

在 IAAS `7008dbd` 的 `operator-patches/sources.json` 查看固定版本和补丁。
先执行 `python3 scripts/materialize_tk300_operators.py` 准备本地源码；
有 checkout 时可执行 `python3 scripts/materialize_tk300_operators.py --verify`
校验提交或已应用的补丁。构建前按各上游项目要求初始化其构建 submodule。

| 仓库 | 固定上游 | 移植提交 |
| --- | --- | --- |
| Humming | `v0.1.21.post1` / `4d4bbbf72f` | `981e9df` 支持 WO-B 直写布局；`025edfb` grouped WO-A 和五组 schedules：WQ-B、WO-B、QKV-A、Indexer WQ-B、WO-A，分别对应 `74f3dbb120`、`f61d778267`、`10cb3603e0`、`271a91dd7d`、`90beae07e0`。 |
| DeepGEMM | vLLM CMake pin `44cba7d280` | `ef57b29`：HC4/H5120 T32/T40 使用 tiled post 和 split-64 prenorm，沿用基线的 SM120 Indexer kernel。IAAS `2d86218` 固定此补丁。可使用 patched package 或将 `DEEPGEMM_SRC_DIR` 指向此 checkout 构建 vLLM。 |
| FlashInfer | `v0.7.6.post1` / `f0f9df2bc4` | `27ed886` mixed Cake H64/D512、T32/T40；`b2624e4` FP8/MXFP4 candidate scorer 与有界修复。`5318d13` 包含 CUDA 13+ 分派及 CUDA 13.2 的 FP4 scale 修复。 |
| IAAS | `a049fcb77a` | `4688457f04` 打包目标模型的 interleaved AOT，`33645e2` 加入 DSpark AOT，`61305fd` 支持给这两份二进制单独指定 CUDA toolkit。`7008dbd` 加入 peer BF16 LM head AOT。 |

Humming、DeepGEMM 和 FlashInfer 的运行时分别来自固定的算子版本。IAAS wheel
可打包主模型、DSpark 与 peer LM head 三份 AOT。已验证的 wheel 用 CUDA 13.0
编译主模型与 DSpark，用 CUDA 13.2 编译 peer LM head，运行时使用 NCCL 2.31.2。

## 开关与兼容边界

| 开关 | 作用 |
| --- | --- |
| `VLLM_TK300_IAAS_MEGA_MOE=1` | 允许满足 wheel 能力、EP32 拓扑和图准入的主模型及 DSpark 批次走 IAAS。IAAS 图直接用 EP 的 NCCL 进程组；`--all2all-backend` 可省略，显式配置时仍用于常规 MoE 路径。同步和异步 EPLB 均可启用。 |
| `VLLM_TK300_HUMMING_PROJECTIONS=1` | 启用 patched Humming 的 MXFP8 projections；非目标布局和 shape 使用原 backend。 |
| `VLLM_DSV41_WOA_MX=mxfp4` | 只在 Prefill 池选择 grouped WO-A：加载时将 checkpoint MXFP8 权重转为 MXFP4，运行时对 BF16 输入做 group-32 MXFP4 量化。需要提供 `GroupedProjection.prepare_mxfp4` 的 Humming 源码版本；原 Decode wheel 不含该入口。 |
| `VLLM_ENABLE_DSV41_SM120_WO_A_INTERLEAVED=1` | 与上述 MXFP4 选项同开时，SM120 的八组 WO-A 直接写出 WO-B 所需的 token-major 布局，包括不满整块的尾段。两项均不需要在 Decode 池设置。 |
| `VLLM_TK300_MHC_TUNING=1` | 启用 HC4/H5120 的 T32/T40 专用路径，缺相应能力走原 mHC。 |
| `FLASHINFER_TK300_CAKE_TUNING=1` | 允许 FlashInfer 选择 Cake T32/T40 专用 kernel；混合 NVFP4 本身不依赖此开关。 |
| `VLLM_TK300_FLASHINFER_CANDIDATE=1` | 启用满足 ABI 和形状要求的原生 candidate scorer。 |
| `VLLM_TK300_DP_VERIFY_TUNING=1` | 启用 40/48/64 行投票上限；DP 后回填使用目标版上游逻辑。 |
| `VLLM_DSV41_MIXED_REPLAY_GRAPH=1` | 允许 eligible eager mixed 批次运行独立 replay 图。 |
| `VLLM_MOONCAKE_ORPHAN_TRANSFER_TIMEOUT=60` | P 端 D-first 无主占位回收。默认 0，沿用目标版行为。 |

## 台账复核与兼容性

- v0.35.0 已含 #62796、#65041、#63063、#64109 及常规 SWA
  bounded replay。已有路径直接复用。当前 EngineCore 在内部 DP 初始化时
  同步设置 `data_parallel_index` 与 `data_parallel_rank`，未另改
  `8dc9773f65` 的 bootstrap owner 选择。
- IAAS 实现已有 BF16 combine、分组 peer pull、interleaved W13/W2、
  并行 reduction 和 dispatch overlap prefetch，可承接
  `dec9c1f44e`、`b501fba79d`、`c6e885201c`、`5509a232be`、
  `5d6381c57d` 的功能。具体 tile、CTA 策略和性能需用当前 wheel 对照。
  `bae435618e` 修的是 DeepEP V2 packed offset ABI；本分支 IAAS
  MoE 不走这个接口。 `70c974fb26` 只加迁移完成日志和同步。
- PP、PCP8、encoder-only、NIXL Push、EIC 和独立 Prefill scorer
  实验按原范围排除。专用 Router epoch、step fence、terminal receipt
  协议未引入；现版的失败合并与等待所有 peer 的逻辑仍在。如当前部署依赖
  私有协议，先用线上配置或回归确认缺的契约再追加。

上线前先记录 P/D 镜像、Router 发起顺序、实际各组页描述符与 draft context；
确认生产 P 与新 D 的布局、协议和跨版本兼容。依次验 FP8 对照、单开两种
FP4、双开 FP4。覆盖 block-aligned 热 APC、相邻可传区、缺 replay group、
取消、超时和 D-first claim。无 `nvcc` 镜像验 IAAS EP32 eager/graph、
终端 tail、空 rank、偏斜、同步与异步 EPLB 重排和 stock fallback；再分别打开候选、
projection、mHC、Cake、验证预算与 mixed replay，对照 T32/T40、非目标桶和
同并发 8K/64K 的 TTFT、TPOT、接受率及图命中。

## 可选 BF16 peer LM head

vLLM 适配见 `7f5d8f9542`。
在静态 TP1、PP1、CP1 的 TK300 Decode 上设置 `VLLM_TK300_PEER_LM_HEAD=1`，
每个 PCIe switch 下的四张卡可以分担 BF16 词表投影。需要包含
`tk300_aot/peer_lm_head.so` 和 `peer_lm_head.json` 的 IAAS wheel
（IAAS `7008dbd` 起）。主模型使用同一 DP 步的行数上界。共享相同 BF16
权重的 DeepSeek V4.1 DSpark 在 FULL 图内可以复用该投影。保留 NCCL P2P，
并按部署拓扑建立四卡 NCCL 小组。

## TK300 性能对照

使用双 DEP8 Prefill、EP32 Decode、NCCL P2P 和异步 EPLB，保持请求集、
客户端、并发和 token 上限一致。新版 Decode 每 rank 的序列上限为 8。
以下是客户端正式窗口的平均 TPOT 和输出吞吐。

| LongBench | 旧版 TPOT | 新版 TPOT | 旧版 / 新版输出 tok/s |
| --- | ---: | ---: | ---: |
| 8K C372 | 9.607 ms | 7.757 ms | 36,520 / 30,380 |
| 64K C360 | 8.735 ms | 8.275 / 8.228 ms | 31,272 / 30,891、30,755 |

8K 来自打包后的最终镜像。64K 两轮使用相同配置和同一组 AOT 二进制的候选
镜像，最终镜像通过了 64K 路由短请求。正式压测均无错误或抢占，客户端和服务端
token 计数一致，压测结束后请求排空。8K 的平均 TTFT 从 0.411 s 升到 3.210 s。

最终 8K 的 T40 采样命中主模型 40 层与 DSpark 3 层 IAAS MegaMoE、
38 层 Cake 特化和每步两次 peer BF16 投影。
