# XC3 Rendering Fixes / XC3 渲染修复记录

> Scope / 范围：Xenoblade Chronicles 3 – Switch 2 Edition on Longshot (local build, Windows, NVIDIA RTX 4070 Laptop GPU, driver 621.40).
> Last updated / 最后更新：2026-12-20.

This page records the rendering problems found and fixed while bringing up XC3, with the evidence chain for each so future
debugging starts from known facts. / 本页记录 XC3 适配过程中已定位并修复的渲染问题，每个问题保留证据链，后续排查可直接从这些已知事实出发。

Status at a glance / 状态一览：

| # | Problem 问题 | Status 状态 | Main fix 主要修复 |
|---|---|---|---|
| 1 | Terrain black blocks 地形黑块 | Fixed 已修复 | `RX_VK_EQ_BIAS=0` (bat / env) |
| 2 | Deferred-lighting class mask read as depth float 材质分层 mask 误读为深度 | Fixed 已修复 | stencil-plane sampler mode 采样模式 |
| 3 | 8-pixel vertical stripes 8 像素周期竖纹 | Fixed 已修复 | composite-format STENCIL view 组合格式视图 |
| 4 | Dark scenes / light-list black blocks 变黑与 light-list 黑块 | Fixed 已修复 | NVN color logic op 实现 |
| 5 | Blurry image / sharpness not applied 画面模糊、锐度无效 | Fixed 已修复 | RGBA8 sharpen + DLSS/TAAU upscale |
| 6 | ASTC all-zero blocks classified opaque ASTC 全零块误判不透明 | Fixed (conservative) 已修复（保守） | `astc_opaque.h` |
| 7 | D/S image / GOB order inconsistencies 深度模板图与 GOB 顺序不一致 | Fixed 已修复 | `vk_texture.cpp` |

---

## 1. Terrain black blocks / 地形黑块

**English.** In snowy/rocky areas, irregular dark patches appeared on the ground (top-left or right-middle of the
screen), matching the zero texels of the terrain overlay texture. The problem was **not** in the texture upload or
GOB layout: the guest raw bytes decode to exactly the same pixels as the Vulkan image.

**中文.** 在雪山/岩地场景中，地面会出现不规则黑块（画面左上或右侧中部），位置正好对应地形覆盖层贴图的全零纹素。
问题**不在**纹理上传或 GOB 布局：guest 原始字节解码后与 Vulkan 图像逐像素完全一致。

### Root cause / 根因

**English.** The local launch script set `RX_VK_EQ_BIAS=2`. On NVIDIA the driver policy default is
`equal_depth_bias = 0` (`gpu/vk/device_policy.h: equal_depth_bias()`, only older/other Intel Windows drivers need a
margin). A positive value makes `dynamic_state()` in `gpu/vk/vk_draw.cpp` rewrite a requested **EQUAL** depth test
into **LESS_OR_EQUAL** plus a negative bias. XC3 draws terrain in three stages per chunk:

1. `6b6e9fd5b637a2d3` – depth-only Z-prepass (`n0`, `dt1 dw1 dop1 st0`). Its fragment shader samples a 512² mask
   texture (e.g. `#2420`, `#2421`, `#2406`) and does
   `if (t0.r > c4[0][0]) return; else OpDemoteToHelperInvocation;`
   so fragments outside the mask write **no depth**.
2. `87d9c00b478846d4` – ground G-buffer colour pass (`dt1 dw0 st1`, dense 256² albedo `#2422` + 512² normal `#1120`).
3. `607a237a829c9572` – terrain overlay (`dt1 dw0 st1`, 256² albedo `#2424`/`#2425`, which is zero outside the
   organic island shape) followed by `7e36098a8df6c49e` (`dt1 dw1`, same albedo + 512² mask `#2420`/`#2421`, with
   its own `Demote if !(sample(t1).r > c4[0][9])`).

The colour passes rely on **EQUAL** against the depth written by the Z-prepass: where the prepass discarded, depth
stays at the clear value (1.0), and only EQUAL rejects the fragment. With `RX_VK_EQ_BIAS=2` the comparison became
`LESS_OR_EQUAL`, so the unmasked `607a` overlay passed depth testing outside the mask and wrote albedo = 0 (black)
over the terrain. (The same mechanism is documented for issue #1413 in `device_policy.h`: Z-prepass alpha cutouts
rendered as opaque rectangles on Battlemage / Lunar Lake.)

**中文.** 本地启动脚本里遗留了 `RX_VK_EQ_BIAS=2`。在 NVIDIA 上驱动策略默认 `equal_depth_bias = 0`
（`gpu/vk/device_policy.h: equal_depth_bias()`，只有部分较早/其他 Intel Windows 驱动需要 margin）。正值会让
`gpu/vk/vk_draw.cpp` 的 `dynamic_state()` 把游戏请求的 **EQUAL** 深度比较改写成 **LESS_OR_EQUAL + 负 bias**。
XC3 每个地形 chunk 分三段绘制：

1. `6b6e9fd5b637a2d3` —— 仅深度的 Z-prepass（`n0`，`dt1 dw1 dop1 st0`）。FS 采样 512² mask 纹理（如 `#2420`、
   `#2421`、`#2406`），执行 `if (t0.r > c4[0][0]) return; else OpDemoteToHelperInvocation;`，mask 外**不写深度**。
2. `87d9c00b478846d4` —— 地面 G-buffer 颜色 pass（`dt1 dw0 st1`，256² 密实 albedo `#2422` + 512² 法线 `#1120`）。
3. `607a237a829c9572` —— 地形覆盖层（`dt1 dw0 st1`，256² albedo `#2424`/`#2425`，在有机“岛”形之外为全零），
   后面跟随 `7e36098a8df6c49e`（`dt1 dw1`，同一 albedo + 512² mask `#2420`/`#2421`，自带
   `Demote if !(sample(t1).r > c4[0][9])`）。

颜色 pass 依赖 **EQUAL** 命中 Z-prepass 写下的深度：预通道丢弃处深度保持 clear 值（1.0），只有 EQUAL 会拒绝片段。
`RX_VK_EQ_BIAS=2` 把比较改为 `LESS_OR_EQUAL` 后，不带 mask 的 `607a` 覆盖层在 mask 外也通过深度测试，把
albedo = 0（黑色）写进地面。（`device_policy.h` 中 issue #1413 的注释记录的是同一机制：Z-prepass alpha cutout
被放过后画成不透明矩形。）

### Evidence / 证据

**English.**

- Program/draw order in the captured frame (`dump_2560`, frame 2560): seq 299 `6b6e…` Z-prepass (512² mask) →
  seq 489 `87d9…` → `607a…` → `7e36…`. `6b6e` and `607a` use the same index buffer for the same chunk; `6b6e`'s
  mask (`#2420` / `#2421`) is exactly `7e36`'s `t1`.
- `6b6e` fragment SPIR-V: samples only `t0`, compares `.r > c4[0][0]`, demotes when false, writes no colour (`n0`).
- `607a` fragment SPIR-V: `c0 = tex(t0).rgb * in_attr1.rgb` (vertex colour, from va2), `alpha = 0`; `c1.G` constant
  `10/255`; matches the material G = 10/255 measured in the dark areas of earlier captures.
- Texture `#2424` guest bytes decoded with the repository's `texdecode::deswizzle(..., gob_switch1=true)` match the
  Vulkan f32 dump per pixel (max diff ≤ 4); L0 is 63.4 % all-zero BC1 blocks in an organic island layout;
  `texstate` reports `uploaded 1 gpu_written 0 dirty since upload 0: 0 ranges`.
- The dark regions in the DLSS output (`1353_XC3_DLSS_output_c2af…f32`) are uniform ambient-only dark blue-grey at
  the user-annotated rectangles.
- `7e36` is natively `dw1` with `LESS_OR_EQUAL` (the `!d.dw` condition excludes it from the EQ_BIAS rewrite) and has
  its own mask demote, so it was unaffected.

**中文.**

- 抓帧 `dump_2560`（帧 2560）程序/绘制顺序：seq 299 `6b6e…` Z-prepass（512² mask）→ seq 489 `87d9…` → `607a…`
  → `7e36…`。`6b6e` 与 `607a` 对同一 chunk 使用同一 index buffer；`6b6e` 用的 mask（`#2420`/`#2421`）正是
  `7e36` 的 `t1`。
- `6b6e` FS SPIR-V：只采样 `t0`，比较 `.r > c4[0][0]`，不满足则 demote，无颜色输出（`n0`）。
- `607a` FS SPIR-V：`c0 = tex(t0).rgb * in_attr1.rgb`（顶点色，来自 va2），`alpha = 0`；`c1.G` 常量为 `10/255`，
  与此前抓帧暗区实测 material G = 10/255 吻合。
- `#2424` 的 guest 原始字节经仓库 `texdecode::deswizzle(..., gob_switch1=true)` 解码后与 Vulkan f32 dump 逐像素一致
  （max diff ≤ 4）；L0 有 63.4% 全零 BC1 块，呈有机“岛”形；`texstate` 为 `uploaded 1 gpu_written 0 dirty since
  upload 0: 0 ranges`。
- DLSS 输出 `1353_XC3_DLSS_output_c2af…f32` 的暗区是均匀的 ambient-only 深蓝灰，与用户红框标注的黑块位置一致。
- `7e36` 原生即 `dw1` + `LESS_OR_EQUAL`（EQ_BIAS 改写条件要求 `!d.dw`，不作用于它），且自带 mask demote，不受影响。

### Fix / 修复

**English.** In the local launch script `E:\aaabuildtest\start_builder_with_limit.bat`, change
`set RX_VK_EQ_BIAS=2` to `set RX_VK_EQ_BIAS=0`. No C/C++ change and no DLL rebuild are needed; leaving it to the
device policy default (0 on NVIDIA) keeps the game's EQUAL depth test intact. Verified by the user: black blocks
are gone.

**中文.** 将本地启动脚本 `E:\aaabuildtest\start_builder_with_limit.bat` 中的 `set RX_VK_EQ_BIAS=2` 改为
`set RX_VK_EQ_BIAS=0`。无需改 C/C++、无需重编 DLL；直接使用驱动策略默认值（NVIDIA 上为 0）即恢复游戏原生的
EQUAL 深度测试。用户已验证：黑块消失。

> Note / 注意：If regular G-buffer holes ever reappear on a GPU that needs the margin, do not blindly set a global
> bias — prefer a targeted fix (e.g. only for Intel Windows drivers, or `position_invariant`). / 若在确实需要 margin 的
> GPU 上重新出现规则 G-buffer 孔洞，不要盲目设置全局 bias，优先考虑定向修复（仅 Intel Windows 驱动，或
> `position_invariant`）。

---

## 2. Deferred-lighting class mask read as depth float / 材质分层 mask 误读为深度

**English.** XC3's deferred lighting stores a material/lighting class mask in the **stencil plane** of a D/S target
and reads it back in shaders via `floatBitsToInt(x) & 8/24`. NVN's `nvnTextureBuilderSetDepthStencilMode` /
`nvnTextureViewSetDepthStencilMode` select stencil-plane sampling, but the host used to log and drop the mode, and
`texture_view()` forced the DEPTH aspect on non-attachment D/S views. Shaders therefore sampled the depth float's
mantissa bits as the class mask, producing diagonal/periodic stripes and wrong lighting layers.

Fix: store `depth_stencil_mode` in `nvn_tex_builder` / `nvn_tex` and `ds_mode` / `set_depth_stencil` in `nvn_view`
(`gpu/render/rx_nvn.h`, `host/nvn_native.c`); report stencil-mode D/S formats as integer samplers in
`gpu/vk/vk_shader.cpp`; in `gpu/vk/vk_texture.cpp::texture_view()` use the stencil aspect/format for stencil-mode
samples; keep the DLSS depth input on its own depth-mode copy in `gpu/vk/vk_draw.cpp`.

**中文.** XC3 的 deferred lighting 把材质/光照 class mask 存在 D/S 目标的 **stencil 平面**，shader 再通过
`floatBitsToInt(x) & 8/24` 读回。NVN 通过 `nvnTextureBuilderSetDepthStencilMode` /
`nvnTextureViewSetDepthStencilMode` 指定 stencil-plane 采样，但 host 之前只记录日志不保存，且 `texture_view()`
对所有非附件 D/S view 强制 DEPTH aspect。shader 因而把深度 float 的尾数位当成 class mask，产生周期/斜向条纹并
选错光照层。

修复：在 `nvn_tex_builder`/`nvn_tex` 保存 `depth_stencil_mode`、在 `nvn_view` 保存 `ds_mode`/`set_depth_stencil`
（`gpu/render/rx_nvn.h`、`host/nvn_native.c`）；`gpu/vk/vk_shader.cpp` 对 stencil-mode D/S 按整数采样器处理；
`gpu/vk/vk_texture.cpp::texture_view()` 对 stencil-mode 采样使用 stencil aspect/格式；`gpu/vk/vk_draw.cpp`
的 DLSS 深度输入单独复制为 depth-mode，避免同一纹理被建 stencil view。

## 3. 8-pixel vertical stripes / 8 像素周期竖纹

**English.** After enabling stencil-plane sampling, the image showed bright columns every 8 pixels (`x % 8 == 3`).
On NVIDIA (driver 621.xx) a `VK_FORMAT_S8_UINT` view with STENCIL aspect on a `D32S8` image does not sample the
stencil plane correctly (an offscreen probe even produced `VK_ERROR_DEVICE_LOST`). The fix is
`stencil_plane_view_format()` in `gpu/vk/vk_texture.cpp`: composite depth-stencil formats (`D32S8`/`D24S8`) keep
their own composite format for the stencil-aspect view (with an integer shader sampler, the driver reads the stencil
plane), while pure depth formats return undefined. The D/S image is created with
`VK_IMAGE_CREATE_MUTABLE_FORMAT_BIT`.

**中文.** 启用 stencil-plane 采样后画面出现每 8 像素一列的亮竖纹（`x % 8 == 3`）。在 NVIDIA（621.xx 驱动）上，
对 `D32S8` 图像用 `VK_FORMAT_S8_UINT` + STENCIL aspect 的 view 无法正确采样 stencil 平面（离屏探针甚至触发
`VK_ERROR_DEVICE_LOST`）。修复是在 `gpu/vk/vk_texture.cpp` 新增 `stencil_plane_view_format()`：组合深度模板格式
（`D32S8`/`D24S8`）的 stencil-aspect view 保持组合格式本身（整数采样器下驱动读取 stencil 平面），纯深度格式返回
未定义；同时在创建带 stencil 的深度图时设置 `VK_IMAGE_CREATE_MUTABLE_FORMAT_BIT`。另外，depth/stencil aspect 的
view 不再附加 `VkImageViewUsageCreateInfo`（`make_view()`），保持继承图像自身 usage。

## 4. Dark scenes and light-list black blocks / 变黑与 light-list 黑块

**English.** XC3's light-list/registration passes write a 32-bit light bitmask (`R32_UINT`) and a slot index
(`R32G32_UINT`) while NVN's color state has a logic op enabled (e.g. OR) and blending enabled. Longshot ignored
`s.color.logic_op`, so Vulkan never enabled `logicOpEnable`; on integer attachments the bitmask was overwritten by
the last draw instead of OR-accumulated, losing lighting slots and producing black blocks when multiple lights or
tiles were active.

Fix: `logic_op_active()` / `logic_op_enabled()` / `configure_logic_op()` in `gpu/vk/draw_key.h` enable Vulkan logic
op only when active (op != 0/CLEAR and op != COPY) and disable all attachment blending (Vulkan cannot combine logic
op with blending). The active value is part of the pipeline key (`pipeline_key`, `KeyInputs::logic_op`), the fast
pipeline cache (`gpu/vk/pipe_fast.h`), and the dynamic state (`vk_draw.cpp`); tests cover logic OR/SET/COPY/CLEAR
and device support (`tests/test_logic_op.py`, `test_pipeline_key_values.py`, `test_vk_pipe_fast.py`,
`test_same_draw.py`).

**中文.** XC3 的 light-list/registration pass 写入 32 位光源掩码（`R32_UINT`）和 slot 索引（`R32G32_UINT`），同时
NVN 颜色状态启用了 logic op（如 OR）和 blend。Longshot 之前忽略 `s.color.logic_op`，Vulkan 从未启用
`logicOpEnable`；整数附件上的掩码被最后一次 draw 覆盖而非按位 OR 累积，多光源/tile 场景丢光照形成黑块。

修复：在 `gpu/vk/draw_key.h` 新增 `logic_op_active()` / `logic_op_enabled()` / `configure_logic_op()`，仅在
logic op 活跃（非 0/CLEAR、非 COPY）时启用 Vulkan logic op，并关闭所有附件 blend（Vulkan 不允许 logic op 与 blend
同用）。活跃值纳入 pipeline key（`pipeline_key`、`KeyInputs::logic_op`）、快速 pipeline 缓存
（`gpu/vk/pipe_fast.h`）与动态状态（`vk_draw.cpp`）；测试覆盖 OR/SET/COPY/CLEAR 及设备不支持情况
（`tests/test_logic_op.py`、`test_pipeline_key_values.py`、`test_vk_pipe_fast.py`、`test_same_draw.py`）。

## 5. NVN2 DLSS / TAAU upscale and RGBA8 sharpness / DLSS 上采样与 RGBA8 锐度

**English.** XC3 renders the 3D scene at a lower resolution with stochastic lighting noise intended to be resolved
by NVN2 DLSS, then upscales to 4K and applies Sharpness. The host's DLSS placeholders were no-ops and
`GetOptimalSettings` reported the wrong range, so the game never called `EvaluateDlss`; Longshot's old path just
blitted the noisy image, causing the blurry/hatching look. Added: `gpu/vk/shaders/xc3_dlss_upscale.comp` (9-tap
input, tone map, Catmull-Rom history, YCoCg clip, weighted history blend) wired through a new
`nvnCommandBufferEvaluateDlss` replay op (`gpu/render/rx_nvn.h`, `gpu/vk/vk_replay.cpp`, `gpu/vk/vk_draw.cpp`), and
the DLSS host API in `host/nvn_native.c` (58 functions, NGX-compatible `GetOptimalSettings`). The old
`f1c6d3670584432a` blit is bypassed when a DLSS evaluation is active. Sharpness: the game's upscale output `#1` is
`RGBA8_UNORM`, which `temporal_sharpen_pair()` rejected; added the `SHARPEN_RGBA8` variant of `sharpen.comp`,
the `sharpen_rgba8_comp` recipe and RGBA8 support in `gpu/vk/vk_sharpen.cpp` / `vk_temporal.cpp`.
`LONGSHOT_XC3_DLSS_WEIGHT` (default 12, local bat 64) tunes the TAAU history weight.

**中文.** XC3 以较低分辨率渲染 3D 场景并带随机光照噪声，预期由 NVN2 DLSS 时间重建消除，然后上采样至 4K 并应用
Sharpness。之前 host 的 DLSS 占位实现是 no-op 且 `GetOptimalSettings` 返回的尺寸范围错误，游戏从不调用
`EvaluateDlss`；Longshot 旧路径只是把噪声画面直接放大，画面因此模糊/起斜纹。修复：新增
`gpu/vk/shaders/xc3_dlss_upscale.comp`（9 tap 输入、tone map、Catmull-Rom 历史重投影、YCoCg 裁剪、按权重混合
历史），通过新 replay op `nvnCommandBufferEvaluateDlss`（`gpu/render/rx_nvn.h`、`gpu/vk/vk_replay.cpp`、
`gpu/vk/vk_draw.cpp`）接入；`host/nvn_native.c` 按 NGX 语义实现 DLSS 主机 API（58 个函数、兼容的
`GetOptimalSettings`）。DLSS 评估活跃时自动停用旧的 `f1c6d3670584432a` blit。锐度：游戏上采样输出 `#1` 是
`RGBA8_UNORM`，但 `temporal_sharpen_pair()` 不接受该格式；新增 `sharpen.comp` 的 `SHARPEN_RGBA8` 分支、
`sharpen_rgba8_comp` recipe，并在 `gpu/vk/vk_sharpen.cpp` / `vk_temporal.cpp` 支持 RGBA8。
`LONGSHOT_XC3_DLSS_WEIGHT`（默认 12，本地 bat 为 64）调节 TAAU 历史权重。

## 6. ASTC all-zero blocks / ASTC 全零块

**English.** `gpu/vk/astc_opaque.h::blocks_kinds()` treated all-zero blocks as skippable, letting textures with
zero blocks be classified as fully opaque and sent down the BC1 path (where an all-zero BC1 block decodes as opaque
black). All-zero blocks now clear `kAstcOpaque` (keep `kAstcGray`) and the kinds-file version was bumped to 2
(`gpu/vk/astc_kinds_file.h`). This was a conservative correctness fix; it did not change the terrain black blocks of
section 1 (those materials are native NVN `0x42` BC1, not ASTC).

**中文.** `gpu/vk/astc_opaque.h::blocks_kinds()` 之前把全零块直接跳过，使含全零块的 ASTC 纹理可能被整体判为不透明
而走 BC1 路径（全零 BC1 块解码为不透明黑）。现在全零块会清除 `kAstcOpaque`（保留 `kAstcGray`），并将 kinds
文件版本升到 2（`gpu/vk/astc_kinds_file.h`）。这是保守的正确性修复，并非第 1 节地形黑块的根因（那些材质是原生
NVN `0x42` BC1，不是 ASTC）。

## 7. Texture GOB order consistency / 纹理 GOB 顺序一致性

**English.** XC3 uses Switch 1 (Tegra X1) GOB swizzle order (`gob_switch1 = true`), matching the reference
implementation's `xc3_boot.cpp`. The GPU write-back / `RX_VK_UNSWIZZLE_CHECK` paths in `gpu/vk/vk_texture.cpp`
called `texdecode::swizzle/deswizzle` without the explicit order flag (defaulting to the Switch 2 native order);
they now pass `true` explicitly, consistent with the regular CPU upload path. Covered by
`tests/test_texture_gob_order.py`.

**中文.** XC3 使用 Switch 1（Tegra X1）GOB swizzle 顺序（`gob_switch1 = true`），与参考工程 `xc3_boot.cpp` 一致。
`gpu/vk/vk_texture.cpp` 中 GPU write-back / `RX_VK_UNSWIZZLE_CHECK` 路径之前调用
`texdecode::swizzle/deswizzle` 时未显式传入顺序参数（默认取 Switch 2 native），现统一显式传 `true`，与普通 CPU
上传路径一致。对应测试：`tests/test_texture_gob_order.py`。

---

## Diagnostic notes / 诊断备忘

- Single-frame capture: set `RX_VK_DUMP_KEY=1`, `RX_VK_DUMP_DIR=…`, then press **F9** once in the scene. `dump-st`
  prints per-program state; `RX_VK_DUMP_PROGS`, `RX_VK_DUMP_SAMPLED`, `RX_VK_DUMP_RAW`, `RX_VK_LOG_PARTIAL`,
  `RX_VK_LOG_IMG` and `RX_VK_DUMP_ARGS` control what is logged/dumped. / 单帧抓取：设置 `RX_VK_DUMP_KEY=1`、
  `RX_VK_DUMP_DIR=…`，在目标画面按一次 **F9**。`dump-st` 打印每个程序状态；上述环境变量控制日志与导出内容。
- `vk: dump NNN guest …` writes the guest raw bytes of a sampled texture and compares them with the Vulkan image;
  `vk: texstate #…` reports upload generation, `gpu_written`, and whether guest memory was written since upload. /
  `vk: dump NNN guest …` 导出采样纹理的 guest 原始字节并与 Vulkan 图像对照；`vk: texstate #…` 报告上传代次、
  `gpu_written` 以及上传后 guest 内存是否被改写。
- When a texture looks wrong, prefer numeric statistics of the `.f32` dumps and guest bytes over visual previews. /
  纹理可疑时，优先使用 `.f32` dump 与 guest 字节的数值统计判断，不要依赖图片预览观感。
