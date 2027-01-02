# XC3 Rendering Fixes / XC3 渲染修复记录

> Scope / 范围：Xenoblade Chronicles 3 – Switch 2 Edition on Longshot (local build, Windows, NVIDIA RTX 4070 Laptop GPU, driver 621.40).
> Last updated / 最后更新：2027-01-01.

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
| 8 | Main-menu / sky blocks 主菜单天空方块 | Fixed 已修复 | BC1 single-level decode tile height (`decode_tile_h` / `bc1_seam_score`) |
| 9 | Fixed Render resolution ignored, 3D black after switching 固定渲染分辨率被放大 / 切换黑屏 | Fixed 已修复 | `host/nvn_native.c::xc3_render_resolution_tick` relative to `output_res` |
| 10 | Title logo / cutscene black flashes 标题 logo 与实机过场闪黑 | Fixed 已修复 | Window-pass blit + present-time composite (`xc3_window_composite` / `xc3_present_composite`) |
| 11 | Low FPS in 2K scene 2K 场景低帧率 | Fixed & verified 已修复并验证 | Opaque self-sampling hardware feedback loop (`RX_VK_FEEDBACK_INPLACE`, default on) |
| 12 | Blue fog / particle layer alternating flashes 蓝雾/粒子层奇偶闪 | Fixed & verified 已修复并验证 | XFB slot deadlock fix + GS `InvocationInfo` topology rewrite (`spirv_xfb.h`) |
| 13 | Debug counter shows `Resolution: not in gameplay` 调试计数不显示分辨率 | Implemented & tested 已实现（测试 PASS） | `route_xc3_dlss` publishes the game's built-in network route (not the optional DLSS engine) |
| 14 | Cutscene movie not drawn / solid green or black 过场视频不显示（纯绿/黑） | Fixed & verified 已修复并验证 | Generic movie draw-once gate read from guest memory (`gfx_storage_wb.h::movie_gate_read`, `stream_copy`) |
| 15 | DLC second movie black after decoder Flush 同解码器第二段视频黑屏 | Fixed & verified 已修复并验证 | `host/nn_video.c::dec_stream_reset` clears stale `slot_pts`/`last_pts`/`shown_slot` on Flush |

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

## 8. Main-menu and sky blocks / 主菜单天空方块

**English.** A set of BC1 single-level textures (`fmt 0x42`) used by the 65-draw sky/cloud passes on 256² and 2048²
images were decoded with the fixed-pack UI tile height (`tileH=2`, set by `host/nvn_layout.c`'s
`is_fixed_pack_ui` for `fmt 0x42/0x4d/0x4e` single-level images). Block-seam energy testing on the dumped raw guest
bytes showed those sky textures actually use `tileH=3` (256²) and `tileH=4` (2048²); decoding them as `tileH=2` produced
the sharp square blocks in the main menu and sky. The DLC UI atlas still needs `tileH=2`, so the host pool layout was
left unchanged. The renderer now stores `Texture::decode_tile_h` (`gpu/vk/vk_texture.h`) and chooses the level-0 decode
tile height per texture with `bc1_seam_score()` in `gpu/vk/vk_texture.cpp` (lowest block-seam energy among candidate
heights, falling back to the reported `tileH` when unsupported). Verified by user: main-menu sky blocks disappeared.

**中文.** 65 个天空/云 pass 采样的一批单级 BC1 纹理（`fmt 0x42`，256² 和 2048²）之前按固定 UI 打包的 `tileH=2`
解码（`host/nvn_layout.c` 的 `is_fixed_pack_ui` 对所有单级 `fmt 0x42/0x4d/0x4e` 强制 `tileH=2`）。对 dump 出的
guest 原始字节做 BC1 block 接缝能量测试后，确认这些天空纹理实际是 256² `tileH=3`、2048² `tileH=4`；按 `tileH=2`
解码就是主菜单/天空的锐利方块。DLC 的 UI 图集仍需 `tileH=2`，因此保持 host pool 布局不变，改为渲染端按纹理
选择解码高度：`gpu/vk/vk_texture.h` 增加 `Texture::decode_tile_h`，`gpu/vk/vk_texture.cpp` 新增
`bc1_seam_score()` 在候选高度中取 block 接缝能量最低者（不支持时回退 host 报告的 `tileH`）。用户已确认：
主菜单天空方块消失。

## 9. Fixed Render resolution ignored / 固定渲染分辨率失效

**English.** There were two linked problems. (a) With the XC3 quality-1 preset the game's `BaseResolution` is 1.5× the
output resolution (3840×2160 at 2560×1440 output), so treating the Render-resolution percentage as a share of
`BaseResolution` made **100% render at 3840×2160** instead of 2560×1440. (b) When switching from a lower percentage,
the object at `Gfx+0x6432` kept a stale 8×8 size cache and the 3D rendered black (Round99). `host/nvn_native.c`'s
`xc3_render_resolution_tick()` now computes `fit = min(out_w/base_w, out_h/base_h)` from the configured `output_res` and
sets `want = percent/100 × fit`: at 2560×1440 output, 100% is 2/3 of the 1.5× base (= 2560×1440), 50% is 1280×720,
with exact small-fraction num/den when needed. It tracks the `v5` / upscaler-mode writes so later game writes do not
overwrite the original values, and keeps the Round99 stale-size refresh. Covered by
`tests/test_xc3_render_resolution_scale.py`. Latest 4K-output run confirms the state line
`XC3 res state: 100% ... dims 3840x2160 base 3840x2160`.

**中文.** 这里有两个相连的问题：①XC3 quality-1 预设下游戏自己的 `BaseResolution` 是输出分辨率的 1.5 倍
（2560×1440 输出时是 3840×2160），之前把 Render resolution 的百分比套在 `BaseResolution` 上，导致 **100% 内部
渲染成 3840×2160** 而非 2560×1440；②从较低百分比切回时 `Gfx+0x6432` 对象残留 8×8 尺寸缓存，3D 直接全黑
（Round99）。修复在 `host/nvn_native.c` 的 `xc3_render_resolution_tick()`：按配置的 `output_res` 计算
`fit = min(out_w/base_w, out_h/base_h)`，令 `want = percent/100 × fit`——2560×1440 输出下 100% 为 1.5× base 的
2/3（即 2560×1440），50% 为 1280×720；需要精确小分数时写入 num/den。同时跟踪 `v5` 与 upscaler mode 的写入，
避免游戏后续覆盖原始值，并保留 Round99 的旧尺寸刷新修复。测试：`tests/test_xc3_render_resolution_scale.py`。
最新 4K 输出运行日志确认 `XC3 res state: 100% ... dims 3840x2160 base 3840x2160`。

## 10. Title logo and cutscene black flashes / 标题 logo 与实机过场闪黑

**English.** With the 2560×1440 fixed render resolution, XC3's 3D scene goes to `574154ff`/`#778` and the custom DLSS
evaluation writes `#779` (both 2560×1440), while the presented window texture `#2`/`#1` is 3840×2160 and is cleared to
black first. The game itself never submitted a pass that composites the DLSS output onto the window; on frames with a
UI window draw the window pass only wrote UI over the clear, and on clear-only frames (title logo `dump_929`, real-time
cutscene `dump_5926`) there was no window draw at all.

Two fixes:
- Round115b: `gpu/vk/vk_replay.cpp::do_present` registers the presented window texture
  (`xc3_note_present_texture`); `gpu/vk/vk_draw.cpp::draw()` blits the DLSS output onto the window before the first
  draw of a window-target pass when source and destination sizes differ (native 4K same-size is skipped), logging
  `vk: XC3 DLSS output to window: ...`.
- Round116: clear-only frames had no window draw, so a present-time fallback was added:
  `xc3_present_composite_needed()` / `xc3_present_composite()` blit the recent DLSS output into the presented RGBA8
  window texture in `do_present` before `texture_frame()`, guarded against double-compositing (`blit_frame` /
  `draw_frame`), native same-size, non-window / non-recent textures, and **smaller targets** (`dst_w < src->width ||
  dst_h < src->height`, protecting direct-present movie textures). Log: `vk: XC3 DLSS output at present: ...`.
Covered by `tests/test_xc3_window_composite.py`. Verified by user: title logo and cutscene black flashes gone.

**中文.** 2560×1440 固定渲染分辨率下，XC3 的 3D 场景输出到 `574154ff`/`#778`，自定义 DLSS 输出 `#779`（均 2560×1440），
而 present 的窗口纹理 `#2`/`#1` 是 3840×2160 且先被清成黑；游戏自身没有提交任何把 DLSS 输出合成到窗口的 pass。
有 UI 的帧窗口 pass 只在清屏上画 UI，纯 clear 的帧（标题 logo `dump_929`、实机过场 `dump_5926`）甚至没有任何
窗口 draw。修复分两步：
- Round115b：`gpu/vk/vk_replay.cpp::do_present` 登记 presented 窗口纹理（`xc3_note_present_texture`）；
  `gpu/vk/vk_draw.cpp::draw()` 在窗口目标 pass 首个 draw 前，若 DLSS 输出与窗口尺寸不同则 blit 过去（原生 4K
  同尺寸跳过），日志 `vk: XC3 DLSS output to window: ...`。
- Round116：纯 clear 帧没有窗口 draw，增加 present 阶段兜底：
  `xc3_present_composite_needed()` / `xc3_present_composite()` 在 `do_present` 调 `texture_frame()` 前把最近的
  DLSS 输出 blit 到 presented 的 RGBA8 窗口纹理；通过 `blit_frame`/`draw_frame` 防止重复合成，并跳过原生同尺寸、
  非窗口/非 recent、以及更小的目标（`dst_w < src->width || dst_h < src->height`，避免误覆盖直接 present 的电影纹理）。
  日志：`vk: XC3 DLSS output at present: ...`。测试：`tests/test_xc3_window_composite.py`。用户已确认：标题 logo
  与过场黑闪消失。

## 11. Low FPS in the 2K scene / 2K 场景低帧率

**English.** Gameplay ran at 31–40 fps with `GPU time 31.7 ms`, while an offscreen Vulkan timing probe showed the
custom DLSS compute shader itself costs only **0.451 ms** per frame on the RTX 4070 Laptop. A temporary
`RX_VK_PASS_TIMING=1` run explained the rest: `recordings 31.78 ms = 7.47 ms in spans + 24.32 ms untimed glue`, with
**61 feedback-snapshot batches per frame** (`122 barrier (feedback snapshot) spans/frame`). Four opaque G-buffer programs
(`bfdddc0caceaa503`, `d1bde4d468f52277`, `aab089fbfefab2de`, `f1773cb25d22f3a2`) sample their own colour targets
(#128/#129/#130/#132 at 2560×1440). The round92 fallback forced every self-sample through `FeedbackSnap`: each batch did
`end_pass + 2 full barriers + 4 full-image vkCmdCopyImage` (≈244 copies of 2560×1440 per frame, ~7 GB read/write), which
was the 24 ms glue.

Fix (round117, `gpu/vk/vk_draw.cpp`), aligned with the reference
`D:\xc3-ns2-ref\Aionios-Native\...\nvn_replay.cpp::feedback_prepare`:
- Opaque self-sampling now defaults to the zero-copy hardware feedback loop (`VK_EXT_attachment_feedback_loop_layout`,
  pipeline `COLOR_ATTACHMENT_FEEDBACK_LOOP_BIT_EXT` + image usage bit, already wired in Longshot); only blended
  self-writes or devices/images without the loop take the `FeedbackSnap` copy. `RX_VK_FEEDBACK_INPLACE=0` forces the
  snapshot copy for A/B.
- Added TLS `fb_inplace_mask`; `draw_hazards()` excludes `fb_snapshot_mask() | fb_inplace_mask()` from its sampled-target
  mask, so an in-place self-sampled target is not recorded in `ps.sampled_targets` and doesn't split later draws writing
  the same target into separate passes.
- Tests: `tests/test_feedback_inplace.py` (default zero-copy, `=0` snapshot, blended/no-loop snapshot, hazard mask),
  `tests/test_vk_cmd_fast.py` (new in-place hazard case).

Verified (log 2026-12-30 02:04, DLL 01:56): sustained **60.0 fps**, GPU time **11–14 ms** in gameplay, exactly 16
`vk: feedback in place` lines (4 programs × 4 targets) and **zero** `feedback snapshot bound` / `barrier (feedback
snapshot)` lines. User reported “掉帧基本解决”. The same run used 3840×2160 output and still held 60 fps.

**中文.** 原先进游戏只有 31–40 fps、`GPU time 31.7 ms`，而离屏 Vulkan 探针实测自定义 DLSS compute 自身在 RTX 4070
Laptop 上仅 **0.451 ms**/帧。临时打开 `RX_VK_PASS_TIMING=1` 后拿到分解：`recordings 31.78 ms = spans 7.47 ms +
未计名 glue 24.32 ms`，其中每帧 **61 批 feedback snapshot**（`barrier (feedback snapshot)` 122 span/帧）。4 个不透明
G-buffer 程序（`bfdddc0caceaa503`、`d1bde4d468f52277`、`aab089fbfefab2de`、`f1773cb25d22f3a2`）采样自身颜色目标
（#128/#129/#130/#132，2560×1440）。Round92 的保守实现让所有自采样都走 `FeedbackSnap`：每批
`end_pass + 2 个 full barrier + 4 次全图 vkCmdCopyImage`（约 244 张 2560×1440/帧，~7GB 读写），正是 24 ms glue 的来源。

修复（Round117，`gpu/vk/vk_draw.cpp`，对齐参考工程 `nvn_replay.cpp::feedback_prepare`）：
- 不透明自采样默认改回零拷贝硬件 feedback loop（`VK_EXT_attachment_feedback_loop_layout`，pipeline
  `COLOR_ATTACHMENT_FEEDBACK_LOOP_BIT_EXT` 与图像 usage bit 已在 Longshot 接好）；只有 blended self-write 或设备/图像
  不支持时才走 `FeedbackSnap` 拷贝。`RX_VK_FEEDBACK_INPLACE=0` 可强制全部走快照做 A/B。
- 新增 TLS `fb_inplace_mask`，`draw_hazards()` 计算自采样 mask 时排除
  `fb_snapshot_mask() | fb_inplace_mask()`，避免 in-place 自采样目标被记进 `ps.sampled_targets`，导致后续写同一
  目标的 draw 被误判成 “writes a target an earlier draw sampled” 而频繁拆 pass。
- 测试：`tests/test_feedback_inplace.py`（默认零拷贝、`=0` 快照、blended/无 loop 仍快照、hazard mask）与
  `tests/test_vk_cmd_fast.py`（新增 in-place 非 hazard 断言）。

实测验证（2026-12-30 02:04 日志，DLL 01:56）：游戏稳定 **60.0 fps**，gameplay GPU 时间 **11–14 ms**，日志恰好 16 条
`vk: feedback in place`（4 程序 × 4 目标），`feedback snapshot bound` / `barrier (feedback snapshot)` 为 **0** 条。
用户确认“掉帧基本解决”。同一次运行使用 3840×2160 输出，仍保持 60 fps。

## 12. Blue fog / particle layer alternating flashes (#13) / 蓝色雾层/粒子层奇偶闪烁

**English.** Two separate causes were found and fixed:
- **XFB slot deadlock (round93):** `gpu/vk/vk_draw.cpp` cleared `slot_written` when a transform-feedback slot was armed
  again; an occasional missed `Begin` then made `DrawTransformFeedback` skip forever and froze the ping-pong particle
  buffers, which alternated as frozen buffers. Fix: keep `slot_written` on arm (`xfb_slot.h`'s
  `keep_on_arm`/`after_arm`/`after_end` logic) and do not skip a draw inside an active XFB section. Verified: no more
  `draw-skip` / `nobegin`, active particle systems updated.
- **GS `InvocationInfo` topology (round113c):** the #13 blue fog/particle programs (e.g. `01b7a2a125fe3214`,
  `ad2ad1e5ac615d84`) are GS shaders whose guards read the input-topology vertex count from `InvocationInfo`. Longshot's
  `spirv_xfb.h::gs_input_topology` rewrote the GS execution mode and the `gl_in[]` array length from Points (1) to
  Triangles (3), but left `OpShiftLeftLogical(const 1, 16)` (the emitted `InputTopologyVertices::vertices(...) << 16`)
  at 1. This made the shader's `ULE(N, k)` guards choose the sentinel `0x80000000` for vertex indices 1/2 →
  `OpAccessChain in_attrN[0x80000000]` is SPIR-V undefined behaviour; the NVIDIA driver resolved it to `attr[0]`
  vertex-buffer residue. Ring-slot residues differ between even/odd frames, so #13 alternated between zero and bright
  blue fog. Fix in `gpu/vk/spirv_xfb.h`: rewrite the `InvocationInfo` shift base to the target topology's vertex count
  (type-aware constant), with `tests/test_spirv_xfb.py` red→green; the real `01b7` SPIR-V was patched and validated with
  `spirv-val`. Verified by user: full-screen flashes dropped from 24–29 to 3 (remaining ones other transient programs),
  and the `01b7`/`ad2a` alternating-zero case disappeared.

**中文.** 有两个独立原因：
- **XFB 槽死锁（Round93）：**`gpu/vk/vk_draw.cpp` 在重新 arm transform-feedback 槽时把 `slot_written` 清零；偶发漏
  `Begin` 后 `DrawTransformFeedback` 被永久跳过，乒乓粒子缓冲冻结并交替显示旧缓冲。修复：arm 时保留 `slot_written`
  （`xfb_slot.h` 的 `keep_on_arm`/`after_arm`/`after_end` 逻辑），活动 XFB 段内不跳过 draw。日志不再有 `draw-skip` /
  `nobegin`，活跃粒子系统恢复正常更新。
- **GS `InvocationInfo` 拓扑（Round113c）：**#13 蓝色雾/粒子程序（如 `01b7a2a125fe3214`、`ad2ad1e5ac615d84`）是 GS
  shader，其守卫从 `InvocationInfo` 读取输入图元顶点数。Longshot 的 `spirv_xfb.h::gs_input_topology` 把 GS 执行模式和
  `gl_in[]` 数组长度从 Points(1) 改成 Triangles(3)，却漏改 `OpShiftLeftLogical(const 1, 16)`
  （即 `InputTopologyVertices::vertices(...) << 16`，仍为 1）。于是 shader 的 `ULE(N, k)` 守卫对顶点索引 1/2 取
  sentinel `0x80000000` → `OpAccessChain in_attrN[0x80000000]` 属 SPIR-V UB；桌面 NVIDIA 驱动把它解析成 `attr[0]`
  的 VB 残留。环形槽残留奇偶帧不同，导致 #13 在“全零”和“蓝色雾”之间交替。修复在 `gpu/vk/spirv_xfb.h`：按目标拓扑
  顶点数改写 `InvocationInfo` 的 shift 常量（类型感知常量复用），`tests/test_spirv_xfb.py` 先红后绿；真实 `01b7`
  SPIR-V 已打补丁并通过 `spirv-val`。用户确认：整屏闪烁由 24–29 次降到 3 次（其余为其他瞬态程序），
  `01b7`/`ad2a` 的奇偶归零问题消失。

## 13. Debug counter Resolution line / 调试计数界面分辨率显示

**English.** The FPS/debug counter's footer read `upscale_route::latest()` and, when no recent record existed, printed
`Resolution: not in gameplay` (`gpu/vk/upscale_route.h::footer_lines(nullptr, ...)`). Other Longshot gameplay upscale
paths (`route_publish`, `route_drawn`, FSR 3.1) published a `Sample`, but XC3's own NVN2 DLSS evaluation lives in
`gpu/vk/vk_draw.cpp::eval_dlss()` and never published, so the footer always said "not in gameplay" in XC3.

Fix (round118): added `route_xc3_dlss(in_w, in_h, out_w, out_h)` in `gpu/vk/vk_draw.cpp`, called from `eval_dlss()`
after `texture_written(out, ...)`. While the footer wants data (`upscale_route::wanted()`), it publishes a
`Sample { Route::Network, engine = GAME, in = input region, out = output region }`. The game's NNVN DLSS call is XC3's
own built-in network path (drawn by Longshot's `xc3_dlss_upscale` compute shader), not the optional NVIDIA DLSS engine
(which is off and has no `nvngx_dlss.dll`); `Route::Network` makes the footer's method line read `Built-in` instead of
`DLSS`. The footer now shows the actual sizes, e.g. `Resolution 3840x2160 (100%)` + `AA: Built-in` at 4K native, or
`Resolution 1280x720 to 2560x1440 (50%)` + `Upscaling: Built-in` at 50%. On menus/movies where no evaluation runs it can
still say "not in gameplay". Covered by `tests/test_xc3_upscale_footer.py` (links the real `upscale_route.cpp`, checks
native 4K/2K and 50% footer lines). User confirmed the Resolution line shows the actual resolution
(Round118). Round118b moved the route to `Route::Network` so the method line reads `Built-in` instead of `DLSS`
(engine off / no `nvngx_dlss.dll`); tests and footer expectations updated.

**中文.** FPS/调试计数界面底部两行从 `upscale_route::latest()` 取最近的记录，取不到时输出
`Resolution: not in gameplay`（`gpu/vk/upscale_route.h::footer_lines(nullptr, ...)`）。Longshot 的其他游戏上采样路径
（`route_publish`、`route_drawn`、FSR 3.1）都会 publish `Sample`，但 XC3 自己的 NVN2 DLSS 评估走
`gpu/vk/vk_draw.cpp::eval_dlss()`，从未 publish，所以 XC3 里始终显示 “not in gameplay”。

修复（Round118）：在 `gpu/vk/vk_draw.cpp` 新增 `route_xc3_dlss(in_w, in_h, out_w, out_h)`，在 `eval_dlss()` 的
`texture_written(out, ...)` 之后调用；只在底部界面读取期间（`upscale_route::wanted()`）发布
`Sample { Route::Network, engine = GAME, in = 输入区域, out = 输出区域 }`。XC3 的 NNVN DLSS 调用是游戏自带的
内置网络路径（由 Longshot 自己的 `xc3_dlss_upscale` compute shader 执行），并非可选的 NVIDIA DLSS 引擎（该选项
未开启，也不需要 `nvngx_dlss.dll`）；因此使用 `Route::Network` 让底部方法行显示 `Built-in` 而不是 `DLSS`。
现在底部会显示实际尺寸，例如 4K 原生时 `Resolution 3840x2160 (100%)` + `AA: Built-in`，50% 时
`Resolution 1280x720 to 2560x1440 (50%)` + `Upscaling: Built-in`；菜单/电影等没有评估时仍可显示 “not in gameplay”。
测试：`tests/test_xc3_upscale_footer.py`（链接真实 `upscale_route.cpp`，检查 4K/2K 原生与 50% 输出行）PASS。
用户确认 Resolution 行已显示实际分辨率；Round118b 将路由改为 `Route::Network`，使方法行显示 `Built-in` 而非
`DLSS`（DLSS 引擎未开启、无 `nvngx_dlss.dll`），测试与底部输出期望同步更新。

## 14. Cutscene movie not drawn / solid green or black 过场视频不显示（纯绿/黑）

**English.** Base and DLC cutscene movies rendered as a solid green (first frame, `(0, 135, 0)`) or black screen while
the host decoder ran normally. In `dump_21158` the movie programs `40d07f17daa38260` / `84f5cbfc…` were the only
draws writing the 3840×2160 movie target `#5159`, yet no movie picture reached it. Root cause: the VS `40d07f` reads a
16-byte draw-once gate (e.g. `0x7206944e00`/`4f00`/`5000` for the base movie) and adds `100000.0` to `Position` once
the gate holds `100000.0f`, which the GPU-side program `84f5cb` writes; the CPU's per-frame reset to `0.0f` was
swallowed by `gfx_kept.h`'s round-74 hash-equal skip (the CPU wrote the same value the capture already held, so the
write-back was considered unchanged — the same class as Aionios-Native PR #72's memcmp skip). The reference keeps
non-vertex-buffer gate storage untouched.

- Round122d tried an address-specific `cpu_reset_gate` exception; it fixed the base movie but not the DLC movie, because
  each movie allocates its own gate buffer (base `0x7206944e00/4f00/5000`, DLC `0x7206949500/9600`).
- Final fix (Round122e): the address rule was reverted. `gpu/vk/gfx_storage_wb.h::movie_gate_read(program_key,
  program_is_graphics, stage, cbuf_index, cbuf_offset, written, count)` recognises the `40d07f` VS's ssbo0 read at
  `c0+0x130`, and `gpu/vk/vk_draw.cpp` builds its descriptor with a `stream_copy` from guest memory (console
  single-memory semantics), so the gate always reads what the CPU last wrote regardless of skipped GPU write-backs.
  Tests: `tests/test_gfx_storage_wb.py` / `.cpp` (truth table + source check), red→green. Verified by user: base movie
  and the DLC first video displayed (15:47 run).

**中文.** 本篇与 DLC 的过场视频显示为纯绿（首帧 `(0,135,0)`）或黑屏，而 host 解码正常。`dump_21158` 中写电影目标
`#5159`（3840×2160）的只有 `40d07f17daa38260` / `84f5cbfc…` 两个程序，却没有画面。根因：VS `40d07f` 读取 16 字节
“一次性”门（base 影片为 `0x7206944e00`/`4f00`/`5000`），门里为 `100000.0f` 时把 `Position` 加 `100000` 移出屏幕；
`100000.0f` 由 GPU 程序 `84f5cb` 写入，而 CPU 每帧把它重置为 `0.0f` 的写回被 `gfx_kept.h` Round74 的“哈希相同就跳过”
吞掉（CPU 写的值与已捕获值相同，被当成未变化；与 Aionios-Native PR #72 的 memcmp 跳过同类）。参考工程对非 VB 的
门存储不做此保留。

- Round122d 先加了按地址的 `cpu_reset_gate` 例外：base 影片修好，但 DLC 仍冻结 —— gate 缓冲按影片分配
  （base `0x7206944e00/4f00/5000`，DLC `0x7206949500/9600`）。
- 最终修复（Round122e）：撤销地址规则。`gpu/vk/gfx_storage_wb.h::movie_gate_read(...)` 识别 `40d07f` VS 对
  `ssbo0` `c0+0x130` 的读取，`gpu/vk/vk_draw.cpp` 用从 guest 内存 `stream_copy` 的缓冲建描述符（主机单内存语义），
  门始终读到 CPU 最近写入的值，不再受被跳过的 GPU 写回影响。测试：`tests/test_gfx_storage_wb.py` / `.cpp`
  （真值表 + 源码检查）先红后绿；用户确认：base 影片与 DLC 第一段视频正常显示（15:47 run）。

## 15. DLC second movie black after decoder Flush / 同解码器第二段视频黑屏

**English.** One DLC cutscene contains two VP9 videos played on the same decoder: video A (74 s, 2221 pictures, 2231
submits) then `Flush`, then video B (28.6 s, 860 pictures, pts restart at 0). The host decoded video B and delivered
real NV12 pictures every frame (host Read readback == decode pool), yet the movie ring bound by `40d07f` stayed video
A's last black frame (`0x10`/`0x80`); the game's ring copy had stopped.

Reverse engineering of the engine movie player (image.bin, base `0x80000000`): outer `0x80fb7840`, impl `0x80fbc180`
(952 bytes, state machine `0x80fbc8c0`); drain `0x80fbce70` calls `AcquireVideoFrame` (`0x8233d440`) and pushes frames;
consumer `0x80fbcfc0` runs with event 9. The impl holds two staging buffers at `+832`/`+840` (the `dst` addresses
`0x7440ecd800`/`0x7441aab000`, a later display copy fills the 3-slot ring), `idx` at `+824`, `filled[2]` at
`+848`/`+849`, and a movie clock (`+664`, `+32 base_ts`, `+56 late threshold = 40000 µs`). Flags: `+811` playing,
`+644` reset-clock-pending, `+808` EOS. In the consumer, `timed_helper` (`0x80fbd2e0`/`0x80fbf3a0`) computes
`late = now - predicted`; when `late > 40000 µs` (flag 1) the frame is dropped (`ReleaseVideoFrame` + queue pop, no
`memcpy` at `0x80fbd26c`).

The impl-state diagnostic showed for the 01:55 run: after `Flush after 2231 submits and 5259 acquires`, the first Read
had `f644 1` (clock reset pending); frames queued and were popped (`acq` 141→3441), but for all of video B `f644 0`,
`idx 0`, `filled 0 1` (only one memcpy after reset) — every real frame hit the drop branch.

Root cause (`host/nn_video.c`): `dec_flush` cleared the queue, `eos` and `slot_last[]`, but not `slot_pts[]`,
`last_pts` or `shown_slot`. The first post-Flush acquire (`nothing decoded (idle)`) left `slot_pts[0]` untouched, so
the guest `properties` query still reported video A's last timestamp `74000000000` (74 s). The consumer, with `f644=1`,
reset the movie clock's `base_ts` from that frame (74 s); video B's real timestamps restart at 0, so every frame was
~74 s "late" and dropped.

Fix (Round122i): `dec_stream_reset(Dec *d)` clears all `slot_pts[i]`, `slot_last[i]`, `last_pts` and `shown_slot`,
called from `dec_flush` (after `movie_report`, before `input_room`). Test: `tests/test_video_flush_stream.py` cuts the
real `dec_stream_reset`/`dec_flush`/`dec_acquire`/`dec_properties` from `host/nn_video.c`, simulates a 74 s film then
`Flush` then a new film; old code gives 6 FAIL lines (the game reads the old film's last picture time), fixed code
passes; related video tests (catchup, hold_early, input_limit, worker, vcore acquire, order, movie_initialized,
nn_codec_decoder_capacity) pass. Verified (02:55 run, exe 378,340,352 B): after Flush impl shows `f644 1 base_ts -1`,
video B `f644 0`, `filled 1 1`, `base_ts 0`; `vk: ring sample` follows `dec` through frames 9593..10013; video B plays
to its end (`acquire 7396` pts `28633000000`, `Stop after 3101 submits and 7397 acquires`, `FinalizeDecoder`, clean
exit). User reported “已运行视频已显示”.

**中文.** 一个 DLC 过场包含两段 VP9 视频，共用同一解码器：先播 video A（74 s、2221 帧、2231 次 submit），`Flush` 后
继续 submit video B（28.6 s、860 帧，pts 从 0 重新开始）。host 正常解码并在每帧交付真实 NV12 图像（host Read 回读 ==
解码池），但 `40d07f` 绑定的电影 ring 始终是 video A 最后的黑帧（`0x10`/`0x80`），引擎的 ring 拷贝停止了。

引擎电影播放器逆向（image.bin，基址 `0x80000000`）：outer `0x80fb7840`，impl `0x80fbc180`（952 字节，状态机
`0x80fbc8c0`）；drain `0x80fbce70` 调 `AcquireVideoFrame`（`0x8233d440`）入队；consumer `0x80fbcfc0` 在事件 9 运行。
impl `+832`/`+840` 是两块暂存缓冲（`dst` `0x7440ecd800`/`0x7441aab000`，之后由显示层拷入 3 槽 ring），`+824` 为
`idx`，`+848`/`+849` 为 `filled[2]`，`+664` 为电影时钟（`+32 base_ts`，`+56` 迟到阈值 40000 µs）。标志：`+811` 播放中、
`+644` 待重置时钟、`+808` EOS。consumer 的 `timed_helper`（`0x80fbd2e0`/`0x80fbf3a0`）计算 `late = now - predicted`，
`late > 40000 µs`（flag 1）时丢弃该帧（`ReleaseVideoFrame` + 出队，不做 `0x80fbd26c` 的 `memcpy`）。

impl 状态诊断给出 01:55 run 的事实：`Flush after 2231 submits and 5259 acquires` 后首个 Read `f644 1`（待重置时钟）；
帧在入队/出队（`acq` 141→3441），但整个 video B 期间 `f644 0`、`idx 0`、`filled 0 1`（重置后只发生过一次 memcpy）
—— 所有真实帧都走了丢弃分支。

根因（`host/nn_video.c`）：`dec_flush` 清了队列、`eos` 和 `slot_last[]`，但没清 `slot_pts[]`、`last_pts` 和
`shown_slot`。Flush 后第一个 acquire（`nothing decoded (idle)`）不改 `slot_pts[0]`，guest `properties` 仍报告
video A 的末帧时间 `74000000000`（74 s）。consumer 在 `f644=1` 时用这帧时间重置电影时钟 `base_ts = 74 s`；video B
的真实 pts 从 0 开始，于是每帧都“迟到 ~74 s”而被丢弃。

修复（Round122i）：新增 `dec_stream_reset(Dec *d)`，清空所有 `slot_pts[i]`、`slot_last[i]`、`last_pts`、`shown_slot`，
由 `dec_flush` 调用（在 `movie_report` 之后、`input_room` 之前）。测试：`tests/test_video_flush_stream.py` 从真实
`host/nn_video.c` 切出 `dec_stream_reset`/`dec_flush`/`dec_acquire`/`dec_properties`，模拟 74 s 影片→`Flush`→新影片；
旧代码 6 行 FAIL（游戏读到旧片末帧时间），修复后通过；相关视频测试（catchup、hold_early、input_limit、worker、
vcore acquire、order、movie_initialized、nn_codec_decoder_capacity）全部通过。02:55 run（exe 378,340,352 B）验证：
Flush 后 impl `f644 1 base_ts -1`，video B `f644 0`、`filled 1 1`、`base_ts 0`；`vk: ring sample` 在帧 9593..10013
持续跟随 `dec`；video B 播到片尾（`acquire 7396` pts `28633000000`，`Stop after 3101 submits and 7397 acquires`，
`FinalizeDecoder`，正常退出）。用户确认“已运行视频已显示”。

---

## 16. XC3 DLSS evaluation through the upscaler engines / XC3 自带 DLSS 评估接入 DLSS/FSR/XeSS 与帧生成

XC3 的 `nvngx` 并不是 Longshot 的通用 gameplay upscale 网络：游戏直接调用 NVN2 的 DLSS API
（`EvaluateDlss`，`vk_draw.cpp` 的 `eval_dlss`），由主机层把输入区域（材质 #101，RGBA8 输出 #102）交给
内置的 `xc3_dlss_upscale.comp`。因此即使设置里 Upscaler 选了 NVIDIA DLSS（`settings.toml` 的
`dlss="nvidia-dlss"`），调试计数/页脚仍显示 `AA: Built-in` / `Upscaling: Built-in`（`route_xc3_dlss` 发布
`Route::Network` + `upscaler_rows::GAME`），且 FSR 4/FSR 3.1/XeSS、帧生成都没有接到这条通路上。

修复（Round125）：

- `vk_temporal.cpp` 新增 `temporal_xc3_upscale` / `temporal_xc3_fg_inputs` 与 `xc3_camera`：
  - 每帧 `note_output(in.out, 0)` 并 `temporal_note_scene()`，使 `temporal_note_scene_draw` 能按 sead 相机
    布局捕获场景相机（此前因输出尺寸未知从未捕获）；相机不可用时用 `xc3_math::synthetic_projection`
    （OpenGL 透视，near 0.1 / far 1000 / fov 1.0）兜底，保证 FSR 3.1 的投影常量可用。
  - 引擎（`temporal_mode()`：DLSS/DLAA、FSR 4、FSR 3.1、XeSS、GSR 2）的 `prepare`/`evaluate` 直接复用
    temporal chain；新 shader `xc3_dlss_prep.comp` 把游戏的区域输入（colours/depth/motion + 区域缩放与
    harness offset）拷成 chain 的 RGBA16F/R32F/R32F(反转)/RG16F 图像，`xc3_dlss_out.comp` 把引擎 RGBA16F
    结果按原样 clamp 写回游戏 RGBA8 输出区域（不做平方，alpha=1，与参考实现一致）。色彩/深度/运动/抖动的
    换算集中在 `xc3_upscale_math.h`（`tests/test_xc3_upscale_math.py` 覆盖）。
  - 深度方向：`o_depth` 归一化到近平面 0（DLSS/FSR 4/XeSS 使用），`o_depth_rev = 1 - o_depth` 供
    `fsr_depth` 引擎（FSR 3.1）以及 FSR 3.1 帧插值（`vk_fsr3_inputs.publish_xc3`）使用。
  - 帧生成：引擎路径把 chain 的 depth/motion/相机交给 `dlss_fg_inputs`、`dlssg_inputs`，FSR 3.1 帧插值
    经 `publish_xc3` 发布；内置路径由 `temporal_xc3_fg_inputs` 只为 FSR 3.1 帧插值准备输入。
  - 成功时设置 `g_xc3_dlss_ever/g_xc3_dlss_frame/g_xc3_dlss_out_tex`、`texture_written(out)`，并发布
    `upscale_route::Route::Engine` + `temporal_mode()`，页脚显示 `AA: DLSS` / `Upscaling: DLSS <scale>`。
  - 引擎不可用/未选择/评估失败时回退到内置 `xc3_dlss_upscale.comp`；内置历史图像改为仅在内置真正绘制时
    才分配（省下 4K 下约 126 MB 显存）。XC3 自带运动矢量，`temporal_note_skinned_draw` 在 XC3 DLSS 评估
    活跃时跳过 actor motion 采集，也不向主机的相机抖动钩子发布抖动。
- `vk_draw.cpp`：`eval_dlss` 先构造 `Xc3DlssFrame` 调 `temporal_xc3_upscale`，成功直接返回；否则走原有
  内置路径并调用 `temporal_xc3_fg_inputs`。
- 暂未包含：XC3 的 RGBA8 输出暂无 HUD-less 拷贝（`framegen_hud_before` 只收 B10G11R11/RGBA16F），
  FSR 3.1 帧插值走“HUD 猜测”分支、DLSS-G 以整帧为输入；后续可扩展该函数以支持 RGBA8。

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
- Movie decoder/host logs: `HOS_VIDEO_LOG=1` prints the decoder's submissions, acquisitions, Flush/Stop summaries and
  output-buffer properties (this is the switch for the movie layer). The one-off round122c–122i investigation
  instrumentation (Read call/readback logs, guest stack/impl-state dumps, `vk: ring sample`, `r57ubw`, dump-SSBO extra
  fields and the `vk_memory.cpp` gate-page diagnostics) has been removed; the concise `vk: movie gate read` line stays.
  / 视频解码日志：`HOS_VIDEO_LOG=1` 输出解码提交/取帧、Flush/Stop 摘要与输出缓冲属性；Round122c–122i 临时排查诊断
  （Read 调用/回读日志、guest 栈/impl 状态、`vk: ring sample`、`r57ubw`、dump SSBO 扩展字段、`vk_memory.cpp` 门页诊断）
  已清理，仅保留简短的 `vk: movie gate read`。
