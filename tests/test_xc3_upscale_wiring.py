"""XC3's own NVN2 DLSS evaluation (vk_draw.cpp eval_dlss) is wired to the temporal chain's engines and frame generation.

The game hands eval_dlss its colour/depth/motion regions and parameters; without this wiring the built-in
xc3_dlss_upscale.comp shader always draws and the footer says Built-in. The checks here cut the real functions from
gpu/vk/vk_draw.cpp and gpu/vk/vk_temporal.cpp and assert the order of the new call graph:
  - eval_dlss ends the pass, synchronises and tries temporal_xc3_upscale() before the built-in dispatch; when the
    engine draws it records the output and returns; otherwise the built-in shader draws, feeds FSR 3.1's frame
    interpolation (temporal_xc3_fg_inputs) and still publishes the Built-in route;
  - temporal_xc3_upscale notes the output size and stamps the scene every frame, returns false when no engine runs,
    prepares/evaluates the engine, runs the prep and output passes, feeds DLSS-G / Streamline / FSR 3.1 FG
    (publish_xc3), publishes Route::Engine, does not publish host jitter and consumes the camera;
  - the reversed depth goes to fsr_depth engines (FSR 3.1), the plain depth to the others.

How: python -I -B tests/test_xc3_upscale_wiring.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from srccut import block  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


def order(text, *needles):
    at = -1
    for n in needles:
        i = text.find(n, at + 1)
        if i < 0:
            raise AssertionError("missing %r after %r" % (n, needles[0] if at < 0 else needles))
        at = i
    return at


def main():
    draw = (ROOT / "gpu" / "vk" / "vk_draw.cpp").read_text(encoding="utf-8")
    temporal = (ROOT / "gpu" / "vk" / "vk_temporal.cpp").read_text(encoding="utf-8")
    eval_fn = block(draw, "void eval_dlss(")
    engine_fn = block(temporal, "bool temporal_xc3_upscale(VkCommandBuffer")
    fg_fn = block(temporal, "void temporal_xc3_fg_inputs(VkCommandBuffer")
    prep_fn = block(temporal, "bool xc3_prep(VkCommandBuffer")
    pub_fn = block(temporal, "void xc3_publish_fsr3(")

    # eval_dlss: pass/barrier then the engine, whose success returns; the built-in dispatch and FG inputs come after
    order(eval_fn, "end_pass(cmd);", 'full_barrier(cmd, "xc3 dlss pre")',
          "texture_transition_layout(cmd, dtex, VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL)",
          "if (temporal_xc3_upscale(cmd, xf))")
    eng = eval_fn.index("if (temporal_xc3_upscale(cmd, xf))")
    hit = eval_fn.index("return;", eng)
    for need in ("texture_written(out", "g_xc3_dlss_ever = true", "g_xc3_dlss_frame = texture_frame_no()",
                 "g_xc3_dlss_out_tex = out", "draw_state_disturbed();"):
        if need not in eval_fn[eng:hit]:
            raise AssertionError("engine success branch lacks " + need)
    order(eval_fn, "temporal_xc3_upscale(cmd, xf)", "xc3_dlss_pipe", "full_barrier(cmd, \"xc3 dlss post\")",
          "temporal_xc3_fg_inputs(cmd, xf)", "route_xc3_dlss(")
    if eval_fn.count("g_xc3_dlss_ever = true") < 2:
        raise AssertionError("both the engine and the built-in path must record the evaluation")
    # the engine frame carries the game's own raw values
    for need in ("xf.flags = p.flags;", "xf.reset = p.reset != 0;", "xf.has_motion = has_motion;",
                 "xf.mv_scale[0] = p.mv_scale[0]", "xf.out_base[0] = (float)obx"):
        if need not in eval_fn:
            raise AssertionError("Xc3DlssFrame setup lacks " + need)

    # temporal_xc3_upscale
    order(engine_fn, "note_output(in.out, 0)", "temporal_note_scene()", "const int mode = temporal_mode();",
          "if (mode == ur::GAME")
    for need in (
        "engine.e->prepare(cmd, rw, rh, dw, dh, native, &iw, &ih, &why)",
        "xc3_math::uses_reversed_depth(engine.e->fsr_depth, fc.flip_depth, depth_inv)",
        "(fsr_rev ? s.depth_rev : s.depth).shown()",
        "xc3_prep(cmd, s, in, ppc);",
        "if (!engine.e->evaluate(cmd, f))",
        "engine.failed = true;",
        "vkCmdDispatch(cmd, (ow + 7) / 8, (oh + 7) / 8, 1);",
        "dlss_fg_inputs(cmd, f, cam.projection_jittered, cam.view_projection, cam.clip_jitter",
        "if (fsr3fi::frames_wanted()) xc3_publish_fsr3(s, cmd, in, fc, reset, frame_ms);",
        "dlssg_inputs(cmd, f, cam.projection_jittered, cam.view_projection, cam.clip_jitter",
        "route_drawn(upscale_route::Route::Engine, mode, rw, rh, ow, oh);",
        "s.jitter.publish(0, 0, 0, now);",
        "s.cam.valid = false;",
    ):
        if need not in engine_fn:
            raise AssertionError("temporal_xc3_upscale lacks " + need)
    order(engine_fn, "xc3_prep(cmd, s, in, ppc);", "engine.e->evaluate(cmd, f)", "vkCmdDispatch(cmd, (ow + 7) / 8",
          "route_drawn(upscale_route::Route::Engine, mode, rw, rh, ow, oh);")

    # temporal_xc3_fg_inputs: only with no engine drawing (temporal_fg_inputs), prep then publish_xc3
    if "if (!temporal_fg_inputs()) return;" not in fg_fn:
        raise AssertionError("temporal_xc3_fg_inputs must only run with no engine drawing")
    order(fg_fn, "xc3_prep(cmd, s, in, ppc);", "xc3_publish_fsr3(s, cmd, in, fc, reset, frame_ms);")

    # FSR 3.1's interpolation always gets the reversed depth (1 at the near plane)
    if "fsr3_inputs::publish_xc3(cmd, s.depth_rev.image, s.motion.image, in.in_w, in.in_h, in.jitter, fc, reset, frame_ms)" not in pub_fn:
        raise AssertionError("xc3_publish_fsr3 must publish s.depth_rev and s.motion")
    if "vkCmdDispatch(cmd, (in.in_w + 7) / 8, (in.in_h + 7) / 8, 1);" not in prep_fn:
        raise AssertionError("xc3_prep must dispatch over the render size")

    print("PASS: XC3 DLSS evaluation wired to the temporal engines and frame generation")


if __name__ == "__main__":
    main()
