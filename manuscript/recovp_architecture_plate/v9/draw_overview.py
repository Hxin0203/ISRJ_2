"""Render the compact English and Chinese versions of the v8 overview from the archived pulse."""
import argparse
from hashlib import sha256
from pathlib import Path
import sys

import matplotlib as mpl
mpl.use("Agg")
from matplotlib import font_manager
from matplotlib.patches import Rectangle
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from v8.draw_figures import (
    CACHE, CACHE_SHA, CONTROL, EDGE, FEATURE, FUSION, GATE, HAIR, MATH_WITH_SCRIPT,
    NETWORK, PALE_TEAL, PANEL, RECEIVER, RECEIVER_SHA, SECONDARY, SIGNAL, WAVE,
    configure, export, label, operator, page, path, tap, tile,
)

WIDTH_SCALE = 2 / 3


def chinese_fonts():
    installed = font_manager.get_font_names()
    for family in ("STSong", "Noto Serif CJK SC", "Source Han Serif SC", "SimSun"):
        if family in installed:
            heading = "STZhongsong" if family == "STSong" and "STZhongsong" in installed else family
            return family, heading
    raise RuntimeError("Install STSong, Noto Serif CJK SC, Source Han Serif SC, or SimSun for Chinese text.")


def waveform(ax, x, y, width, height, samples, limit, *, name, reference=False):
    """Compress only the time axis of the v8 drawing, including its inner margins."""
    ax.add_patch(Rectangle((x, y), width, height, fc=PANEL if reference else "white",
                           ec=SECONDARY if reference else EDGE, lw=.58, zorder=3,
                           gid="frame-"+name))
    margin = .85 * WIDTH_SCALE
    x_mm = np.linspace(x+margin, x+width-margin, samples.size)
    y_mm = y + height/2 - .43*height*samples.real/limit
    ax.plot(x_mm, y_mm, color=WAVE, lw=.38, zorder=4, gid="wave-"+name)


def overview(cache, receiver, language, heading_font):
    def tr(english, chinese):
        return chinese if language == "zh" else english

    heading = {"weight": "bold", "fontfamily": heading_font}
    for key in ("parent_id", "pulse_index", "y"):
        np.testing.assert_array_equal(cache[key], receiver[key])
    np.testing.assert_array_equal(receiver["y"], receiver["s"]+receiver["j"]+receiver["noise"])
    np.testing.assert_array_equal(receiver["unjammed"], receiver["s"]+receiver["noise"])
    start, stop = map(int, cache["window"])
    # Preserve the previously illustrated overlap interval, including gaps between returns.
    active = np.flatnonzero((receiver["s"] != 0) & (receiver["j"] != 0))
    np.testing.assert_array_equal([start, stop], [active[0], active[-1]+1])
    observed = receiver["y"][start:stop]
    target = receiver["unjammed"][start:stop]
    restored = cache["u"][start:stop]
    output_limit = max(np.abs(target.real).max(), np.abs(restored.real).max())

    fig, ax = page(86)
    ax.set_ylim(70.6, -15.4)
    input_center, reference_center, output_center = 19.3, 105.25, 155.2
    wave_y, wave_w, wave_h = -7.2, 40.5 * WIDTH_SCALE, 11.8
    wave_rows = (
        (input_center, observed, np.abs(observed.real).max(), "observation",
         tr(r"Jammed input  $\boldsymbol{y}$", r"受扰输入  $\boldsymbol{y}$")),
        (reference_center, target, output_limit, "signal-noise-reference",
         tr("Signal + noise (reference)", "信号＋噪声（参考）")),
        (output_center, restored, output_limit, "model-output",
         tr(r"Signal + noise estimate  $\widehat{\boldsymbol{u}}$",
            r"信号＋噪声（估计）  $\widehat{\boldsymbol{u}}$")),
    )
    for center, values, limit, name, title in wave_rows:
        waveform(ax, center-wave_w/2, wave_y, wave_w, wave_h, values, limit,
                 name=name, reference=(name == "signal-noise-reference"))
        label(ax, center, -10.8, title, 9.2)
    input_port = input_center - .32 * wave_w
    output_port = output_center + .32 * wave_w
    spine, upper, lower = 13.7, 28.7, 45.0
    for x, w in [(8, 94.2), (105.8, 62.6)]:
        ax.add_patch(Rectangle((x, 17.5), w, 47.1, fc="none", ec=HAIR,
                               lw=.65, ls=(0, (3, 3)), zorder=0))
    label(ax, 8, 67.9, tr("Stage 1", "阶段一"), 9.15, ha="left", **heading)
    label(ax, 20.6, 67.9, tr("Evidence-gated variable projection", "证据门控变量投影"), 9.15, ha="left")
    label(ax, 105.8, 67.9, tr("Stage 2", "阶段二"), 9.15, ha="left", **heading)
    label(ax, 118.4, 67.9, tr("Equivariant residual refinement", "等变残差精修"), 9.15, ha="left")

    subtract1, subtract2 = 98.8, 158.7
    label(ax, 53.2, 9.4, tr("Complex Equivariant Stream", "复值等变信号通路"), 9.5, SIGNAL, **heading)
    label(ax, 112.7, 10.0, r"$\widehat{\boldsymbol{u}}_1$", MATH_WITH_SCRIPT)
    path(ax, (input_port, wave_y+wave_h), (input_port, spine), (subtract1-2, spine), width=1.35, head_length=1.9)
    path(ax, (subtract1+2, spine), (subtract2-2, spine), width=1.35, head_length=1.9)
    path(ax, (subtract2+2, spine), (output_port, spine), (output_port, wave_y+wave_h), width=1.35, head_length=1.7)
    for x in (subtract1, subtract2):
        operator(ax, x, spine, "−")

    # Observation tap serves both the real feature encoder and the complex solve.
    tap_x = 18.8
    path(ax, (tap_x, spine), (tap_x, 40.5))
    tap(ax, tap_x, spine)
    path(ax, (tap_x, upper), (54, upper))
    tap(ax, tap_x, upper)
    label(ax, 32.3, upper-3.1, r"$\boldsymbol{x}$", 9.0, SIGNAL)
    label(ax, 22.3, 20.7, r"$\div\,r$", 8.4, SIGNAL)
    label(ax, 42, 36.8, tr("Phase-Invariant Real Control", "相位不变实值控制"), 8.75, CONTROL, **heading)

    # Touching blocks share one boundary. The equation and its two inputs get their own space.
    tile(ax, 12.0, 40.5, 12.8, 9, FEATURE, tr(r"Feat. $\boldsymbol{\phi}$", r"特征 $\boldsymbol{\phi}$"))
    tile(ax, 24.8, 40.5, 13.8, 9, NETWORK, tr("1D U-Net", "一维 U-Net"),
         size=7.65 if language == "zh" else 8.45)
    path(ax, (38.6, lower), (41.2, lower), color=CONTROL)
    tile(ax, 41.2, 40.5, 14.9, 9, FEATURE, tr("Delay &", "时延与窗"), tr("window net", "估计网络"), 8.4, 8.0)
    label(ax, 73.3, 52.2, r"$K=16$", 8.15, CONTROL)
    path(ax, (56.1, lower), (58.25, lower), color=CONTROL)
    # Only the exposed top and side of the second sheet are visible.
    ax.add_patch(Rectangle((58.9, 39.85), 18.2, .65, fc=PANEL, lw=0, zorder=2.8))
    ax.add_patch(Rectangle((76.45, 40.5), .65, 8.35, fc=PANEL, lw=0, zorder=2.8))
    ax.plot([58.9, 58.9, 77.1, 77.1, 76.45], [40.5, 39.85, 39.85, 48.85, 48.85],
            color=EDGE, lw=.54, zorder=3)
    tile(ax, 58.25, 40.5, 18.2, 9, PALE_TEAL, tr("LFM Dict.", "LFM 字典"), r"$\boldsymbol{B}\in\mathbb{C}^{T\times16}$")
    path(ax, (77.1, lower), (79.2, lower))
    tile(ax, 79.2, 40.5, 20.5, 9, GATE, tr("Evidence Gate", "证据门控"),
         r"$\rho_k(\boldsymbol{B},\boldsymbol{x})$")
    label(ax, 67.5, 20.45, tr("closed-form solve", "闭式求解"), 7.5, SECONDARY)
    tile(ax, 54, 23.55, 40.2, 10.3, FUSION, tr("Variable Projection", "变量投影"),
         r"$(\boldsymbol{B}^{H}\boldsymbol{B}+\boldsymbol{\Lambda})\widehat{\boldsymbol{c}}"
         r"=\boldsymbol{B}^{H}\boldsymbol{x}$", size=9.0)
    path(ax, (67.1, 39.85), (67.1, 33.85))
    path(ax, (89.5, 40.5), (89.5, 33.85), color=CONTROL, width=1.05)
    label(ax, 70.2, 36.9, r"$\boldsymbol{B}$", 8.9, SIGNAL)
    label(ax, 92.5, 37.1, r"$\boldsymbol{\Lambda}$", 9, CONTROL)

    template = cache["p"]
    template_left, template_width = 10.5, 38.5 * WIDTH_SCALE
    template_right, dictionary_port = template_left + template_width, 67.1
    waveform(ax, template_left, 53.75, template_width, 8.95, template,
             np.abs(template.real).max(), name="lfm-template")
    label(ax, (template_right+dictionary_port)/2, 55.4,
          tr(r"Clean LFM template  $\boldsymbol{p}$", r"纯净 LFM 模板  $\boldsymbol{p}$"), 8.0)
    path(ax, (template_right, 58.225), (dictionary_port, 58.225), (dictionary_port, 49.5), width=.75)
    path(ax, (18.8, 53.75), (18.8, 49.5), width=.75)

    # The two complex estimates form the normalized pair at the stage-2 input.
    pair = 116.7
    net_left, net_right = 130, 151
    path(ax, (94.2, upper), (net_left, upper))
    path(ax, (subtract1, upper), (subtract1, spine+2))
    tap(ax, subtract1, upper)
    label(ax, 90.9, 20.5, r"$\widehat{\boldsymbol{j}}_1=r\boldsymbol{B}\widehat{\boldsymbol{c}}$",
          MATH_WITH_SCRIPT, SIGNAL)
    path(ax, (pair, spine), (pair, upper), head=False)
    tap(ax, pair, spine)
    tap(ax, pair, upper)
    label(ax, 124.55, 21.0, r"$(\widehat{\boldsymbol{u}}_1,\widehat{\boldsymbol{j}}_1)/r$",
          MATH_WITH_SCRIPT)
    tile(ax, net_left, 24.6, net_right-net_left, 8.2, NETWORK, tr("Complex U-Net", "复值 U-Net"))
    label(ax, 141.7, 36.45, tr("4 levels, Fig. 2", "四级，见图 2"), 7.5, SECONDARY)
    path(ax, (net_right, upper), (subtract2-2, upper))
    label(ax, 154.5, 25.05, r"$\widetilde{\boldsymbol{\delta}}$", 9.8, SIGNAL)
    operator(ax, subtract2, upper, "×")
    path(ax, (subtract2, upper-2), (subtract2, spine+2))
    label(ax, 163.0, 19.9, r"$\boldsymbol{\delta}_2$", MATH_WITH_SCRIPT, SIGNAL)
    label(ax, 163.4, 28.7, r"$\times\,r$", 8.3, SIGNAL)

    gate_y = 53.5
    path(ax, (pair, upper), (pair, gate_y), (net_left, gate_y), color=CONTROL, width=1.15)
    path(ax, (125.5, gate_y), (125.5, 38.5), (132.4, 38.5), (132.4, 32.8), color=CONTROL)
    tap(ax, 125.5, gate_y, CONTROL)
    label(ax, 120.0, 49.4, r"$\boldsymbol{\psi}$", 9.2, CONTROL)
    tile(ax, net_left, gate_y-4.2, net_right-net_left, 8.4, GATE, tr("Pulse Gate", "脉冲门控"), tr("MLP", "多层感知机"), subsize=7.85)
    path(ax, (net_right, gate_y), (subtract2, gate_y), (subtract2, upper+2), color=CONTROL, width=1.15)
    label(ax, subtract2+2.6, 44.9, r"$\alpha$", 9.3, CONTROL)
    return fig


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=CACHE)
    parser.add_argument("--receiver", type=Path, default=RECEIVER)
    parser.add_argument("--out", type=Path, default=HERE)
    args = parser.parse_args()
    for source, digest in ((args.cache, CACHE_SHA), (args.receiver, RECEIVER_SHA)):
        if sha256(source.read_bytes()).hexdigest() != digest:
            raise ValueError(f"Unexpected data SHA-256 for {source.name}.")

    configure()
    english = mpl.rcParams["font.family"][0]
    font_pairs = {"en": (english, english), "zh": chinese_fonts()}
    args.out.mkdir(parents=True, exist_ok=True)
    with np.load(args.cache, allow_pickle=False) as cache, np.load(args.receiver, allow_pickle=False) as receiver:
        for language, (body, heading) in font_pairs.items():
            with mpl.rc_context({"font.family": body, "svg.hashsalt": "recovp-v9-"+language}):
                fig = overview(cache, receiver, language, heading)
                export(fig, args.out, "fig1_recovp_overview_"+language)


if __name__ == "__main__":
    main()
