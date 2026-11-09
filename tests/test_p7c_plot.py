"""The plot R7.2 (audit/er1.py plot_svg): standard library only, three panels, deterministic, labels that do not sit on each other, the validated colours."""
import copy
import re
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import pytest

from audit import er1


def _m(cr, ce, d_t, cr_null=None, ce_null=None, ok=True):
    defined = lambda v: {"status": "defined", "value": v, "reason": ""}  # noqa: E731
    undefined = {"status": "undefined", "value": None, "reason": "R2_theta_tilde(before) = -0.283 <= 0"}
    return {
        "cr": defined(cr), "ce": defined(ce) if ok else undefined, "delta_r2_theta_tilde": d_t,
        "cr_null": defined(cr if cr_null is None else cr_null), "ce_null": defined(ce if ce_null is None else ce_null),
    }  # fmt: skip


def info_of(ok=True, n_cloud=100):
    rows = []
    spec = [("GRL_l0.01_ds02_s0", "grl", 0.01), ("GRL_l0.1_ds02_s0", "grl", 0.1), ("GRL_l0.3_ds02_s0", "grl", 0.3), ("GRL_l1_ds02_s0", "grl", 1.0), ("GRL_l3_ds02_s0", "grl", 3.0),
            ("F4_ds02_s0", "f4", 10.0), ("REGN_ds02_s0", "regime", None), ("LEACE", "leace", None)]  # fmt: skip
    for i, (rid, kind, lam) in enumerate(spec):
        rows.append({"id": rid, "kind": kind, "family": er1.FAMILY_OF[kind], "lambda": lam, "label": rid, "groups": {"eval": _m(0.1 * i, 0.05 * i, -0.02 * i, ok=ok)}})
    cloud = {"cr": [0.05 + 0.001 * i for i in range(n_cloud)], "delta_r2_theta_tilde": [-0.1 + 0.001 * i for i in range(n_cloud)]}
    return {"rows": rows, "seed_spread": {"eval": {"w": 0.02, "theta_tilde": 0.04}}, "control": {"k": n_cloud, "draws": cloud}}


def parse(svg):
    return ET.fromstring(svg)


def texts(root, fill=None):
    return ["".join(t.itertext()) for t in root.iter("{http://www.w3.org/2000/svg}text") if fill is None or t.get("fill") == fill]


def test_svg_is_well_formed_and_has_three_panels_and_a_legend():
    root = parse(er1.plot_svg(info_of()))
    t = texts(root)
    assert any(s.startswith("A. CR against CE") for s in t) and any(s.startswith("B. CR_null against CE_null") for s in t) and any(s.startswith("C. CR against change") for s in t)
    assert any("GRL lambda" in s for s in t) and any("F4" in s for s in t) and any("random-concept LEACE, 100 draws" in s for s in t) and any("seed spread" in s for s in t)
    assert any("Fc was not erased" in s for s in t)


def test_every_row_has_a_label_in_each_panel_with_points():
    t = texts(parse(er1.plot_svg(info_of())), fill=er1.INK)  # the labels of the points (the tick labels have another colour)
    for label in ("0.01", "0.1", "0.3", "1", "3", "F4", "REGN", "LEACE"):
        assert t.count(label) == 3, label  # panels A, B and C


def test_panel_a_says_why_it_is_empty():
    svg = er1.plot_svg(info_of(ok=False))
    t = texts(parse(svg))
    assert texts(parse(svg), fill=er1.INK).count("F4") == 2  # only panels B and C have points
    assert "No point: CE (or CR) is undefined for all rows." in t and any("R2_theta_tilde(before) = -0.283 <= 0" in s for s in t)
    assert any("not a finding about erasure" in s for s in t)


def test_the_cloud_has_one_grey_point_per_draw():
    svg = er1.plot_svg(info_of(n_cloud=100))
    assert svg.count(f'fill="{er1.CLOUD}" fill-opacity="0.8"') == 100


def test_the_output_is_deterministic_and_has_no_nan():
    a, b = er1.plot_svg(info_of()), er1.plot_svg(copy.deepcopy(info_of()))
    assert a == b and "nan" not in a.lower() and "inf" not in a.lower().replace("info", "")


def test_the_colours_are_the_validated_slots_of_the_reference_palette():
    assert er1.FAMILY_COLOR == {"GRL": "#2a78d6", "REGN": "#eb6834", "LEACE": "#1baf7a"}  # slots 1 to 3: validated for scatter (all pairs, light mode)
    assert len(set(er1.FAMILY_COLOR.values())) == 3 and er1.FAMILY_OF == {"grl": "GRL", "f4": "GRL", "regime": "REGN", "leace": "LEACE"}


def test_each_kind_has_its_own_marker_shape():
    svg = er1.plot_svg(info_of())
    assert "<circle" in svg and "<polygon" in svg and "<rect" in svg
    assert er1._marker("grl", 0, 0, "#000").startswith("<circle") and er1._marker("regime", 0, 0, "#000").startswith("<rect")
    assert er1._marker("f4", 0, 0, "#000").count(",") == 4 and er1._marker("leace", 0, 0, "#000").count(",") == 3  # four and three corners
    assert er1._marker("f4", 0, 0, "#000") != er1._marker("leace", 0, 0, "#000")


def test_labels_of_two_points_at_the_same_place_do_not_overlap():
    placed = [(95, 95, 18, 18)]
    a = er1._label(100, 100, "0.01", placed, (0, 0, 400, 300))
    b = er1._label(100, 100, "REGN", placed, (0, 0, 400, 300))
    assert a != b
    ra, rb = placed[1], placed[2]
    assert not (ra[0] < rb[0] + rb[2] and rb[0] < ra[0] + ra[2] and ra[1] < rb[1] + rb[3] and rb[1] < ra[1] + ra[3])


def test_a_label_stays_inside_the_panel():
    placed = []
    s = er1._label(395, 295, "LEACE", placed, (0, 0, 400, 300))
    x = float(re.search(r'x="([-0-9.]+)"', s).group(1))
    assert x + 6.8 * 5 <= 401 and x >= 0


@pytest.mark.parametrize("lo,hi,expect", [(0.0, 1.0, [0, 0.2, 0.4, 0.6, 0.8, 1.0]), (-1.0, 1.0, [-1, -0.5, 0, 0.5, 1]), (0.0, 0.0, None)])
def test_ticks(lo, hi, expect):
    t = er1._ticks(lo, hi)
    if expect is None:
        assert len(t) >= 2
    else:
        assert t == pytest.approx(expect)
    assert all(a < b for a, b in zip(t, t[1:]))


def test_text_is_escaped():
    out = "\n".join(er1._panel(0, 0, 100, 100, "a < b & c", "x", "y", [], empty=["1 < 2 & 3"]))
    ET.fromstring(f'<svg xmlns="http://www.w3.org/2000/svg">{out}</svg>')
    assert "&lt;" in out and "&amp;" in out
