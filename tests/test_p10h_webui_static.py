"""P10.H, job B (DEC-83): the static front end (serve/webui/static: HTML, CSS, JavaScript).

No browser is used here (none is a dependency of the project: R10). The page is checked by reading it: what its JavaScript is allowed to call, what the files may name, the
structure of the HTML, the contrast of every colour pair (computed from the two blocks of variables in app.css), and that the number formatting of the page agrees with the
Python one (when `node` is installed).
"""
import json
import re
import shutil
import subprocess
from html.parser import HTMLParser
from pathlib import Path

import pytest

from serve.webui import viewmodel as V

ROOT = Path(__file__).resolve().parents[1]
STATIC = ROOT / "serve" / "webui" / "static"
FILES = {p.name: p.read_text(encoding="utf-8") for p in sorted(STATIC.iterdir()) if p.is_file()}
SVG_NS = "http://www.w3.org/2000/svg"


def code_of(js):
    """The JavaScript without its comments (block comments, and line comments that follow a space: a '//' inside a string such as an address is kept)."""
    js = re.sub(r"/\*.*?\*/", "", js, flags=re.S)
    return re.sub(r"(?m)(^|\s)//.*$", "", js)


# ---------------------------------------------------------------------------------------------- what the JavaScript may call
FORBIDDEN = ["innerHTML", "outerHTML", "insertAdjacentHTML", "document.write", "eval(", "new Function", "Function(", "srcdoc", "javascript:", "setTimeout(\"", "setInterval(\"",
             "createContextualFragment", "DOMParser", "XMLHttpRequest", "WebSocket", "sendBeacon", "importScripts", "localStorage", "sessionStorage", "document.cookie"]


def test_the_javascript_never_puts_text_in_as_markup():
    code = code_of(FILES["app.js"])
    for token in FORBIDDEN:
        assert token not in code, token
    assert "createTextNode" in code and "setAttribute" in code and ".append(" in code  # text goes in as text
    assert not re.search(r"\.on\w+\s*=", code)  # no handler by property; addEventListener only
    assert not re.search(r"\bstyle\s*:", code) and 'setAttribute("style"' not in code  # a style attribute is blocked by the page's policy
    assert 'k === "style"' in code and "/^on/i" in code  # the builder refuses a style or an on* attribute


def test_the_page_only_sends_get_requests_to_its_own_server():
    code = code_of(FILES["app.js"])
    fetches = re.findall(r"fetch\(([^)]*)\)", code)
    assert fetches and all("method" not in f and "body" not in f for f in fetches)
    assert re.findall(r'"(/api/[^"]*)"', code) == ["/api/assurance", "/api/fleet", "/api/aircraft/", "/api/fleet"]


def test_no_file_names_an_address_that_leaves_the_machine():
    for name, text in FILES.items():
        for url in re.findall(r"https?://[^\s\"')]+", text):
            assert url == SVG_NS, (name, url)  # the namespace of SVG is a name, not an address that is fetched
    for name, text in FILES.items():
        assert "//cdn" not in text and "@import" not in text and "url(" not in text.replace("data:image", "") or name == "index.html", name


def test_the_front_end_is_small_and_has_no_build_step():
    total = sum(len(t.encode("utf-8")) for t in FILES.values())
    assert total < 60_000, total  # the brief: about 60 KB of HTML, CSS and JavaScript
    assert set(FILES) == {"app.css", "app.js", "index.html"}
    assert not (ROOT / "package.json").exists() and not list(STATIC.glob("*.map")) and not list(STATIC.glob("*.min.*"))



def svg_attribute_objects(code):
    """The text of the attribute object of every sv("svg", {...}) call, with its braces matched (a template string such as `${W}` has braces inside)."""
    out = []
    for m in re.finditer(r'sv\("svg", \{', code):
        depth, i = 1, m.end()
        while depth and i < len(code):
            depth += {"{": 1, "}": -1}.get(code[i], 0)
            i += 1
        out.append(code[m.end() : i - 1])
    return out


# ---------------------------------------------------------------------------------------------- the HTML
class Page(HTMLParser):
    def __init__(self):
        super().__init__()
        self.tags, self.attrs, self.stack = [], [], []
        self.text = ""

    def handle_starttag(self, tag, attrs):
        self.tags.append(tag)
        self.attrs.append((tag, dict(attrs)))
        self.stack.append(tag)

    def handle_endtag(self, tag):
        if tag in self.stack:
            while self.stack and self.stack.pop() != tag:
                pass


def parsed():
    p = Page()
    p.feed(FILES["index.html"])
    return p


def test_the_html_has_the_landmarks_the_language_and_a_skip_link():
    p = parsed()
    attrs = {t: a for t, a in p.attrs}
    assert attrs["html"]["lang"] == "en" and "viewport" in str(p.attrs) and 'name="color-scheme"' in FILES["index.html"]
    for tag in ("header", "nav", "main", "footer"):
        assert p.tags.count(tag) == 1, tag
    assert attrs["nav"].get("aria-label") and attrs["main"]["id"] == "main" and attrs["main"]["tabindex"] == "-1"
    first_a = next(a for t, a in p.attrs if t == "a")
    assert first_a["class"] == "skip" and first_a["href"] == "#main"
    assert FILES["index.html"].count("<title>") == 1 and p.tags.count("h1") == 0  # the one h1 of a screen is drawn by the script (next test)


def test_every_screen_the_script_draws_has_exactly_one_h1():
    js = code_of(FILES["app.js"])
    funcs = dict(re.findall(r"\nfunction (render\w+)\(v\) \{(.*?)\n\}\n", js, flags=re.S))
    assert set(funcs) == {"renderFleet", "renderAircraft", "renderAssurance", "renderError"}
    assert funcs["renderFleet"].count('"h1"') == 2 and 'el("h1", { class: "display" }, v.empty.title)' in funcs["renderFleet"]  # the empty screen returns before the other
    assert funcs["renderAircraft"].count('"h1"') == 1 and funcs["renderAssurance"].count('"h1"') == 1 and funcs["renderError"].count('"h1"') == 1
    assert "h2" in funcs["renderAircraft"] or "card(" in funcs["renderAircraft"]  # sections have their headings under it


def test_there_is_no_inline_style_or_inline_script_and_the_only_script_is_the_file():
    html = FILES["index.html"]
    assert "<style" not in html and not re.search(r"\sstyle\s*=", html) and not re.search(r"\son\w+\s*=", html)
    scripts = re.findall(r"<script\b[^>]*>", html)
    assert scripts == ['<script src="/static/app.js">']  # the data block (type application/json) is put in by the server in place of <!--BOOT-->
    assert html.count("<!--BOOT-->") == 1 and 'rel="stylesheet" href="/static/app.css"' in html


def test_every_image_and_svg_has_a_text_alternative_or_is_hidden_from_assistive_technology():
    p = parsed()
    for tag, a in p.attrs:
        if tag in ("img", "svg"):
            assert a.get("aria-hidden") == "true" or a.get("role") == "img" and a.get("aria-label") or a.get("aria-label"), (tag, a)
    code = code_of(FILES["app.js"])
    calls = svg_attribute_objects(code)
    assert len(calls) == 10  # the state icon, the small history, the sensor chart, the history chart, the dot of a flight chip, the icon of the audit verdict, and (DEC-84) the aircraft of a card, the picture of a panel, the dial, the badge of an assurance card
    for attrs in calls:
        assert '"aria-hidden": "true"' in attrs or ('role: "img"' in attrs and "aria-label" in attrs), attrs
    # a chart box is the labelled image when its svg is hidden from the reader
    assert 'role: "img", "aria-label": c.aria' in code and "aria-label\": label" in code and "aria-label\": h.aria" in code and "aria-label\": t.bar.aria" in code


def test_every_chart_has_a_table_behind_a_disclosure_and_a_phase_name_in_text():
    code = code_of(FILES["app.js"])
    assert code.count("ui.show_numbers") >= 2 and "disclosure(" in code and "table(c.table_head, c.table" in code and "table({ flight:" in code
    assert 'textEl(x0 + 4, 16, p.phase, "cap")' in code  # a phase is named in words, not by colour
    assert "aria-live" in FILES["index.html"] and 'role="status"' in FILES["index.html"] and "<dialog" in FILES["index.html"] and "aria-labelledby" in FILES["index.html"]


def test_the_refresh_is_every_15_seconds_only_while_the_tab_is_visible_and_changes_nothing_when_nothing_changed():
    code = code_of(FILES["app.js"])
    assert "REFRESH_MS = 15000" in code and "document.hidden" in code and "visibilitychange" in code and "hashchange" in code
    assert "lastJson[r.key] !== s" in code and "if (force || changed)" in code  # no repaint, so no jump, when the data are the same
    assert "openKeys" in code and "details[open]" in code  # a disclosure that was open stays open


def test_the_first_view_is_painted_from_the_page_without_a_wait():
    code = code_of(FILES["app.js"])
    assert 'JSON.parse(document.getElementById("boot").textContent)' in code and "paint(boot.view, r)" in code
    assert 'class="skeleton"' in FILES["index.html"] and "spinner" not in FILES["index.html"].lower() + re.sub(r"/\*.*?\*/", "", FILES["app.css"], flags=re.S).lower()


# ---------------------------------------------------------------------------------------------- the CSS: contrast, motion, targets, glass, fonts
def hexes(block):
    return {m.group(1): m.group(2).upper() for m in re.finditer(r"--([\w-]+):\s*(#[0-9A-Fa-f]{6})\b", block)}


def themes():
    css = FILES["app.css"]
    light = css[css.index(":root{") : css.index("@media (prefers-color-scheme:dark)")]
    dark = css[css.index("@media (prefers-color-scheme:dark)") :]
    dark = dark[: dark.index("}}")]
    return hexes(light), hexes(dark)


def lum(h):
    def lin(c):
        c /= 255
        return c / 12.92 if c <= 0.03928 else ((c + 0.055) / 1.055) ** 2.4
    r, g, b = (int(h[i : i + 2], 16) for i in (1, 3, 5))
    return 0.2126 * lin(r) + 0.7152 * lin(g) + 0.0722 * lin(b)


def ratio(a, b):
    la, lb = lum(a), lum(b)
    return (max(la, lb) + 0.05) / (min(la, lb) + 0.05)


def mix(a, b, t):
    return "#" + "".join(f"{round(int(a[i:i + 2], 16) * t + int(b[i:i + 2], 16) * (1 - t)):02X}" for i in (1, 3, 5))


@pytest.mark.parametrize("which", [0, 1], ids=["light", "dark"])
def test_every_text_pair_is_4_5_to_1_and_every_icon_and_mark_3_to_1_in_both_themes(which):
    t = themes()[which]
    for need in ("bg", "card", "label", "label2", "label3", "link", "btn", "btn-text", "accent", "c-attention", "c-caution", "c-noflag", "c-neutral", "c-ok", "seg-a", "seg-b", "seg-c"):
        assert need in t, need
    for text in ("label", "label2", "label3", "link"):
        for ground in ("card", "bg"):
            assert ratio(t[text], t[ground]) >= 4.5, (text, ground, ratio(t[text], t[ground]))
    assert ratio(t["btn-text"], t["btn"]) >= 4.5, "text on a button"
    for icon in ("accent", "c-attention", "c-caution", "c-noflag", "c-neutral", "c-ok", "seg-a", "seg-b", "seg-c", "trace"):
        assert ratio(t[icon], t["card"]) >= 3.0, (icon, "on a card")
    for icon in ("c-attention", "c-caution", "c-noflag", "c-neutral"):
        assert ratio(t[icon], t["bg"]) >= 3.0, (icon, "on the page")
        assert ratio(t[icon], mix(t[icon], t["card"], 0.18)) >= 3.0, (icon, "on its own pill")  # the pill is an 18% tint of the icon colour
        assert ratio(t["label"], mix(t[icon], t["card"], 0.18)) >= 4.5, (icon, "the label on its pill")
    assert ratio(t["label"], t["seg-on"]) >= 4.5  # the label of the selected segment of the top bar
    assert ratio(t["seg-on"], t["card"]) >= 1.0 and t["seg-on"] != t["card"] or which == 0  # in the dark theme the selected segment is not the colour of a card (it was invisible)
    assert ratio(t["card"], t["label"]) >= 4.5  # the tooltip: card colour on label colour
    assert ratio(t["card"], t["c-ok"]) >= 3.0  # the check inside the green circle


def test_the_themes_are_light_and_dark_by_the_system_setting_and_the_palette_is_the_aviation_one_of_dec84():
    light, dark = themes()
    assert light["bg"] == "#EAF1FF" and light["card"] == "#FFFFFF" and dark["bg"] == "#050C20" and dark["card"] == "#0E1A38"  # a sky page and white cards; a night-sky page and navy cards (DEC-84 (a))
    assert light["accent"] == "#0A74FF" and dark["accent"] == "#3D9BFF"
    assert set(light) == set(dark)  # every token is defined in both
    css = FILES["app.css"]
    assert "prefers-color-scheme:dark" in css and "data-theme" not in css  # follows the system; no switch of its own


def test_the_type_is_the_system_font_stack_with_nothing_bundled_and_the_scale_of_the_brief():
    css = FILES["app.css"]
    assert "@font-face" not in css and "url(" not in css and "@import" not in css
    stack = re.search(r"--font:([^;]+);", css).group(1)
    assert stack.startswith('-apple-system,BlinkMacSystemFont,"SF Pro Text","SF Pro Display",system-ui,"Segoe UI",Roboto,"Helvetica Neue",Arial,sans-serif')
    sizes = {round(float(m.group(1)) * (16 if m.group(2) == "rem" else 1)) for m in re.finditer(r"font:\s*\d+\s+([\d.]+)(px|rem)", css)}
    assert min(sizes) == 12 and sizes <= {12, 13, 15, 17, 22, 28, 34, 44}, sizes  # caption 12, footnote 13, subhead 15, body and headline 17, title 28, large title 34 (22 is the lead of an aircraft; 44 is the number in the dial, text of an SVG)
    assert re.search(r"body\{[^}]*font:400 1\.0625rem/1\.375rem", css) and "font-variant-numeric:tabular-nums" in css  # body text 17 px at the default size, never below 16
    assert re.search(r"\.display\{font:800 clamp\(2\.25rem,5vw,3\.5rem\)/1\.05", css)  # the display size of a panel is fluid: 36 to 56 px (DEC-84 (b))


def test_text_follows_the_text_size_that_the_person_set_in_the_browser():
    """Sizes in rem scale with the browser's text-size setting; sizes in px do not. The one exception is the text inside the SVG charts and the dial (their geometry is in pixels;
    each has a text alternative: a table, or the meter's own value text)."""
    css = FILES["app.css"]
    in_px = re.findall(r"([^{}]*)\{[^{}]*font:[^;}]*\d+px[^;}]*[;}]", css)
    assert [sel.strip() for sel in in_px] == [".g-num", ".g-cap", ".cap"], in_px  # all three are text inside an SVG (the dial and the charts)
    assert not re.search(r"font-size:\s*\d+px", css)
    assert "html{-webkit-text-size-adjust:100%}" in css and "font-size:62.5%" not in css  # the root size is the browser's


def test_motion_is_short_and_off_under_reduced_motion_and_nothing_loops_except_the_skeleton():
    css = FILES["app.css"]
    assert "@media (prefers-reduced-motion:reduce){*,*::before,*::after{animation:none!important;transition:none!important}}" in css
    for d in re.findall(r"(?:animation|transition)[^;{}]*?(\d*\.?\d+)s", css):
        assert 0.2 <= float(d) <= 1.6, d  # 200 to 300 ms for a screen and a disclosure; the skeleton pulses (and stops under reduced motion)
    assert css.count("infinite") == 1 and "pulse" in css.split("infinite")[0].splitlines()[-1]
    for name in ("ping", "live"):  # DEC-84 (c): the beacon and the live dot play three times, 4.8 s in all (WCAG 2.2.2: nothing that moves for more than 5 s), and not at all under reduced motion
        assert re.search(rf"animation:{name} 1\.6s ease-out 3[;}}]", css), name


def test_the_glass_is_on_the_navigation_bar_only_and_has_an_opaque_fallback():
    css = FILES["app.css"]
    uses = [m.start() for m in re.finditer(r"backdrop-filter", css)]
    assert uses
    for rule in re.findall(r"([^{}]+)\{[^{}]*backdrop-filter[^{}]*\}", css):
        assert rule.strip().split("{")[-1].strip().endswith(".bar") or rule.strip().endswith(".bar"), rule  # never behind content
    assert "@supports not" in css and "prefers-reduced-transparency:reduce" in css and "prefers-contrast:more" in css


def test_targets_are_44_pixels_and_the_focus_ring_is_two_pixels_for_everything():
    css = FILES["app.css"]
    for sel in (".seg a", ".chip", ".btn", ".linkbtn", ".disc>summary", ".back", ".brand"):
        rule = re.search(re.escape(sel) + r"\{[^}]*\}", css)
        assert rule and re.search(r"min-height:2\.75rem", rule.group(0)), sel  # 2.75 rem = 44 px at the default size, and more when the text is larger
    assert not re.search(r"min-height:44px", css)
    assert re.search(r":focus-visible\{outline:2px solid var\(--accent\)", css)
    rest = css.replace("main{max-width:1200px;margin:0 auto;padding:24px 20px 32px;outline:none}", "").replace(".tile-link:focus-visible{outline:none}", "")
    assert "outline:none" not in rest  # only the programmatic focus of <main> has no ring, and the id link of a fleet card (its ring is drawn round the whole card, next line)
    assert ".tile-link:focus-visible::after{outline:2px solid var(--accent)" in css
    assert re.search(r"\.hit \.hitarea\{fill:transparent\}", css) and 'r: 14' in FILES["app.js"]  # a dot of the history has a 28 px target


def test_the_layout_has_no_fixed_width_that_would_scroll_a_phone_and_the_cards_are_rounded():
    css = FILES["app.css"]
    assert len(re.findall(r"border-radius:2[0-9]px", css)) >= 6 and "@media (max-width:640px)" in css and "minmax(min(100%,380px),1fr)" in css  # cards, tiles, panels and sheets are rounded 20 to 28 px
    assert "overflow-x:auto" in css  # only inside the flight chooser and a table, never on the page
    wide = [m for m in re.findall(r"min-width:([^;}]+)", re.sub(r"minmax\([^)]*\)", "", css)) if m.strip() not in ("0", "4px")]
    assert wide == [], wide  # no min-width that would force a scroll (0 lets a flex child shrink; 4px keeps a tiny meter visible)


# ---------------------------------------------------------------------------------------------- JavaScript and Python format numbers alike
@pytest.mark.skipif(shutil.which("node") is None, reason="node is not installed")
def test_the_number_and_time_formats_of_the_page_are_those_of_the_python_view_models():
    js = FILES["app.js"]
    lines = [ln for ln in js.splitlines() if ln.startswith("const fmtNum =") or ln.startswith("const fmtTime =")]
    assert len(lines) == 2
    cases_n = [0.0, 0.004, 5.456, 9.994, 10.0, 62.64, 99.94, 100.0, 361.4, 2541.3, 28.6, -3.21, 117.7039]
    cases_t = [0, 59, 60, 412, 1499, 3599, 3600, 3725]
    script = "\n".join(lines) + f"\nconsole.log(JSON.stringify([{json.dumps(cases_n)}.map(fmtNum), {json.dumps(cases_t)}.map(fmtTime)]));"
    out = subprocess.run(["node", "-e", script], capture_output=True, text=True, timeout=30)
    assert out.returncode == 0, out.stderr
    got_n, got_t = json.loads(out.stdout)
    assert got_n == [V.fmt_num(v) for v in cases_n] and got_t == [V.fmt_time(t) for t in cases_t]


# ---------------------------------------------------------------------------------------------- the review of /apple-design (DEC-83 (f))
def test_a_fleet_card_is_one_link_named_by_its_aircraft_and_the_link_covers_the_card():
    js, css = code_of(FILES["app.js"]), FILES["app.css"]
    assert 'el("h2", { class: "tile-id" }, el("a", { class: "tile-link", href: c.href }, el("span", { class: "plate" }, c.id)))' in js and 'el("article", { class: "tile s-"' in js
    assert re.search(r"\.tile\{position:relative", css) and '.tile-link::after{content:"";position:absolute;inset:0' in css


def test_each_show_the_numbers_says_which_numbers_to_a_screen_reader():
    js = code_of(FILES["app.js"])
    assert "function disclosure(key, summary, suffix, ...kids)" in js and 'el("span", { class: "vh" }, " " + suffix)' in js
    assert "ui.show_numbers, c.numbers_for" in js and "ui.show_numbers, h.numbers_for" in js


# ---------------------------------------------------------------------------------------------- DEC-84: the aviation look
@pytest.mark.parametrize("which", [0, 1], ids=["light", "dark"])
def test_the_panel_the_sky_and_the_bright_state_colours_keep_the_contrast(which):
    t = themes()[which]
    for need in ("bg-hi", "hero-a", "hero-b", "hero-c", "on-attention", "on-caution", "on-noflag", "on-neutral"):
        assert need in t, need
    for text in ("label", "label2", "link"):
        assert ratio(t[text], t["bg-hi"]) >= 4.5, (text, "on the brightest tone of the sky of the page")  # bare text (the back link, the footer) sits on that sky
    for ground in ("hero-a", "hero-b"):
        assert ratio("#FFFFFF", t[ground]) >= 4.5, ground  # the white text of a panel sits on the dark two thirds of its gradient (hero-c is only where the picture is)
    chip = mix("#020A2D", t["hero-b"], 0.40)  # a state glyph is always inside a dark chip or pill (40 to 55% of #020A2D over the gradient): the lightest of them
    for icon in ("on-attention", "on-caution", "on-noflag", "on-neutral"):
        assert ratio(t[icon], chip) >= 3.0 and ratio(t[icon], "#0A1A3A") >= 4.5, icon  # a state glyph on a panel, and on the dark art of a card
    assert ratio("#FFFFFF", "#0A1F5E") >= 4.5  # the text on the dark art of a fleet card (its darkest gradient stop is #0A1F5E; the pills there are darker still)


def test_no_state_is_green_and_green_means_only_a_stream_that_is_live_or_an_audit_that_passed():
    css = FILES["app.css"]
    rules = re.findall(r"([^{}]+)\{([^{}]*)\}", re.sub(r"/\*.*?\*/", "", css, flags=re.S))
    users = {sel.strip() for sel, body in rules if "--c-ok" in body} - {":root"}  # (the two blocks of tokens define it)
    assert users == {".live-dot", ".v-check"}, users
    for state, colour in (("attention", "attention"), ("caution", "caution"), ("no_flag", "noflag"), ("awaiting", "neutral")):
        assert re.search(rf"\.s-{state}[^{{]*\{{--c:var\(--c-{colour}\);--cb:var\(--on-{colour}\)\}}", css), state  # a colour and a bright colour for each state
    assert "--on-ok" not in css and "c-ok" not in re.search(r"\.s-no_flag[^}]*\}", css).group(0)


def test_the_sprite_is_hidden_and_every_use_in_the_script_has_its_symbol():
    html, js = FILES["index.html"], code_of(FILES["app.js"])
    symbols = set(re.findall(r'<symbol id="([\w-]+)"', html))
    used = set(re.findall(r'href: "#([\w-]+)"', js)) | {m for m in re.findall(r'href: "#" \+ (\w+)', js)}
    assert {"cessna", "i-shield", "i-lens", "i-rule", "i-seal"} <= symbols
    assert re.search(r'<svg class="sprite" width="0" height="0" aria-hidden="true" focusable="false">', html)  # a drawing that no one has to hear
    assert "cessna" in js and all(sym in symbols for sym in re.findall(r'href: "#([\w-]+)"', js))
    assert set(re.findall(r'BADGES = \{(.*?)\};', js, flags=re.S)[0].replace('"', " ").replace(":", " ").replace("[", " ").replace("]", " ").replace(",", " ").split()) >= {"i-shield", "i-lens", "i-rule", "i-seal"}
    for ref in re.findall(r"url\(([^)]*)\)", html.replace("data:image", "")):  # in the page, only a reference inside the same document (a gradient of the drawing)
        assert ref.startswith("#") and ref[1:] in set(re.findall(r'<linearGradient id="([\w-]+)"', html)), ref
    assert "href=\"http" not in html and "xlink:href" not in html


def test_every_phase_has_a_band_colour_in_both_themes_and_the_page_cannot_be_given_a_class_by_a_report():
    css, js = FILES["app.css"], code_of(FILES["app.js"])
    from serve.webui import copy as C
    for key in C.PHASE_NAMES:
        assert f".band.p-{key}{{fill:var(--ph-{key})}}" in css, key
        assert css.count(f"--ph-{key}:") == 2, key  # one value for the light theme and one for the dark
    assert 'String(p.key || "").replace(/[^a-z_]/g, "")' in js  # a phase key from the service becomes letters and underscores only before it is a class name


def test_the_text_of_a_panel_is_white_and_a_panel_is_never_glass():
    css = FILES["app.css"]
    rule = re.search(r"\.panel\{[^}]*\}", css).group(0)
    assert "color:#fff" in rule and "backdrop-filter" not in rule and "var(--hero-a)" in rule and "var(--hero-b)" in rule and "var(--hero-c)" in rule


def test_the_beacon_is_drawn_in_the_colour_of_the_state_and_the_aircraft_and_the_scenes_are_hidden_from_a_screen_reader():
    js = code_of(FILES["app.js"])
    assert re.search(r"\.beacon\{fill:var\(--cb,#fff\)\}", FILES["app.css"]) and "beacon-ring" in FILES["app.css"]
    for fn in ("planeArt", "scene", "gauge"):
        body = re.search(rf"function {fn}\((.*?)\n\}}\n", js, flags=re.S).group(0)
        assert '"aria-hidden": "true"' in body, fn  # the sentence next to a picture says the same in words
    assert 'role: "meter"' in js and '"aria-valuetext": u.score_text' in js  # the dial of "How sure" is a meter with a value in words


def test_a_fleet_card_does_not_clip_its_own_focus_ring():
    """The ring of a fleet card is an outline drawn outside the card (the link covers the card). `overflow:hidden` on the card would cut it off: only the picture area is clipped,
    to the round top corners of the card. (Found with the keyboard in the browser: the first version of the new look had the ring cut off.)"""
    css = FILES["app.css"]
    assert "overflow" not in re.search(r"\.tile\{[^}]*\}", css).group(0)
    assert re.search(r"\.tile-art\{[^}]*overflow:hidden[^}]*border-radius:25px 25px 0 0", css)
