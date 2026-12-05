"""Fast unit tests (no full renders). Run: python3 -m pytest -q tests"""
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from rcedit import analyze as AN
from rcedit import audio as A
from rcedit import deliver as DL
from rcedit import plan as PL
from rcedit.overlay import SAFE, OverlayTrack, render_text


def click_track(bpm=96, dur=20, sr=A.SR_A):
    y = np.zeros(int(dur * sr), np.float32)
    beat = 60 / bpm
    for i in range(int(dur / beat)):
        s = int(i * beat * sr)
        n = np.random.default_rng(i).normal(0, 1, 600) * np.exp(-np.arange(600) / 120)
        y[s:s + 600] += n.astype(np.float32) * (1.0 if i % 4 == 0 else 0.6)
    return y


def test_tempo_and_beats():
    y = click_track(96)
    env = A.onset_envelope(y)
    bpm = A.estimate_tempo(env)
    assert abs(bpm - 96) < 2.5
    beats = A.track_beats(env, bpm)
    ib = np.diff(beats)
    assert abs(np.median(ib) - 60 / 96) < 0.03


def test_subject_box_flatlay():
    im = np.full((200, 160, 3), 220, np.uint8)
    im[50:150, 40:120] = (40, 60, 120)
    box, mask = AN.subject_box(im)
    assert box[0] == pytest.approx(0.25, abs=0.05) and box[2] == pytest.approx(0.75, abs=0.05)
    assert box[1] == pytest.approx(0.25, abs=0.05) and box[3] == pytest.approx(0.75, abs=0.05)


def test_chroma_offset_detects_vhs_fringe():
    rng = np.random.default_rng(0)
    base = (rng.random((128, 128)) > 0.5).astype(np.float32) * 255
    rgb = np.stack([np.roll(base, -2, 1), base, np.roll(base, 2, 1)], -1)
    assert AN.chroma_offset(rgb) == 4.0


def test_text_render_and_safe_zone():
    im = render_text("Remember when ads were cool?", "poster")
    assert im.width <= 1000 and im.height > 100
    tr = OverlayTrack([{"type": "text", "text": "Shop the rack", "style": "stamp", "start": 0, "dur": 1, "pos": "lower"}])
    box = tr.text_boxes()[0]["box"]
    assert box[1] >= SAFE["top"] - 140 and box[3] <= SAFE["bottom"] + 60
    frames = list(tr.frames(3))
    assert len(frames[0]) == 1080 * 1920 * 4


def _clip(path, tags, kind="image", w=1600, h=2000, box=(0.2, 0.2, 0.8, 0.8)):
    return {"path": path, "kind": kind, "tags": tags, "width": w, "height": h, "subject_box": list(box),
            "sharpness": 50.0, "duration": 6.0, "has_audio": False}


def test_planner_beats_flaw_and_product(tmp_path):
    clips = [_clip("/x/hero_ringer-tee.jpg", ["hero", "product"]), _clip("/x/flaw_cuff.jpg", ["flaw"]),
             _clip("/x/model-maya_a.jpg", ["model:maya"], box=(0.3, 0.1, 0.7, 0.9)),
             _clip("/x/model-leo_a.jpg", ["model:leo"], box=(0.3, 0.1, 0.7, 0.9)),
             _clip("/x/product_jacket.jpg", ["product"], w=2400, h=1600, box=(0.05, 0.1, 0.95, 0.9))]
    preset = PL.load_preset("90s-commercial")
    preset["music"] = {"track": "rc-boombap-90"}
    brief = {"idea": "t", "product": "Ringer Tee", "texts": {"hook": "Hi", "lines": ["a"], "cta": "Shop"}}
    tl = PL.build_timeline(clips, preset, brief, tmp_path)
    beats = np.array(tl["music_meta"]["beats_used"])
    starts = np.cumsum([0] + [s["dur"] for s in tl["shots"]])[1:-1]
    assert all(np.min(np.abs(beats - c)) <= 1.5 / 30 for c in starts)          # cuts on beats
    assert any(s["role"] == "flaw" for s in tl["shots"])                         # flaw shown
    flaw = next(s for s in tl["shots"] if s["role"] == "flaw")
    assert flaw["product_true"] and flaw["dur"] >= 1.8
    wide = [s for s in tl["shots"] if s["src"].endswith("product_jacket.jpg")]
    assert all(s["fit"] != "fill" for s in wide)                                 # wide garment never cropped
    label = [o for o in tl["overlays"] if o.get("text", "").startswith("Ringer Tee")]
    assert label, "product label placed"
    mid = label[0]["start"] + 0.1
    lab_shot = next(s for s in tl["shots"] if s["start"] <= mid < s["start"] + s["dur"])
    assert "ringer-tee" in lab_shot["src"]                                       # on the right garment
    assert tl["shots"][0]["dur"] <= 1.5                                          # hook cut


def test_caption_and_fcpxml(tmp_path):
    tl = {"preset": "90s-commercial", "preset_name": "x", "duration": 2.0,
          "brief": {"idea": "Our tee.", "texts": {"hook": "Remember when ads were cool?", "cta": "Shop the rack"}},
          "shots": [{"id": "s00", "src": str(tmp_path / "a.jpg"), "kind": "image", "dur": 2.0, "start": 0}],
          "overlays": [], "audio": {"music": {}}}
    Image.new("RGB", (10, 10)).save(tmp_path / "a.jpg")
    cap = DL.write_caption(tl, {"handle": "@rc"})
    assert "cool?." not in cap and "Shop the rack." in cap and "#republicclothes" in cap
    p = DL.export_fcpxml(tl, tmp_path / "e.fcpxml")
    ET.parse(p)


def test_ghost_volume_keeps_colour_and_projection_is_faithful():
    from rcedit import ghost as G
    g = Image.new("RGBA", (400, 500), (0, 0, 0, 0))
    from PIL import ImageDraw
    ImageDraw.Draw(g).rectangle([60, 40, 340, 470], fill=(176, 58, 36, 255))
    v = G.add_volume(g)
    assert G.fidelity(g, v) < 4.0                       # shading is luminance-only and subtle
    a, b = np.array(g)[250, 200, :3].astype(float), np.array(v)[250, 200, :3].astype(float)
    assert np.allclose(a / a.sum(), b / b.sum(), atol=0.01)   # hue/chromaticity unchanged at the centre
    canvas = Image.new("RGBA", (1080, 1920), (255, 255, 255, 255))
    l, r, _ = G.project(g, 0, 0, 1.0, 540, 900, canvas)
    assert abs((r - l) - 400) < 1                        # no distortion when facing the camera
    l2, r2, _ = G.project(g, 60, 0, 1.0, 540, 900, canvas.copy())
    assert (r2 - l2) < 0.6 * 400                         # foreshortened when turned
    yaws = G.yaw_track("turntable", 6.0, True)
    assert yaws.max() >= 355 and abs(yaws[0]) < 7       # full real-pixel turn front -> back -> front


def test_turn_retime_and_edge_refine():
    from rcedit import ghost_video as GV
    # descriptor sequence whose change per frame is uneven -> retimed positions even out visual change
    D = np.cumsum(np.concatenate([np.full(20, 1.0), np.full(20, 4.0)]))[:, None, None] * np.ones((1, 4, 4))
    pos = GV._retime(D, 0, 39, 40)
    assert pos[0] == 0 and np.all(np.diff(pos) > 0)
    assert np.diff(pos)[:5].mean() > np.diff(pos)[-5:].mean()  # slow part sampled faster, fast part slower
    rgb = np.zeros((60, 60, 3), np.uint8); rgb[:] = (220, 220, 220); rgb[15:45, 15:45] = (20, 40, 160)
    a = np.zeros((60, 60), np.float32); a[15:45, 15:45] = 1; a[14, 15:45] = 0.5  # soft edge over the wall colour
    out, a2 = GV.refine_edge(rgb, a)
    assert a2[30, 30] == 1 and a2[0, 0] == 0
    assert out[14, 30, 2] > 100  # edge pixel recoloured toward the garment blue, not the grey wall


@pytest.mark.skipif(__import__("os").environ.get("RC_SLOW") != "1", reason="slow end-to-end; RC_SLOW=1")
def test_turn_analyzer_end_to_end(tmp_path):
    pytest.importorskip("rembg")
    from rcedit.demo import turn_video
    from rcedit.ghost_video import analyze_turn
    spin = analyze_turn(turn_video(tmp_path / "spin.mp4", "spin"), tmp_path / "a")
    assert spin["motion"] == "spin" and spin["angle_coverage"] == "full 360°"
    assert 3.5 < spin["loop"]["length"] < 6.5
    swing = analyze_turn(turn_video(tmp_path / "swing.mp4", "swing"), tmp_path / "b")
    assert swing["motion"] == "swing" and abs(swing["loop"]["length"] - 3.4) < 0.25


def test_memes_expand_split_and_product_truth():
    from rcedit import memes as M
    tl = {"shots": [
        {"id": "s00", "kind": "video", "src": "a.mp4", "start": 0.0, "dur": 4.0, "in": 1.0, "role": "talk",
         "keep_audio": True},
        {"id": "s01", "kind": "video", "src": "p.mp4", "start": 4.0, "dur": 2.0, "in": 0.0, "role": "product",
         "product_true": True}],
        "overlays": [{"type": "text", "style": "caption", "text": "hi there", "start": 4.0, "dur": 1.5,
                      "xy": [0.5, 0.15]}],
        "audio": {"music": None, "sfx": []},
        "memes": [{"id": "fail", "t": 1.0}, {"id": "holy-grail", "t": 4.2}]}
    assert M.expand(tl) == 2
    talk = [s for s in tl["shots"] if s["role"] == "talk"]
    assert len(talk) == 3 and abs(sum(s["dur"] for s in talk) - 4.0) < 1e-3
    mid = talk[1]
    assert "hue=s=0" in mid["grade_extra"] and abs(mid["in"] - 2.0) < 1e-3  # source in-point follows the split
    prod = [s for s in tl["shots"] if s["role"] == "product"]
    assert all("grade_extra" not in s and s.get("punch", 1.0) == 1.0 for s in prod)  # product truth
    names = {x["name"] for x in tl["audio"]["sfx"]}
    assert {"sad-trombone", "angel-choir"} <= names
    cap = next(o for o in tl["overlays"] if o.get("style") == "caption")
    assert cap["dur"] < 0.3  # caption stepped aside for the meme caption
    assert M.expand(tl) == 0  # idempotent
    M.strip(tl)
    assert not any("meme" in x for x in tl["audio"]["sfx"]) and cap["dur"] == 1.5
