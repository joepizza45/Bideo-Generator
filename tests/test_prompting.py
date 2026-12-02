import pytest

from bideo.prompting import CAMERAS, I2V_DEFAULT, STYLES, _clean_llm_output, enhance, smart_enhance


def test_smart_adds_camera_style_and_realism():
    out = smart_enhance("a fox running through snow", "nature", "tracking", "t2v")
    assert out.startswith("A fox running through snow.")
    assert CAMERAS["tracking"]["text"] in out
    assert STYLES["nature"]["text"] in out
    assert "Photorealistic" in out


def test_smart_respects_user_camera_language():
    out = smart_enhance("drone shot over a city at night", "none", "auto", "t2v")
    assert "Smooth, steady camera movement" not in out


def test_smart_i2v_without_prompt():
    assert smart_enhance("", "none", "auto", "i2v").startswith(I2V_DEFAULT)


def test_long_prompts_get_light_touch():
    long = " ".join(["word"] * 120)
    out = smart_enhance(long, "none", "auto", "t2v")
    assert out.endswith("Photorealistic, natural motion.")


def test_enhance_off_keeps_prompt():
    text, used = enhance("  a  boat  ", "cinematic", "orbit", "t2v", "off")
    assert (text, used) == ("A boat.", "off")


def test_enhance_ai_falls_back_to_smart(monkeypatch):
    import bideo.prompting as P

    class Broken:
        def enhance(self, *a):
            raise RuntimeError("no model")

    monkeypatch.setattr(P, "_llm", Broken())
    text, used = enhance("a boat", "cinematic", "auto", "t2v", "ai")
    assert used == "smart" and "Photorealistic" in text


def test_clean_llm_output():
    raw = 'Here is the rewritten prompt:\n"A weathered fishing boat rocks gently on a calm harbor at dawn while gulls circle overhead and mist drifts."'
    assert _clean_llm_output(raw).startswith("A weathered fishing boat")
    with pytest.raises(ValueError):
        _clean_llm_output("Too short.")
