from src.data.labels import parse_filename


def test_letter_marker_is_a_take():
    p = parse_filename("abiria (a) - passenger.mp4")
    assert p.headword == "abiria"
    assert p.gloss == "passenger"
    assert p.class_key == "abiria|"
    assert p.take_marker == "a"


def test_numeric_sense_is_a_separate_class():
    a = parse_filename("kaa (1a) - sit.mp4")
    b = parse_filename("kaa (2a) - crab.mp4")
    assert a.class_key == "kaa|1"
    assert b.class_key == "kaa|2"
    assert a.class_key != b.class_key
    assert a.take_marker == "a"


def test_alphabet_variants():
    for name in ("A a.mp4", "K k - K k.mp4", "T t .mp4", "Y y - Yy.mp4"):
        p = parse_filename(name)
        assert p.group == "alphabet", name
        assert p.headword in "AKTY"


def test_sign_key_preserves_marker_distinction():
    a = parse_filename("ngumu (a) - hard.mp4")
    b = parse_filename("ngumu (b) - hard.mp4")
    assert a.class_key == b.class_key          # word-level demo grouping
    assert a.sign_key != b.sign_key            # spec: different signs
    assert a.sign_id != b.sign_id


def test_missing_separator_keeps_stem():
    p = parse_filename("Alhamdulillah.mp4")
    assert p.headword == "Alhamdulillah"
    assert p.gloss == ""


def test_whitespace_normalized():
    p = parse_filename("  taa;   kandili (a)  -  Lamp; lantern .mp4")
    assert "  " not in p.headword
    assert p.headword.startswith("taa; kandili")
