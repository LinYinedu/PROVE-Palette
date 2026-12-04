from prove_palette.color import diagnose_color


SHARMA_CIEDE2000_CASES = [
    ((50.0, 2.6772, -79.7751), (50.0, 0.0, -82.7485), 2.0425),
    ((50.0, 3.1571, -77.2803), (50.0, 0.0, -82.7485), 2.8615),
    ((50.0, 2.8361, -74.0200), (50.0, 0.0, -82.7485), 3.4412),
    ((50.0, -1.3802, -84.2814), (50.0, 0.0, -82.7485), 1.0000),
    ((50.0, -1.1848, -84.8006), (50.0, 0.0, -82.7485), 1.0000),
]


def test_identity_has_zero_delta_and_stable_directions() -> None:
    result = diagnose_color((50.0, 20.0, -30.0), (50.0, 20.0, -30.0))
    assert result.delta_e_00 == 0.0
    assert result.lightness_direction == "stable"
    assert result.chroma_direction == "stable"
    assert result.hue_direction == "stable"


def test_diagnosis_is_deterministic() -> None:
    first = diagnose_color((60.0, 10.0, 20.0), (55.0, 8.0, 14.0))
    second = diagnose_color((60.0, 10.0, 20.0), (55.0, 8.0, 14.0))
    assert first == second
    assert first.lightness_direction == "decrease"


def test_ciede2000_against_published_reference_vectors() -> None:
    for reference, observed, expected in SHARMA_CIEDE2000_CASES:
        result = diagnose_color(reference, observed)
        assert abs(result.delta_e_00 - expected) < 5e-5


def test_direction_neutral_threshold_is_one_e_minus_nine() -> None:
    inside = diagnose_color((50.0, 0.0, 0.0), (50.0 + 5e-10, 0.0, 0.0))
    outside = diagnose_color((50.0, 0.0, 0.0), (50.0 + 2e-9, 0.0, 0.0))
    assert inside.lightness_direction == "stable"
    assert outside.lightness_direction == "increase"

    chroma_inside = diagnose_color((50.0, 1.0, 0.0), (50.0, 1.0 + 5e-10, 0.0))
    chroma_outside = diagnose_color((50.0, 1.0, 0.0), (50.0, 1.0 + 2e-9, 0.0))
    assert chroma_inside.chroma_direction == "stable"
    assert chroma_outside.chroma_direction == "increase"
