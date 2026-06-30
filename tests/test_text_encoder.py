import math


def test_hashing_text_encoder_returns_512_normalized_dimensions():
    from agentic_ev.text_encoder import HashingTextEncoder

    encoder = HashingTextEncoder(dim=512, version="unit")

    first = encoder.encode("The same text twice.")
    second = encoder.encode("The same text twice.")

    assert first.values == second.values
    assert first.cache_key == second.cache_key
    assert first.dim == 512
    assert math.isclose(sum(value * value for value in first.values), 1.0)


def test_project_to_dimension_is_deterministic_and_normalized():
    from agentic_ev.text_encoder import project_to_dimension

    source = [float(index + 1) for index in range(768)]
    first = project_to_dimension(source, output_dim=512, seed=17)
    second = project_to_dimension(source, output_dim=512, seed=17)

    assert first == second
    assert len(first) == 512
    assert math.isclose(sum(value * value for value in first), 1.0)
