"""The Modal deploy settings: sizes come from environment variables, with safe defaults."""
import pytest

from deploy.modal_app import resources


def test_pictures_default_to_2_cores_and_4_gib():
    assert resources({}) == {"image_provider": "sd-turbo", "cpu": 2.0, "memory": 4096, "scaledown_window": 60}


def test_text_only_defaults_to_half_a_core_and_1_gib():
    size = resources({"IMAGE_PROVIDER": "none"})
    assert (size["image_provider"], size["cpu"], size["memory"]) == ("none", 0.5, 1024)


def test_environment_variables_override_the_defaults():
    size = resources({"MODAL_CPU": "1.5", "MODAL_MEMORY_MIB": "3072", "MODAL_SCALEDOWN_SECONDS": "30"})
    assert (size["cpu"], size["memory"], size["scaledown_window"]) == (1.5, 3072, 30)


def test_providers_that_cannot_run_on_modal_are_rejected():
    # "hf" needs paid HF credits and "local" a GPU; failing at deploy beats a broken live app.
    with pytest.raises(ValueError, match="sd-turbo or none"):
        resources({"IMAGE_PROVIDER": "hf"})
