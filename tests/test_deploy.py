"""The Modal deploy settings: sizes come from environment variables, with safe defaults."""
import importlib

import modal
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


@pytest.mark.parametrize("provider", ["none", "sd-turbo"])
def test_the_container_runs_with_the_image_provider_that_chose_its_size(provider, monkeypatch):
    import deploy.modal_app
    from app import config

    # Record what the deploy script bakes into the image, as Modal would receive it.
    baked = {}
    original_env = modal.Image.env

    def recording_env(self, variables):
        baked.update(variables)
        return original_env(self, variables)

    monkeypatch.setattr(modal.Image, "env", recording_env)
    monkeypatch.setenv("IMAGE_PROVIDER", provider)
    module = importlib.reload(deploy.modal_app)
    assert baked["IMAGE_PROVIDER"] == module.SIZE["image_provider"] == provider

    # Inside the container the app reads that variable: text only must mean no image model.
    try:
        importlib.reload(config)
        assert config.IMAGES_ENABLED is (provider != "none")
    finally:
        monkeypatch.delenv("IMAGE_PROVIDER")
        importlib.reload(config)
        importlib.reload(deploy.modal_app)

