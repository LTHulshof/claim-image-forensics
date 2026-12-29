import weakref

from forensics import ui
from forensics.registry import Loaded, Settings


class Model:
    pass


class Factory:
    def __init__(self):
        self.calls = []
        self.alive = []         # weak references to every model built so far

    def __call__(self, key, settings):
        self.calls.append((key, settings.probe_patch_batch_size))
        alive_at_load = [ref for ref in self.alive if ref() is not None]
        model = Model()
        model.alive_at_load = len(alive_at_load)
        self.alive.append(weakref.ref(model))
        return Loaded(model)


def test_same_settings_reuse_the_loaded_model():
    cache, factory = ui.ModelCache(), Factory()
    first = cache("f", "probe", Settings(), factory)
    second = cache("f", "probe", Settings(), factory)
    assert first is second and len(factory.calls) == 1


def test_new_settings_free_the_old_model_before_loading():
    cache, factory = ui.ModelCache(), Factory()
    cache("f", "probe", Settings(probe_patch_batch_size=8), factory)
    loaded = cache("f", "probe", Settings(probe_patch_batch_size=1), factory)
    assert factory.calls == [("probe", 8), ("probe", 1)]
    assert loaded.detector.alive_at_load == 0          # never two copies in memory
    assert sum(ref() is not None for ref in factory.alive) == 1


def test_each_model_key_has_its_own_slot():
    cache, factory = ui.ModelCache(), Factory()
    probe = cache("f", "probe", Settings(), factory)
    dinolizer = cache("f", "dinolizer", Settings(), factory)
    assert cache("f", "probe", Settings(), factory) is probe
    assert cache("f", "dinolizer", Settings(), factory) is dinolizer
    assert len(factory.calls) == 2


def test_settings_changed_after_loading_do_not_fool_the_cache():
    cache, factory = ui.ModelCache(), Factory()
    settings = Settings()
    cache("f", "probe", settings, factory)
    settings.device = "cuda"                             # Settings is mutable; the cache keeps a copy
    cache("f", "probe", settings, factory)
    assert len(factory.calls) == 2


def test_clear_drops_every_model():
    cache, factory = ui.ModelCache(), Factory()
    cache("f", "probe", Settings(), factory)
    cache.clear()
    assert all(ref() is None for ref in factory.alive)
    cache("f", "probe", Settings(), factory)
    assert len(factory.calls) == 2
