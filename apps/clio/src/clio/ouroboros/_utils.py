import importlib
import inspect
import pkgutil

from clio.ouroboros import scouts


def get_scouts() -> list[scouts.Scout]:
    instances = []
    for info in pkgutil.iter_modules(scouts.__path__):
        if info.name.startswith("_"):
            continue
        module = importlib.import_module(f"{scouts.__name__}.{info.name}")
        for _, cls in inspect.getmembers(module, inspect.isclass):
            if cls.__module__ == module.__name__ and issubclass(cls, scouts.Scout):
                instances.append(cls())
    return instances
