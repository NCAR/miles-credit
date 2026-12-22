"""Reading and describing CREDIT run configs.

Each module here owns one concern, so this package never turns into a second ``credit.parser``:

loading
    ``load_config`` turns a YAML file into a dict. It only parses: no defaults, no validation,
    no ``$VAR`` expansion, so every entry point sees exactly what the user wrote.

Defaults and validation belong in their own module per config section (``data``, ``model``,
``trainer``, ...), never in ``loading``.
"""

from credit.config.loading import ConfigError, load_config

__all__ = ["ConfigError", "load_config"]
