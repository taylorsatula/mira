"""
The process-global configuration singleton and the access layer over it.

`config = initialize_config()` runs at module scope, so the instance exists the
moment anything imports this module, and nothing reloads it: a runtime assignment
to a `config.*` field stays visible to every user and every thread in the process
until restart.

`AppConfig.load()` is the only constructor that yields a usable instance — it
applies the process-environment overrides and then loads the system prompt. A bare
`AppConfig()` never runs `_load_system_prompt()`, so its `.system_prompt` raises
`AttributeError`.

Environment overrides reach exactly three sections. `api` reads the positive
integers in `API_INT_ENVIRONMENT_FIELDS`; `system` reads the strict `0`/`1`
switches in `SYSTEM_FEATURE_FLAG_ENVIRONMENT_FIELDS` plus the strings in
`SYSTEM_STRING_ENVIRONMENT_FIELDS`; `systemone` reads
`SYSTEMONE_STRING_ENVIRONMENT_FIELDS` plus the `local`/`remote` provider. A
variable outside those dicts is never read, so deploy can write it into the env
file indefinitely with no effect on the running process. Parsing is strict on
purpose — anything other than a literal `0`/`1` raises at import, which kills boot
before the POST self-test gate rather than coercing to a meaning the operator did
not choose.

`_load_system_prompt()` reads `config/system_prompt.txt` by path and raises on a
missing or empty-after-strip file, because the prompt is system configuration
rather than an optional feature. The `is_relative_to` and `.txt` suffix checks
above that read cannot fire: the path is a hardcoded join of this file's directory
with a `.txt` literal, so they validate nothing an operator can supply.

`__getattr__` routes any `*_tool`-suffixed name, and any name already cached in
`tool_configs`, to `get_tool_config`; every other unknown name raises
`AttributeError`, so a misspelled tool attribute loses the per-user merge and the
`enabled` gate instead of failing loudly. `get_tool_config` resolves the config
class through `registry.get_or_create`, which fabricates a class carrying only
`enabled=True` for an unregistered name — a typo reads as enabled defaults, never
as an error. Outside a request it returns the global default; inside one it merges
the current user's stored row over that default on every access.

`system_prompt_text`, `as_dict`, `get`, `require`, and `list_available_tool_configs`
have no callers, and the excluded `system_prompt_text` field is always `""` — the
live prompt is the private `_system_prompt`.
"""

import logging
import os
from pathlib import Path
from typing import Any, Dict, List

from pydantic import BaseModel, Field

from config.config import (
    ApiConfig,
    ApiServerConfig,
    AuthConfig,
    CacheConfig,
    DatabaseConfig,
    LtMemoryConfig,
    SystemConfig,
    ScheduledJobsConfig,
    WorkerPoolsConfig,
    MemoryCuratorConfig,
    LatticeConfig,
    SystemOneConfig,
    SidebarDispatcherConfig,
    HeartbeatConfig,
)

from tools.registry import registry


# Adding a flag is a one-line entry here plus the matching SystemConfig field and factory/init
# omission point. Do not pre-register a flag for a subsystem that does not exist yet; add it with
# the subsystem (MIRA_PERSONA_ENABLED landed with Persona in WP5).
SYSTEM_FEATURE_FLAG_ENVIRONMENT_FIELDS: dict[str, str] = {
    "MIRA_SUBCORTICAL_ENABLED": "subcortical_enabled",
    "MIRA_PEANUTGALLERY_ENABLED": "peanutgallery_enabled",
    "MIRA_FOLLOW_UP_ENABLED": "follow_up_enabled",
    "MIRA_PERSONA_ENABLED": "persona_enabled",
    "MIRA_INJECTION_SCREEN_ENABLED": "injection_screen_enabled",
    "MIRA_MCP_ENABLED": "mcp_enabled",
}

# Deploy writes MIRA_TIMEZONE and MIRA_LOCAL_SESSION_FIRST_NAME into /opt/mira/systemone.env
# (EnvironmentFile for the unit, sourced by the no-systemd launcher and the container) so an
# install's timezone and the local account's first name are explicit operator choices rather
# than hardcoded field defaults.
SYSTEM_STRING_ENVIRONMENT_FIELDS: dict[str, str] = {
    "MIRA_TIMEZONE": "timezone",
    "MIRA_LOCAL_SESSION_FIRST_NAME": "local_session_first_name",
    "MIRA_GLOBAL_MEMORY_STORE_URL": "global_memory_store_url",
}

# Deploy writes /opt/mira/systemone.env (EnvironmentFile for the unit, sourced by the
# no-systemd launcher and the container) so an install's injection-screen model is an
# explicit operator choice. No secret travels by env — the bearer token stays in Vault.
SYSTEMONE_STRING_ENVIRONMENT_FIELDS: dict[str, str] = {
    "MIRA_SYSTEMONE_ENDPOINT": "endpoint_url",
    "MIRA_SYSTEMONE_MODEL": "model",
}
# The provider is an enum, not a free string: validated to exactly local/remote.
SYSTEMONE_PROVIDER_ENVIRONMENT_FIELD = "MIRA_SYSTEMONE_PROVIDER"


def _load_system_feature_flag_overrides() -> dict[str, bool]:
    """Load strict non-secret feature switches from the process environment.

    Parsing is intentionally strict: a value must be exactly "0" or "1". Anything else
    ("true", "yes", "") raises at config load rather than silently coercing to a meaning
    the operator did not intend. An unset variable (None) is omitted so the field default
    applies.
    """
    overrides: dict[str, bool] = {}
    for environment_name, field_name in SYSTEM_FEATURE_FLAG_ENVIRONMENT_FIELDS.items():
        raw_value = os.getenv(environment_name)
        if raw_value is None:
            continue
        if raw_value not in {"0", "1"}:
            raise ValueError(f"{environment_name} must be exactly 0 or 1")
        overrides[field_name] = raw_value == "1"
    return overrides


def _load_system_string_overrides() -> dict[str, str]:
    """Load strict string SystemConfig overrides from the process environment.

    Unset variables are omitted so the field default applies. Values are
    validated at the SystemConfig field validator (fail fast at boot), so
    this loader only requires presence and non-emptiness.
    """
    overrides: dict[str, str] = {}
    for environment_name, field_name in SYSTEM_STRING_ENVIRONMENT_FIELDS.items():
        raw_value = os.getenv(environment_name)
        if raw_value is None or raw_value == "":
            continue
        overrides[field_name] = raw_value
    return overrides


# Deploy resolves the chosen chat model's context window from its endpoint's models list at
# install time and writes both values into /opt/mira/systemone.env (EnvironmentFile for the
# unit, sourced by the no-systemd launcher and the container), so the window and the live
# compaction trigger are facts about the endpoint the operator chose rather than literals.
# The app-side field defaults stay as the last-resort fallback for a non-deploy run.
# The container launcher (deploy/docker/s6-rc.d/mira/run) sets MIRA_HOST=0.0.0.0: a
# published port reaches the container on its own interface, never its loopback.
API_SERVER_STRING_ENVIRONMENT_FIELDS: dict[str, str] = {
    "MIRA_HOST": "host",
}


def _load_api_server_overrides() -> dict[str, str]:
    """Load string ApiServerConfig overrides from the process environment; unset or empty is omitted."""
    overrides: dict[str, str] = {}
    for environment_name, field_name in API_SERVER_STRING_ENVIRONMENT_FIELDS.items():
        raw_value = os.getenv(environment_name)
        if raw_value is None or raw_value == "":
            continue
        overrides[field_name] = raw_value
    return overrides


API_INT_ENVIRONMENT_FIELDS: dict[str, str] = {
    "MIRA_CONTEXT_WINDOW_TOKENS": "context_window_tokens",
    "MIRA_COMPACTION_TRIGGER_TOKENS": "compaction_trigger_tokens",
}


def _load_api_int_overrides() -> dict[str, int]:
    """Load integer-valued ApiConfig overrides from the process environment.

    Parsing is strict: a set variable must be a positive integer. Values are
    checked by the ApiConfig validators at construction, so a compaction trigger
    at or above the window raises at config load instead of surfacing mid-turn.
    """
    overrides: dict[str, int] = {}
    for environment_name, field_name in API_INT_ENVIRONMENT_FIELDS.items():
        raw_value = os.getenv(environment_name)
        if raw_value is None or raw_value == "":
            continue
        try:
            parsed = int(raw_value)
        except ValueError:
            raise ValueError(
                f"{environment_name} must be an integer token count, got {raw_value!r}"
            ) from None
        if parsed <= 0:
            raise ValueError(
                f"{environment_name} must be a positive token count, got {raw_value!r}"
            )
        overrides[field_name] = parsed
    return overrides


def _load_systemone_overrides() -> dict[str, str]:
    """Load strict SystemOneConfig overrides from the process environment.

    Unset variables are omitted so the field defaults apply. Set variables
    must be non-empty; the provider must be exactly "local" or "remote" —
    anything else raises at config load rather than silently installing a
    client with the wrong credential model.
    """
    overrides: dict[str, str] = {}
    for environment_name, field_name in SYSTEMONE_STRING_ENVIRONMENT_FIELDS.items():
        raw_value = os.getenv(environment_name)
        if raw_value is None or raw_value == "":
            continue
        overrides[field_name] = raw_value
    provider = os.getenv(SYSTEMONE_PROVIDER_ENVIRONMENT_FIELD)
    if provider is not None:
        if provider not in {"local", "remote"}:
            raise ValueError(
                f"{SYSTEMONE_PROVIDER_ENVIRONMENT_FIELD} must be exactly local or remote, got {provider!r}"
            )
        overrides["provider"] = provider
    return overrides


class AppConfig(BaseModel):
    """Configuration manager with Vault integration and dynamic tool configuration via registry."""
    
    api: ApiConfig = Field(default_factory=ApiConfig)
    api_server: ApiServerConfig = Field(default_factory=ApiServerConfig)
    auth: AuthConfig = Field(default_factory=AuthConfig)
    cache: CacheConfig = Field(default_factory=CacheConfig)
    database: DatabaseConfig = Field(default_factory=DatabaseConfig)
    lt_memory: LtMemoryConfig = Field(default_factory=LtMemoryConfig)
    system: SystemConfig = Field(default_factory=SystemConfig)
    scheduled_jobs: ScheduledJobsConfig = Field(default_factory=ScheduledJobsConfig)
    worker_pools: WorkerPoolsConfig = Field(default_factory=WorkerPoolsConfig)
    lattice: LatticeConfig = Field(default_factory=LatticeConfig)
    systemone: SystemOneConfig = Field(default_factory=SystemOneConfig)
    sidebar_dispatcher: SidebarDispatcherConfig = Field(default_factory=SidebarDispatcherConfig)
    heartbeat: HeartbeatConfig = Field(default_factory=HeartbeatConfig)
    memory_curator: MemoryCuratorConfig = Field(default_factory=MemoryCuratorConfig)


    system_prompt_text: str = Field(default="", exclude=True)
    
    tool_configs: Dict[str, BaseModel] = Field(default_factory=dict, exclude=True)

    @classmethod
    def load(cls) -> "AppConfig":
        """Load configuration with defaults and system prompt."""
        logger = logging.getLogger(__name__)
        
        try:
            instance = cls(
                api=ApiConfig(**_load_api_int_overrides()),
                api_server=ApiServerConfig(**_load_api_server_overrides()),
                system=SystemConfig(
                    **_load_system_feature_flag_overrides(),
                    **_load_system_string_overrides(),
                ),
                systemone=SystemOneConfig(**_load_systemone_overrides()),
            )
            instance._load_system_prompt()
            logger.info("Configuration initialized successfully")
            return instance
        except Exception as e:
            logger.error(f"Configuration initialization failed: {e}")
            raise ValueError(f"Error initializing configuration: {e}")
    
    
    
    def get(self, key: str, default: Any = None) -> Any:
        parts = key.split(".")
        
        if len(parts) == 1:
            return getattr(self, parts[0], default)
        
        if len(parts) == 2:
            section = getattr(self, parts[0], None)
            if section is None:
                return default
            return getattr(section, parts[1], default)
        
        return default
    
    def require(self, key: str) -> Any:
        value = self.get(key)
        if value is None:
            raise KeyError(f"Required configuration key not found: {key}")
        return value

    def as_dict(self) -> Dict[str, Any]:
        return self.model_dump(exclude={"prompt_cache"})
    
    def _load_system_prompt(self) -> None:
        """Load system prompt once at startup."""
        _CONFIG_DIR = Path(__file__).parent.resolve()
        path = (_CONFIG_DIR / "system_prompt.txt").resolve()

        if not path.is_relative_to(_CONFIG_DIR):
            raise ValueError(
                f"System prompt path resolves outside config/: {path}"
            )

        if not path.suffix == ".txt":
            raise ValueError(
                f"System prompt must be a .txt file, "
                f"got {path.suffix!r}"
            )

        if not path.exists():
            raise FileNotFoundError(
                f"System prompt not found at {path}. "
                f"Prompts are system configuration, not optional features."
            )

        content = path.read_text(encoding="utf-8").strip()

        if not content:
            raise FileNotFoundError(
                f"System prompt file is empty: {path}. "
                f"Prompt files must contain non-whitespace content."
            )

        self._system_prompt = content
        logging.getLogger(__name__).debug(
            "Loaded system prompt (%d chars)", len(content)
        )
    
    @property
    def system_prompt(self) -> str:
        """Get the system prompt."""
        return self._system_prompt
    
        
    def __getattr__(self, name: str) -> Any:
        """Dynamic tool configuration access via registry - enables config.tool_name syntax."""
        if name.endswith('_tool') or name in self.tool_configs:
            return self.get_tool_config(name)
            
        raise AttributeError(f"'AppConfig' object has no attribute '{name}'")
    
    def get_tool_config(self, tool_name: str) -> BaseModel:
        """Return the current user's validated tool config or the global default."""
        if tool_name not in self.tool_configs:
            try:
                config_class = registry.get_or_create(tool_name)
                config_instance = config_class()
                self.tool_configs[tool_name] = config_instance
                
                logging.debug(f"Tool config created: {tool_name}")
                
            except Exception as e:
                logging.error(f"Tool config creation failed for {tool_name}: {e}")
                raise ValueError(f"Error creating tool configuration for '{tool_name}': {e}")
                
        default_config = self.tool_configs[tool_name]
        try:
            from utils.user_context import get_current_user_id

            get_current_user_id()
        except RuntimeError:
            return default_config

        from utils.tool_config_store import load_user_tool_config

        user_config = load_user_tool_config(tool_name, hydrate_secrets=True)
        if user_config is None:
            return default_config

        config_class = type(default_config)
        return config_class(**{**default_config.model_dump(), **user_config})
    
            
    def list_available_tool_configs(self) -> List[str]:
        cached_configs = list(self.tool_configs.keys())
        registry_configs = list(registry._registry.keys())
        return list(set(cached_configs + registry_configs))


def initialize_config() -> AppConfig:
    """Initialize configuration and logging."""
    try:
        config_instance = AppConfig.load()
        
        logging.basicConfig(
            level=getattr(logging, config_instance.system.log_level),
            format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
        )
        
        logging.info("Configuration loaded successfully")
        logging.info(f"Registry initialized with: {list(registry._registry.keys())}")
        
        return config_instance
        
    except Exception as e:
        error_msg = f"Error initializing configuration: {e}"
        try:
            logging.error(error_msg)
        except:
            pass
        
        raise RuntimeError(error_msg)

config = initialize_config()
