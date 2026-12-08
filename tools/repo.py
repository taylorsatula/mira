"""
The `Tool` base class and the `ToolRepository` that owns tool discovery,
availability, and the invocation pipeline.

A tool call reaches `run()` through one of two doors. `invoke_tool` is the
framework door: it applies the per-user config gate first, then resolves
availability - auto-enabling a tool absent from the current user's set,
because turn-end cleanup removed it at the last boundary - then drops params
outside the tool's declared `input_schema.properties`, coerces the survivors
to their declared types, and binds the result to `run()`'s signature.
Argument defects (a non-mapping payload, an irreparable value, an arity or
keyword mismatch) raise `ParameterError` before dispatch; that type is how
`cns/services/tool_loop.py` distinguishes a call the model can repair, which
is why a `TypeError` raised inside a tool surfaces as itself instead of
being relabelled. The second door is `get_tool`, taken by sidebar agents;
the API action routes and the reminder trinket go further and instantiate
the class themselves. Neither door applies any of that.

`get_tool` constructs a fresh instance per call and injects constructor
parameters by annotation name (`LLMProvider`/`LLMBridge`, `ToolRepository`,
`WorkingMemory`), required parameters only - a defaulted
`Optional[...] = None` is never filled. Nothing is cached, and `__init__`
therefore runs on every invocation, so it must stay free of network calls,
LLM calls, and schema creation.

Availability state is per user, never process-global: `_enabled_tools` and
`_pinned_tools` are dicts keyed by the `utils/user_context` user id, with
`_BOOT_ENABLED_KEY` reserved for enablement that ran before any user context
existed (startup). `SegmentCollapsedEvent` clears the collapsing user's pins
and enablement together, so "rest of session" ends at collapse; the
subscription is taken through `working_memory.event_bus`, so a repository
constructed without one never subscribes and never clears anything. The
`enabled_tools` property is the cross-user union - a read surface for the
pre-server boot gate, which runs with no user context; per-user visibility is
`is_tool_enabled` and `get_all_tool_definitions`.

`enable_tools_from_config` is the only boot enablement: it iterates
`ESSENTIAL_TOOLS` under that no-context key, so every essential tool is
everyone's baseline, and a config-disabled essential is skipped with a
warning that `utils/power_on_self_test.py:_check_tools` turns into a refusal
to bind. `get_all_tool_definitions` applies the config gate to the enabled
set but not to the `gated_tools` loop, which advertises on `is_available()`
alone - a gated tool must survive the gate on its own, or the model is
offered a name `invoke_tool` refuses.

The docstring-derived metadata trio (`get_metadata`,
`get_formatted_description`, `get_tool_metadata`), `disable_tool`,
`resolve_dependencies`/`get_dependencies`, and `enable_all_tools` have no
production caller: `tool_schema` is the model-facing contract and
`config.<name>.enabled=false` is the disable path. They are kept as API -
do not build on them.
"""
import inspect
import importlib
import json
import logging
import pkgutil
from abc import ABC, abstractmethod
from typing import Dict, List, Any, Set, Type, Union, get_args, get_origin
from pathlib import Path

from pydantic import BaseModel, create_model
from utils.user_context import get_current_user_id, has_user_context
from utils.userdata_manager import get_user_data_manager
from clients.llm.types import ToolDefinition

from tools.registry import registry


class ParameterError(ValueError):
    """A tool call's arguments violate the tool's declared contract.

    Raised by schema coercion, argument-shape validation, and the dispatch
    signature check in ToolRepository.invoke_tool. Kept distinct from
    operational failures (connection errors, tool-body exceptions) so the
    tool loop appends the CORRECT PARAMETERS hint only when the model can
    actually repair the call. Subclasses ValueError for backward
    compatibility with existing handlers.
    """


def _coerce_to_schema_type(param_name: str, value: Any, prop_spec: Dict[str, Any], tool_name: str, logger) -> Any:
    """
    Coerce one LLM-supplied tool argument to its declared input_schema type.

    Properly formed values pass through silently. Repairable mutations
    ("10" -> 10, [10] -> 10, "true" -> True) are applied with a warning so
    callers emitting malformed arguments stay visible in the logs instead of
    being silently repaired at N tool sites. Values that cannot be repaired
    raise ParameterError naming the tool and parameter.
    """
    declared = prop_spec.get('type')
    if value is None or not declared:
        return value

    mutated = isinstance(value, list) and len(value) == 1
    coerced = value[0] if mutated else value

    try:
        if declared == 'integer':
            if isinstance(coerced, bool):
                coerced, mutated = int(coerced), True
            elif isinstance(coerced, float) and coerced.is_integer():
                # Integral floats (model-emitted 5.0) repair losslessly;
                # non-integral floats still fall through and are rejected.
                coerced, mutated = int(coerced), True
            elif not isinstance(coerced, int):
                coerced, mutated = int(str(coerced).strip()), True
        elif declared == 'number':
            if isinstance(coerced, bool):
                coerced, mutated = float(coerced), True
            elif not isinstance(coerced, (int, float)):
                coerced, mutated = float(str(coerced).strip()), True
        elif declared == 'boolean':
            if not isinstance(coerced, bool):
                if isinstance(coerced, str) and coerced.strip().lower() in ('true', 'false'):
                    coerced, mutated = coerced.strip().lower() == 'true', True
                elif coerced in (0, 1):
                    coerced, mutated = bool(coerced), True
                else:
                    raise ValueError(coerced)
        elif declared == 'string':
            if not isinstance(coerced, str):
                if isinstance(coerced, (int, float, bool)):
                    coerced, mutated = str(coerced), True
                else:
                    raise ValueError(coerced)
        elif declared == 'array':
            if not isinstance(coerced, list):
                if isinstance(coerced, (str, int, float, bool)):
                    coerced, mutated = [coerced], True
                else:
                    raise ValueError(coerced)
    except (ValueError, TypeError):
        raise ParameterError(
            f"Tool '{tool_name}' parameter '{param_name}' cannot be coerced to declared type "
            f"'{declared}': got {value!r}"
        )

    if mutated:
        logger.warning(
            "Tool '%s' param '%s': coerced %r to %r (schema declares '%s')",
            tool_name, param_name, value, coerced, declared
        )
    return coerced


def get_config():
    from config import config
    return config


ESSENTIAL_TOOLS = [
    "web_tool", "invokeother_tool", "continuum_tool", "reminder_tool",
    "memory_tool", "domaindoc_tool", "subagent_tool",
    # Host-access: the guardrailed shell tool is always loaded rather than
    # invokeother-loaded.
    "bash_tool",
    # Heartbeat briefs: the tool that schedules wake-ups with missions; the
    # model must be able to author briefs in any turn.
    "heartbeat_tool",
    # Persistent agents: the model must be able to create and run them in
    # any turn, same as briefs.
    "agent_tool",
    # Skills: the skills_catalog prompt section always instructs the model to
    # call invoke_skill_tool — it must be in every user's baseline, not an
    # invokeother-loaded optional (the catalog would otherwise name a tool the
    # model cannot see, and turn-end ephemeral cleanup would evict it).
    "invoke_skill_tool",
    # Watch audio screen: always advertised so the tools array stays a
    # byte-stable prompt-cache prefix across audio/text switches; per-turn
    # callability is gated by the audio-screen sink, not by visibility.
    "display_audioscreen_tool",
]

# Reserved per-user key for enablement performed before any user context exists
# (startup: enable_tools_from_config). These tools are everyone's baseline and
# are presented alongside each user's own per-user enabled set.
_BOOT_ENABLED_KEY = "__boot__"

class Tool(ABC):
    """
    Base class for all tools in the MIRA system.

    This class defines the standard interface and behavior that all tools
    should implement. It includes metadata, parameter handling, and execution logic.

    Class Attributes:
        name (str): The unique name of the tool.
        description (str): A human-readable description of the tool's purpose.
        usage_examples (List[Dict]): Example usage of the tool.
        parallel_safe (bool): Whether this tool can safely be called in parallel with
            other tools. Set to False for tools that mutate shared state where ordering
            matters (e.g., create-then-edit operations). Default is True.
            For per-operation control, override is_call_parallel_safe() instead.
    """

    name = "base_tool"
    description = "Base class for all tools"
    usage_examples: List[Dict[str, Any]] = []
    parallel_safe: bool = True

    @classmethod
    def is_call_parallel_safe(cls, tool_input: Dict[str, Any]) -> bool:
        """Determine if a specific tool call can run in parallel.

        Override this in tools with mixed parallel/sequential operations.
        The execution engine calls this per tool call to decide scheduling.

        Args:
            tool_input: The input dict for this tool call (contains 'operation', etc.)
        """
        return cls.parallel_safe

    @classmethod
    def validate_config(cls, config: Dict[str, Any]) -> Dict[str, Any]:
        """
        Validate tool configuration and return any discovered data.

        Override this in tools that need custom validation (e.g., connection tests,
        auto-discovery of settings). Called by /actions/tools/{tool}/validate endpoint.

        Args:
            config: The configuration dict to validate

        Returns:
            Dict with discovered data (e.g., {"folders": [...], "discovered_folders": {...}})
            Return empty dict if no special validation needed.

        Raises:
            ValueError: If validation fails
        """
        return {}

    def __init__(self):
        self.logger = logging.getLogger(f"tools.{self.name}")
        self._db = None
        
        if self.name not in registry._registry:
            self.logger.debug(f"Auto-registering default config for tool: {self.name}")
            
            class_name = f"{self.name.capitalize()}Config"
            if self.name.endswith('_tool'):
                parts = self.name.split('_')
                class_name = ''.join(part.capitalize() for part in parts[:-1]) + 'ToolConfig'
            
            default_config = create_model(
                class_name,
                __base__=BaseModel,
                enabled=(bool, True),
                __doc__=f"Default configuration for {self.name}"
            )

            registry.register(self.__class__.name, default_config)
    
    @property
    def user_id(self) -> str:
        return get_current_user_id()
    
    @property
    def user_data_path(self) -> Path:
        from utils.userdata_manager import get_user_data_manager
        user_data = get_user_data_manager(self.user_id)
        return user_data.get_tool_data_dir(self.name)
    
    @property
    def db(self):
        current_user_id = self.user_id
        if not self._db or self._db.user_id != current_user_id:
            self._db = get_user_data_manager(current_user_id)
        return self._db
    
    
    def make_dir(self, path: str) -> Path:
        full_path = self.user_data_path / path
        full_path.mkdir(parents=True, exist_ok=True)
        return full_path
    
    def get_file_path(self, filename: str) -> Path:
        return self.user_data_path / filename
    
    def open_file(self, filename: str, mode: str = 'r'):
        return open(self.get_file_path(filename), mode)
    
    def file_exists(self, filename: str) -> bool:
        return self.get_file_path(filename).exists()
    
    @abstractmethod
    def run(self, **params) -> Dict[str, Any]:
        """
        Execute the tool with the provided parameters.
        
        Args:
            **params: Keyword arguments containing the tool's parameters.
            
        Returns:
            A dictionary containing the tool's response.
        """
        raise NotImplementedError("Tool subclasses must implement the run method")
    
    def get_metadata(self) -> Dict[str, Any]:
        sig = inspect.signature(self.run)
        parameters = {}
        required_parameters = []
        
        for name, param in sig.parameters.items():
            if name == 'self':
                continue
                
            param_info = {
                "type": "any",
                "description": f"Parameter: {name}"
            }
            
            if param.default is inspect.Parameter.empty:
                required_parameters.append(name)
            
            if param.annotation is not inspect.Parameter.empty:
                param_info["type"] = str(param.annotation).replace("<class '", "").replace("'>", "")
            
            parameters[name] = param_info
        
        if self.run.__doc__:
            doc_content = inspect.getdoc(self.run)
            if doc_content is not None:
                doc_lines = doc_content.split('\n')
            
            param_section = False
            current_param = None
            
            for line in doc_lines:
                line = line.strip()
                
                if line.lower().startswith('args:'):
                    param_section = True
                    continue
                
                if param_section and (not line or line.lower().startswith(('returns:', 'raises:'))):
                    param_section = False
                    current_param = None
                    continue
                
                if param_section:
                    import re
                    param_match = re.match(r'^([a-zA-Z_][a-zA-Z0-9_]*)\s*:(.*)$', line)
                    
                    if param_match:
                        current_param = param_match.group(1).strip()
                        description = param_match.group(2).strip()
                        
                        if current_param in parameters:
                            parameters[current_param]["description"] = description
                    
                    elif current_param and current_param in parameters:
                        parameters[current_param]["description"] += " " + line
        
        return {
            "name": self.name,
            "description": self.description,
            "parameters": parameters,
            "required_parameters": required_parameters,
            "usage_examples": self.usage_examples
        }
    
    def get_dependencies(self) -> List[str]:
        return []
    
    def get_formatted_description(self) -> str:
        metadata = self.get_metadata()
        
        result = f"{metadata['name']}: {metadata['description']}\n"
        
        if metadata['parameters']:
            result += "Parameters:\n"
            for param_name, param_spec in metadata['parameters'].items():
                required = " (required)" if param_name in metadata['required_parameters'] else ""
                param_desc = param_spec.get("description", "No description")
                result += f"  - {param_name}{required}: {param_desc}\n"
        
        if metadata['usage_examples']:
            result += "\nExample usage:\n"
            for example in metadata['usage_examples']:
                result += f"  Input: {json.dumps(example.get('input', {}))}\n"
                result += f"  Output: {json.dumps(example.get('output', {}))}\n"
        
        return result


class ToolRepository:
    """
    Repository for managing and accessing tools.

    This class is responsible for registering, discovering, and resolving
    dependencies between tools.

    Attributes:
        tool_classes (Dict[str, Type[Tool]]): Dictionary mapping tool names to tool classes.
        _enabled_tools (Dict[str, Set[str]]): Per-user sets of enabled tool names, keyed by
            user id (startup enablement under _BOOT_ENABLED_KEY); read as a name set via the
            `enabled_tools` property. Never a bare set shared across users: the repository
            is a process-global singleton.
        gated_tools (Set[str]): Set of gated tools that self-determine availability via is_available().
        working_memory (Optional[WorkingMemory]): WorkingMemory instance for tool DI.
    """

    def __init__(self, working_memory=None):
        self.logger = logging.getLogger("tool_repository")
        self.tool_classes: Dict[str, Type[Tool]] = {}
        self._enabled_tools: Dict[str, Set[str]] = {}
        self.gated_tools: Set[str] = set()
        self.working_memory = working_memory
        # Pinned tools are keyed per-user via the contextvar — never a bare set:
        # the repository is a process-global singleton.
        self._pinned_tools: Dict[str, Set[str]] = {}

        # Removal boundary: clear the current user's pins on segment collapse,
        # mirroring working_memory/core.py:_flush_stateful_trinkets (the user
        # is resolved from the contextvar at event time). Registered here
        # rather than in cns/integration/factory.py, reaching the event bus
        # through working_memory — the same bus the factory wires the
        # repository's TurnCompletedEvent cleanup subscription to.
        event_bus = getattr(working_memory, "event_bus", None)
        if event_bus is not None:
            event_bus.subscribe('SegmentCollapsedEvent', self._clear_pinned_tools_on_segment_collapse)

    @property
    def enabled_tools(self) -> Set[str]:
        """Read-only union of every user's enabled tools (set of tool names).

        The authoritative store is the per-user `_enabled_tools` dict; writers
        go through enable_tool/disable_tool, which key by the current user.
        This union view preserves the tool-name read surface used by the
        startup gate (utils/power_on_self_test.py:_check_tools), which runs
        before any user context exists and asks "which tools are enabled in
        this repository". Per-user visibility is served by
        get_all_tool_definitions/is_tool_enabled, never by this union.
        """
        combined: Set[str] = set()
        for tools_for_user in self._enabled_tools.values():
            combined |= tools_for_user
        return combined

    def register_tool_class(self, tool_class: Type[Tool], tool_name: str) -> None:
        """Register a tool class for lazy instantiation."""
        if tool_name in self.tool_classes:
            self.logger.error(f"Tool registration failed: Tool with name '{tool_name}' is already registered")
            raise ValueError(f"Tool with name '{tool_name}' is already registered")
            
        self.tool_classes[tool_name] = tool_class
        self.logger.info(f"Registered tool class: {tool_name}")

    def register_gated_tool(self, tool_name: str) -> None:
        """
        Register a tool as gated - it self-determines availability via is_available().

        Gated tools automatically appear/disappear from the tool list based on their
        internal state (e.g., manifest file, user preferences). Unlike enabled_tools,
        gated tools don't require explicit enable/disable calls.

        Args:
            tool_name: Name of the tool to register as gated

        Raises:
            KeyError: If the tool class hasn't been registered yet
        """
        if tool_name not in self.tool_classes:
            raise KeyError(f"Tool '{tool_name}' must be registered before marking as gated")
        self.gated_tools.add(tool_name)
        self.logger.info(f"Registered gated tool: {tool_name}")

    def enable_tool(self, name: str) -> None:
        if name not in self.tool_classes:
            self.logger.error(f"Cannot enable tool '{name}': Tool not found")
            raise KeyError(f"Cannot enable tool '{name}': Tool not found")

        if name in self.gated_tools:
            raise ValueError(f"Cannot enable gated tool '{name}' - availability controlled by is_available()")

        user_id = get_current_user_id() if has_user_context() else _BOOT_ENABLED_KEY

        dependencies = self.resolve_dependencies(name)
        for dep_name in dependencies:
            if dep_name not in self._enabled_tools.get(user_id, set()):
                self.enable_tool(dep_name)

        self._enabled_tools.setdefault(user_id, set()).add(name)
        self.logger.info(f"Enabled tool: {name}")
    
    def disable_tool(self, name: str) -> None:
        if name not in self.tool_classes:
            self.logger.error(f"Cannot disable tool '{name}': Tool not found")
            raise KeyError(f"Cannot disable tool '{name}': Tool not found")
        
        user_id = get_current_user_id() if has_user_context() else _BOOT_ENABLED_KEY
        if name in self._enabled_tools.get(user_id, set()):
            self._enabled_tools.setdefault(user_id, set()).remove(name)
            self.logger.info(f"Disabled tool: {name}")
        else:
            self.logger.debug(f"Tool '{name}' was already disabled")

    def pin_tool(self, name: str) -> None:
        """Pin a tool for the rest of the current user's session.

        Writer for invokeother_tool's load_for_rest_of_session: the pin is
        recorded under the current user so it is only honored for them.
        """
        user_id = get_current_user_id()
        self._pinned_tools.setdefault(user_id, set()).add(name)
        self.logger.debug(f"Pinned tool '{name}' for user {user_id}")

    def _clear_pinned_tools_on_segment_collapse(self, event) -> None:
        """Clear the current user's pinned tools on SegmentCollapsedEvent.

        Mirrors working_memory/core.py:_flush_stateful_trinkets: resolve the
        user from the contextvar at event time and clear only that user's
        state, so one user's collapse never touches another user's pins.
        """
        user_id = get_current_user_id()
        if self._pinned_tools.pop(user_id, None):
            self.logger.info(f"Cleared pinned tools on segment collapse for user {user_id}")
        # Same per-user scope: the collapse tears down the user's session-scoped
        # enablement along with their pins.
        self._enabled_tools.pop(user_id, None)

    def cleanup_ephemeral_tools(self, essential_tools: Set[str]) -> None:
        """Disable all non-essential, non-pinned tools. Called on TurnCompletedEvent."""
        user_id = get_current_user_id()
        user_enabled = self._enabled_tools.setdefault(user_id, set())
        pinned = self._pinned_tools.get(user_id, set())
        ephemeral = user_enabled - essential_tools - pinned
        if not ephemeral:
            return

        self.logger.info(f"Cleaning up {len(ephemeral)} ephemeral tools")
        # Subtract only from the completing user's own set, never another user's.
        user_enabled -= ephemeral

    def get_tool(self, name: str) -> Tool:
        """Get tool instance, creating it lazily with current user context."""
        if name not in self.tool_classes:
            self.logger.error(f"Tool not found: {name}")
            raise KeyError(f"Tool not found: {name}")
            
        # Create new instance with current user context - no caching to prevent user data leakage
        try:
            tool_class = self.tool_classes[name]
            
            dependencies = {}
            sig = inspect.signature(tool_class.__init__)
            
            for param_name, param in sig.parameters.items():
                if param_name != 'self' and param.default is inspect.Parameter.empty:
                    param_type = param.annotation

                    annotation_name = None
                    if isinstance(param_type, str):
                        annotation_name = param_type
                    else:
                        annotation_name = getattr(param_type, '__name__', None)

                        if annotation_name is None:
                            origin = get_origin(param_type)
                            if origin is Union:
                                args = [arg for arg in get_args(param_type) if arg is not type(None)]
                                if args:
                                    candidate = args[0]
                                    if isinstance(candidate, str):
                                        annotation_name = candidate
                                    else:
                                        annotation_name = getattr(candidate, '__name__', None)

                    if annotation_name in ('LLMBridge', 'LLMProvider'):
                        from clients.llm_provider import get_llm_provider
                        dependencies[param_name] = get_llm_provider()
                    elif annotation_name == 'ToolRepository':
                        dependencies[param_name] = self
                    elif annotation_name == 'WorkingMemory':
                        if self.working_memory is not None:
                            dependencies[param_name] = self.working_memory
                        else:
                            self.logger.debug(
                                "Tool %s requested WorkingMemory dependency but repository has none",
                                name
                            )
            
            tool_instance = tool_class(**dependencies)
            self.logger.debug(f"Instantiated tool: {name}")
            return tool_instance
            
        except Exception:
            self.logger.exception("Error instantiating tool %s", name)
            raise
    
    def invoke_tool(self, name: str, params: Dict[str, Any]) -> Dict[str, Any]:
        if name not in self.tool_classes:
            self.logger.error(f"Cannot invoke tool '{name}': Tool not found")
            raise KeyError(f"Cannot invoke tool '{name}': Tool not found")

        user_id = get_current_user_id() if has_user_context() else _BOOT_ENABLED_KEY
        # Per-user config gate, applied before the enabled-set check: a tool
        # whose config.<name>.enabled is falsy is refused even when it sits in
        # the user's enabled set (e.g. pinned before the setting flipped to
        # off) — the explicit off must hold at invocation time, not only for
        # tools absent from the set. Same lookup idiom as the auto-enable
        # path below; gated tools pass through this gate unchanged.
        tool_config = getattr(get_config(), name, None)
        if tool_config and not getattr(tool_config, 'enabled', True):
            self.logger.error(f"Cannot invoke tool '{name}': Tool is disabled in config")
            raise RuntimeError(f"Cannot invoke tool '{name}': Tool is disabled in config")
        if name not in self._enabled_tools.get(user_id, set()):
            if name in self.gated_tools:
                tool = self.get_tool(name)
                if not (hasattr(tool, 'is_available') and tool.is_available()):
                    self.logger.error(f"Cannot invoke gated tool '{name}': Tool is not available")
                    raise RuntimeError(f"Cannot invoke gated tool '{name}': Tool is not available")
            else:
                # A tool absent from the enabled set is usually one that
                # ephemeral cleanup removed at the last turn boundary —
                # auto-enabling it back is the load-bearing cross-turn reload
                # path. Config-disabled tools never reach here: the gate above
                # already refused them, preserving the disable contract
                # invokeother_tool enforces on load.
                self.logger.info(f"Auto-enabling tool '{name}' on first invocation")
                self.enable_tool(name)

        if isinstance(params, str):
            try:
                decoded = json.loads(params)
                if isinstance(decoded, dict):
                    params = decoded
                else:
                    params = {"value": decoded}
            except json.JSONDecodeError:
                params = {"query": params}
        elif not isinstance(params, dict):
            self.logger.error(
                "Invalid parameter type for tool '%s': expected mapping, received %s",
                name,
                type(params).__name__
            )
            raise ParameterError(f"Parameters for tool '{name}' must be a mapping or JSON string")

        tool = self.get_tool(name)  # This creates a fresh instance with current user context

        # Filter params to only keys declared in the tool's schema. The LLM can legally
        # reference any property in input_schema, but individual operations (e.g.
        # get_reminders) only need a subset. Stripping here prevents TypeError at
        # dispatch time without requiring each tool to manually prune kwargs.
        if hasattr(tool, 'tool_schema'):
            allowed = set(tool.tool_schema.get('input_schema', {}).get('properties', {}).keys())
            if allowed:
                rejected = set(params.keys()) - allowed
                if rejected:
                    self.logger.debug(
                        "Tool '%s' called with %d undeclared params (dropped): %s",
                        name, len(rejected), ', '.join(sorted(rejected))
                    )
                params = {k: v for k, v in params.items() if k in allowed}

        self.logger.debug(
            "Invoking tool %s with parameter keys: %s",
            name,
            sorted(params.keys())
        )

        # Coerce LLM-supplied arguments to each parameter's declared schema
        # type. Coercion happens here, once, and every mutation logs a
        # warning so repairable garbage stays visible.
        if hasattr(tool, 'tool_schema'):
            properties = tool.tool_schema.get('input_schema', {}).get('properties', {})
            params = {
                key: _coerce_to_schema_type(key, value, properties.get(key, {}), name, self.logger)
                for key, value in params.items()
            }

        # Signature pre-check: bind the arguments to run()'s signature so
        # arity/keyword mismatches (missing required argument, unexpected
        # keyword) are classified as ParameterError before dispatch. A
        # TypeError raised inside tool.run then surfaces as itself instead
        # of being relabeled "Invalid parameters".
        try:
            inspect.signature(tool.run).bind(**params)
        except TypeError as e:
            self.logger.error(f"Invalid parameters for tool '{name}': {str(e)}")
            raise ParameterError(f"Invalid parameters for tool '{name}': {str(e)}") from e

        return tool.run(**params)
    
    def list_all_tools(self) -> List[str]:
        return list(self.tool_classes.keys())
    
    def get_enabled_tools(self) -> List[str]:
        return list(self.enabled_tools)
    
    def is_tool_enabled(self, name: str) -> bool:
        user_id = get_current_user_id() if has_user_context() else _BOOT_ENABLED_KEY
        visible = (self._enabled_tools.get(user_id, set())
                   | self._enabled_tools.get(_BOOT_ENABLED_KEY, set()))
        return name in visible
    
    def get_tool_metadata(self, name: str) -> Dict[str, Any]:
        if name not in self.tool_classes:
            self.logger.error(f"Cannot get metadata for tool '{name}': Tool not found")
            raise KeyError(f"Cannot get metadata for tool '{name}': Tool not found")
            
        tool = self.get_tool(name)
        return tool.get_metadata()
    
    def get_tool_definition(self, name: str) -> ToolDefinition:
        """
        Get the internal schema definition for a specific tool.

        Args:
            name: The name of the tool

        Returns:
            The tool's schema.
        """
        if name not in self.tool_classes:
            self.logger.error(f"Tool '{name}' not found in repository")
            raise KeyError(f"Tool '{name}' not found")

        tool = self.get_tool(name)
        if not hasattr(tool, 'tool_schema'):
            self.logger.error(f"Tool '{name}' does not have a tool_schema attribute")
            raise AttributeError(f"Tool '{name}' does not have a tool_schema attribute")
        return ToolDefinition.from_mapping(tool.tool_schema)

    def get_all_tool_definitions(self) -> List[ToolDefinition]:
        """
        Get tool schemas for LLM context - only enabled and available tools.

        invokeother_tool pattern: Boot-enabled (essential) tools are everyone's
        baseline. Other tools are loaded on-demand per user via
        invokeother_tool and presented only to the user who enabled them —
        one user's ephemeral/pinned load never leaks into another user's
        schema. Ephemeral tools cleaned up on turn end; pinned tools persist
        for the session.
        """
        definitions: List[ToolDefinition] = []

        user_id = get_current_user_id() if has_user_context() else _BOOT_ENABLED_KEY
        enabled = (self._enabled_tools.get(_BOOT_ENABLED_KEY, set())
                   | self._enabled_tools.get(user_id, set()))

        # Per-user config gate, mirroring invoke_tool: a tool whose
        # config.<name>.enabled is falsy is not advertised even while it
        # sits in the enabled set (e.g. pinned before the setting flipped
        # to off). Advertising it would invite a call invoke_tool must
        # then reject. Gated tools are unaffected — they self-determine via
        # is_available() and never enter the enabled set.
        enabled = {
            name for name in enabled
            if getattr(getattr(get_config(), name, None), 'enabled', True)
        }

        for name in sorted(enabled):
            definitions.append(self.get_tool_definition(name))

        for name in sorted(self.gated_tools):
            tool = self.get_tool(name)
            if hasattr(tool, 'is_available') and tool.is_available():
                definitions.append(self.get_tool_definition(name))
                self.logger.debug(f"Gated tool '{name}' is available")

        return definitions

    def resolve_dependencies(self, tool_name: str) -> List[str]:
        from utils.user_context import has_user_context

        # Dependency resolution requires tool instantiation, which requires user context.
        # During startup (no user context), return empty list - dependencies will be
        # validated when tools are first enabled in user sessions. This defers validation
        # but is acceptable since dependency failures will surface before user requests.
        if not has_user_context():
            return []
            
        visited = set()
        result = []
        
        def dfs(name):
            if name in visited:
                raise ValueError(f"Circular dependency detected involving tool '{name}'")
                
            visited.add(name)
            
            if name not in self.tool_classes:
                raise KeyError(f"Dependency '{name}' not found")
                
            tool = self.get_tool(name)
            dependencies = tool.get_dependencies()
            
            for dep_name in dependencies:
                if dep_name not in visited:
                    dfs(dep_name)
                    result.append(dep_name)
        
        dfs(tool_name)
        return result
    
    def discover_tools(self, package_path: str = "tools.implementations") -> None:
        self.logger.info(f"Discovering tools in package: {package_path}")

        package = importlib.import_module(package_path)

        for module_info in pkgutil.iter_modules(package.__path__, package.__name__ + '.'):
            module_name = module_info.name.split('.')[-1]

            if module_name.startswith('_') or module_name == 'repo':
                continue

            self._process_module(module_info.name)
            
    def _process_module(self, module_path: str) -> None:
        self.logger.debug(f"Importing module: {module_path}")
        module = importlib.import_module(module_path)

        for attr_name in dir(module):
            attr = getattr(module, attr_name)

            if (inspect.isclass(attr) and
                issubclass(attr, Tool) and
                attr is not Tool and
                attr.__module__ == module.__name__ and
                not getattr(attr, '_is_abstract_base_class', False)):

                self.logger.debug(f"Found Tool subclass: {attr_name}")

                if not hasattr(attr, 'name') or not attr.name:
                    self.logger.warning(f"Skipping Tool class without name: {attr_name}")
                    continue

                # Actual dependency injection happens in get_tool() when instantiating
                self.register_tool_class(attr, attr.name)
    
    def enable_tools_from_config(self) -> None:
        """Enable essential tools at startup. Other tools loaded on-demand via invokeother_tool."""
        config = get_config()

        self.logger.info(f"Enabling essential tools at startup: {ESSENTIAL_TOOLS}")

        for name in ESSENTIAL_TOOLS:
            tool_config = getattr(config, name, None)
            if tool_config is None:
                self.logger.warning(f"No config found for essential tool {name}, enabling anyway")
                self.enable_tool(name)
                continue

            is_enabled = getattr(tool_config, 'enabled', True)

            if is_enabled:
                self.enable_tool(name)
            else:
                self.logger.warning(
                    f"Essential tool {name} is disabled in config (enabled=false). "
                    f"This may break core functionality. Skipping."
                )
    
    def enable_all_tools(self) -> None:
        self.logger.info("Enabling all registered tools")

        user_id = get_current_user_id() if has_user_context() else _BOOT_ENABLED_KEY
        for name in self.tool_classes:
            try:
                if name not in self._enabled_tools.get(user_id, set()):
                    self.enable_tool(name)
            except Exception:
                self.logger.exception("Error enabling tool %s during enable_all — it will be unavailable this session", name)
    
