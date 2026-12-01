"""Tool registry, MCP client, and GitHub skills installer."""

from .mcp import MCPClient, register_mcp_tools
from .registry import ToolRegistry, ToolSpec
from .skills import SkillManager

__all__ = [
    "MCPClient",
    "SkillManager",
    "ToolRegistry",
    "ToolSpec",
    "register_mcp_tools",
]
