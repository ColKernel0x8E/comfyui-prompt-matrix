"""ComfyUI Prompt Matrix custom node package."""

try:
    from .prompt_matrix import PromptMatrix

    NODE_CLASS_MAPPINGS = {
        "PromptMatrix": PromptMatrix,
    }

    NODE_DISPLAY_NAME_MAPPINGS = {
        "PromptMatrix": "Prompt Matrix",
    }
except ImportError:
    # Imported as a standalone file (e.g., by pytest setup) rather than as
    # part of a package — relative imports are unavailable in that context.
    pass
