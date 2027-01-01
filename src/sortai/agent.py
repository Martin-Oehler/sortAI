"""Filing agent: one conversation in which the model explores the archive with tools.

The model lists folders and reads neighbouring files for as many turns as it
needs, then ends the conversation by calling ``file_document``. The tools are
read-only: ``file_document`` only returns a decision, the caller moves the file.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

from sortai.llm_client import ChatTurn, LMStudioClient, ToolCall
from sortai.vault_tools import Vault, VaultError

# Used when neither LM Studio nor the config says how large the context is.
_DEFAULT_CONTEXT = 4096
# Characters per token before the first reply tells us the real number. Low for German text.
_CHARS_PER_TOKEN = 3.0
_TOKENS_PER_IMAGE = 1000
_FINAL_ATTEMPTS = 3
# Identical calls in one conversation before the model has to decide.
_MAX_REPEATS = 3

_DROPPED = "[Result removed to save space. Call the tool again if you still need it.]"
_DECIDE_NOW = "You have explored enough. Call file_document now with the best folder you have found."
_USE_A_TOOL = (
    "That was not a valid tool call. Call search, list_folder or read_file to look around, "
    "or file_document to finish."
)


# A short explanation before each decision, also shown in the dashboard.
# LM Studio writes arguments in alphabetical order, so this name has to sort before the others.
_ANALYSIS = "analysis"
_NEXT_STEP = "One sentence: what you know so far, which folders are still possible, and what you want to find out."


def _tool(name: str, description: str, properties: dict) -> dict:
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": description,
            "parameters": {
                "type": "object",
                "properties": {k: {"type": "string", "description": v} for k, v in properties.items()},
                "required": list(properties),
                "additionalProperties": False,
            },
        },
    }


_FILE_DOCUMENT = _tool(
    "file_document",
    "Final step: file the document in an existing folder under a new name. Ends the task.",
    {
        _ANALYSIS: "One or two sentences on why this folder fits better than the alternatives you looked at.",
        "folder": "Existing folder, as a path from the archive root, e.g. 'bank/statements'. '.' is the root.",
        "filename": "New file name without extension, e.g. '2024-03-31_bank_statement'.",
    },
)
_TOOLS = [
    _tool(
        "search",
        "Search the names and the text of all files in the archive. Shows the folders with the best matches.",
        {
            _ANALYSIS: _NEXT_STEP,
            "query": "A contract, customer or registration number, a name or a few words, e.g. 'HR-2210'.",
        },
    ),
    _tool(
        "list_folder",
        "List the sub-folders and files of an archive folder.",
        {_ANALYSIS: _NEXT_STEP, "path": "Path from the archive root, e.g. 'bank/statements'. '.' is the root."},
    ),
    _tool(
        "read_file",
        "Read the beginning of a file in the archive, or of up to 3 files if the path is a folder.",
        {_ANALYSIS: _NEXT_STEP, "path": "Path of a file or folder from the archive root, e.g. 'bank/statements/2024-01-31_statement.pdf'."},
    ),
    _FILE_DOCUMENT,
]


class AgentError(Exception):
    """The model did not come to a usable decision."""


@dataclass
class AgentStep:
    seen: str       # what the model got since its previous turn
    action: str     # what it did, e.g. list_folder(path='bank')
    reasoning: str  # what it said about it


@dataclass
class AgentResult:
    folder: Path
    filename: str  # as the model wrote it, not sanitised
    steps: list[AgentStep] = field(default_factory=list)


class FilingAgent:
    def __init__(self, client: LMStudioClient, vault: Vault, max_turns: int = 15) -> None:
        self.client = client
        self.vault = vault
        self.max_turns = max_turns
        self._messages: list[dict] = []
        self._steps: list[AgentStep] = []
        self._seen: list[str] = []
        self._calls: dict[tuple[str, str], str] = {}  # call -> id of the message that answers it
        self._shown: set[Path] = set()  # folders whose content the model has seen
        self._repeats = 0
        self._chars_per_token = _CHARS_PER_TOKEN

    # ------------------------------------------------------------------
    # Conversation
    # ------------------------------------------------------------------

    def run(self, prompt: str, images: list[str] | None = None) -> AgentResult:
        self._say(prompt, images)
        context = self.client.loaded_context_length() or self.client.context_length or _DEFAULT_CONTEXT
        # A reply is a short tool call, so a small context must not be reserved for it.
        self._max_reply = min(self.client.max_tokens, context // 4)
        self._budget = context - self._max_reply

        for _ in range(self.max_turns - 1):
            result = self._turn(_TOOLS)
            if result:
                return result
            if self._repeats >= _MAX_REPEATS:
                break
        self._say(_DECIDE_NOW)
        for _ in range(_FINAL_ATTEMPTS):
            result = self._turn([_FILE_DOCUMENT])
            if result:
                return result
        raise AgentError("the model explored the archive but did not choose a valid folder")

    def _turn(self, tools: list[dict]) -> AgentResult | None:
        """One request. Returns the result once the model has filed the document."""
        turn = self._ask(tools)
        allowed = {t["function"]["name"]: t["function"]["parameters"]["required"] for t in tools}
        seen, self._seen = "\n\n".join(self._seen), []

        if not turn.tool_calls or not all(self._valid(c, allowed) for c in turn.tool_calls):
            # Broken calls are not replayed: chat templates can fail on malformed arguments.
            self._steps.append(AgentStep(seen, "(no valid tool call)", turn.content))
            self._messages.append({"role": "assistant", "content": turn.content or "(invalid tool call)"})
            self._say(_USE_A_TOOL if len(tools) > 1 else _DECIDE_NOW)
            return None

        self._messages.append({
            "role": "assistant",
            "content": turn.content,
            "tool_calls": [
                {"id": c.id, "type": "function", "function": {"name": c.name, "arguments": json.dumps(c.arguments)}}
                for c in turn.tool_calls
            ],
        })
        for call in turn.tool_calls:
            args = call.arguments
            shown = ", ".join(f"{k}={v!r}" for k, v in args.items() if k != _ANALYSIS)
            self._steps.append(AgentStep(seen, f"{call.name}({shown})", args[_ANALYSIS] or turn.content))
            try:
                if call.name == "file_document":
                    if not args["filename"].strip():
                        raise VaultError("The file name is empty.")
                    folder = self.vault.resolve_folder(args["folder"])
                    if folder in self._shown or len(tools) == 1:
                        return AgentResult(folder, args["filename"], self._steps)
                    answer = self._look_first(folder)
                else:
                    answer = self._explore(call)
            except VaultError as exc:
                answer = f"Error: {exc}"
            self._seen.append(answer)
            self._messages.append({"role": "tool", "tool_call_id": call.id, "content": answer})
        return None

    @staticmethod
    def _valid(call: ToolCall, allowed: dict[str, list[str]]) -> bool:
        return (
            call.name in allowed
            and call.arguments is not None
            and all(isinstance(call.arguments.get(key), str) for key in allowed[call.name])
        )

    def _explore(self, call: ToolCall) -> str:
        path = call.arguments["query" if call.name == "search" else "path"]
        key = (call.name, path.strip().strip("/"))
        previous = next((m for m in self._messages if m.get("tool_call_id") == self._calls.get(key)), None)
        if key in self._calls:
            self._repeats += 1
            if previous and previous["content"] != _DROPPED:
                return "You already made this call, its result is above. Look somewhere else or call file_document."
        self._calls[key] = call.id
        if call.name == "search":
            return self.vault.search(path)
        answer = self.vault.read_file(path) if call.name == "read_file" else self.vault.list_folder(path)
        try:
            folder = self.vault.resolve_folder(path)
        except VaultError:
            return answer  # read_file on a single file
        if not self.vault.has_subfolders(folder):
            self._shown.add(folder)
        return answer

    def _look_first(self, folder: Path) -> str:
        """Answer the first attempt to file somewhere with what is in that folder.

        Small models tend to file at once, and one level too high. A folder with
        sub-folders therefore always gets this check, even if it was listed before.
        """
        self._shown.add(folder)
        where = self.vault.relative(folder)
        parts = ["Not filed yet. Check the content of this folder first.", self.vault.list_folder(where)]
        if self.vault.has_subfolders(folder):
            samples = self.vault.sample_subfolders(folder)
            if samples:
                parts.append(samples)
            parts.append(
                "Does one of the sub-folders fit? Then file the document there. "
                f"If none fits, call file_document with '{where}' again."
            )
        else:
            parts.append(
                "If the document belongs with these files, call file_document again and match their naming. "
                "If not, look at another folder."
            )
        return "\n\n".join(parts)

    def _say(self, text: str, images: list[str] | None = None) -> None:
        content: str | list[dict] = text
        if images:
            content = [{"type": "text", "text": text}] + [
                {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{i}"}} for i in images
            ]
        self._messages.append({"role": "user", "content": content})
        self._seen.append(text)

    # ------------------------------------------------------------------
    # Context window
    # ------------------------------------------------------------------

    def _ask(self, tools: list[dict]) -> ChatTurn:
        self._make_room(tools)
        chars, image_tokens = self._size(tools)
        # Forcing a call also stops Gemma from reasoning first, so only force the final decision.
        turn = self.client.chat(
            self._messages, tools, max_tokens=self._max_reply, force_tool=len(tools) == 1
        )
        if turn.prompt_tokens and turn.prompt_tokens > image_tokens:
            measured = chars / (turn.prompt_tokens - image_tokens)
            self._chars_per_token = min(max(measured, 1.5), 4.0)
        return turn

    def _size(self, tools: list[dict]) -> tuple[int, int]:
        """(characters of text, estimated tokens of images) in the next request."""
        chars, images = len(json.dumps(tools)), 0
        for message in self._messages:
            content = message["content"]
            if isinstance(content, list):
                images += len(content) - 1
                content = content[0]["text"]
            chars += len(content) + len(json.dumps(message.get("tool_calls", "")))
        return chars, images * _TOKENS_PER_IMAGE

    def _make_room(self, tools: list[dict]) -> None:
        """Drop the oldest tool results until the request fits, but keep the newest one."""
        results = [m for m in self._messages if m["role"] == "tool"]
        for message in results[:-1]:
            chars, image_tokens = self._size(tools)
            if chars / self._chars_per_token + image_tokens <= self._budget:
                return
            if len(message["content"]) > len(_DROPPED):
                message["content"] = _DROPPED
