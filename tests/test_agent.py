"""Tests for sortai.agent.FilingAgent with a scripted model."""
from __future__ import annotations

import copy
from pathlib import Path

import pytest

from sortai.agent import _DROPPED, AgentError, FilingAgent
from sortai.llm_client import ChatTurn, ToolCall
from sortai.vault_tools import Vault


class ScriptedClient:
    """Plays back turns and records what it was sent."""

    context_length = None

    def __init__(self, *turns: ChatTurn, loaded: int | None = 8192, max_tokens: int = 2048) -> None:
        self.turns = list(turns)
        self.loaded = loaded
        self.max_tokens = max_tokens
        self.requests: list[dict] = []

    def loaded_context_length(self) -> int | None:
        return self.loaded

    def chat(self, messages, tools, max_tokens, force_tool):
        names = [t["function"]["name"] for t in tools]
        self.requests.append({"messages": copy.deepcopy(messages), "tools": names, "forced": force_tool, "max_tokens": max_tokens})
        return self.turns.pop(0)


_ids = iter(range(10_000))


def call(name: str, analysis: str = "", **args) -> ChatTurn:
    return ChatTurn("", [ToolCall(f"c{next(_ids)}", name, {"analysis": analysis, **args})])


def file(folder: str, filename: str = "name") -> ChatTurn:
    return call("file_document", "fits", folder=folder, filename=filename)


@pytest.fixture
def vault(tmp_path: Path) -> Vault:
    for folder in ("bank/letters", "bank/statements", "invoices"):
        (tmp_path / folder).mkdir(parents=True)
    (tmp_path / "invoices" / "2024_phone.txt").write_text("Phone invoice", encoding="utf-8")
    return Vault(tmp_path)


def test_explores_several_folders_before_filing(vault: Vault):
    client = ScriptedClient(
        call("list_folder", "First the bank.", path="bank"),
        call("list_folder", path="invoices"),
        call("read_file", path="invoices/2024_phone.txt"),
        file("invoices", "2025_phone"),
    )
    result = FilingAgent(client, vault).run("PROMPT")

    assert (result.folder, result.filename) == (vault.root / "invoices", "2025_phone")
    assert [s.action for s in result.steps] == [
        "list_folder(path='bank')", "list_folder(path='invoices')",
        "read_file(path='invoices/2024_phone.txt')", "file_document(folder='invoices', filename='2025_phone')",
    ]
    assert result.steps[0].seen == "PROMPT"
    assert result.steps[0].reasoning == "First the bank."
    assert "- letters/" in result.steps[1].seen
    # One growing conversation: every call is followed by its result.
    last = client.requests[-1]["messages"]
    assert [m["role"] for m in last] == ["user"] + ["assistant", "tool"] * 3
    assert last[1]["tool_calls"][0]["id"] == last[2]["tool_call_id"]


def test_invalid_folder_is_reported_back(vault: Vault):
    client = ScriptedClient(file("bank/statement"), file("bank/statements"), file("bank/statements"))
    result = FilingAgent(client, vault).run("PROMPT")
    assert result.folder == vault.root / "bank" / "statements"
    assert "Similar folders there: statements" in client.requests[1]["messages"][-1]["content"]


@pytest.mark.parametrize("broken", [
    ChatTurn("I think it is the bank.", []),
    ChatTurn("", [ToolCall("x", "list_folder", None)]),
    ChatTurn("", [ToolCall("x", "list_folder", {"analysis": "", "folder": "bank"})]),
    ChatTurn("", [ToolCall("x", "delete_file", {"analysis": "", "path": "bank"})]),
])
def test_broken_calls_are_not_replayed(vault: Vault, broken: ChatTurn):
    client = ScriptedClient(broken, file("bank"), file("bank"))
    assert FilingAgent(client, vault).run("PROMPT").folder == vault.root / "bank"
    messages = client.requests[1]["messages"]
    assert [m["role"] for m in messages] == ["user", "assistant", "user"]
    assert "tool_calls" not in messages[1]


def test_has_to_decide_on_the_last_turn(vault: Vault):
    client = ScriptedClient(call("list_folder", path="bank"), call("list_folder", path="invoices"), file("invoices"))
    FilingAgent(client, vault, max_turns=3).run("PROMPT")
    assert [len(r["tools"]) for r in client.requests] == [4, 4, 1]
    assert [r["forced"] for r in client.requests] == [False, False, True]


def test_repeated_calls_end_the_exploration(vault: Vault):
    client = ScriptedClient(*[call("list_folder", path="bank") for _ in range(4)], file("bank"))
    FilingAgent(client, vault).run("PROMPT")
    assert "already made this call" in client.requests[2]["messages"][-1]["content"]
    assert client.requests[4]["tools"] == ["file_document"]


def test_gives_up_without_a_valid_decision(vault: Vault):
    client = ScriptedClient(*[file("nowhere") for _ in range(10)])
    with pytest.raises(AgentError):
        FilingAgent(client, vault, max_turns=2).run("PROMPT")
    assert len(client.requests) == 4  # one free turn, three attempts to decide


def test_old_results_make_room_for_new_ones(vault: Vault):
    for name in ("a", "b", "c", "d"):
        (vault.root / f"{name}.txt").write_text(name * 1500, encoding="utf-8")
    client = ScriptedClient(*[call("read_file", path=f"{n}.txt") for n in "abcd"], file("invoices"), file("invoices"), loaded=2400)
    FilingAgent(client, vault).run("PROMPT")

    results = [m["content"] for m in client.requests[4]["messages"] if m["role"] == "tool"]
    assert results[0] == _DROPPED
    assert "dddd" in results[-1]
    assert client.requests[4]["messages"][0]["content"] == "PROMPT"
    assert client.requests[0]["max_tokens"] == 600


def test_dropped_result_can_be_requested_again(vault: Vault):
    for name in ("a", "b", "c", "d"):
        (vault.root / f"{name}.txt").write_text(name * 1500, encoding="utf-8")
    client = ScriptedClient(*[call("read_file", path=f"{n}.txt") for n in "abcda"], file("invoices"), file("invoices"), loaded=2400)
    FilingAgent(client, vault).run("PROMPT")
    assert "aaaa" in client.requests[5]["messages"][-1]["content"]


def test_has_to_see_a_folder_before_filing_there(vault: Vault):
    client = ScriptedClient(file("invoices"), file("invoices"))
    result = FilingAgent(client, vault).run("PROMPT")
    assert result.folder == vault.root / "invoices"
    answer = client.requests[1]["messages"][-1]["content"]
    assert answer.startswith("Not filed yet.") and "2024_phone.txt" in answer


def test_folder_with_subfolders_is_questioned_even_after_listing_it(vault: Vault):
    (vault.root / "bank" / "letters" / "a.txt").write_text("Customer 17", encoding="utf-8")
    client = ScriptedClient(call("list_folder", path="bank"), file("bank"), call("list_folder", path="bank/letters"),
                            file("bank/letters"))
    result = FilingAgent(client, vault).run("PROMPT")
    assert result.folder == vault.root / "bank" / "letters"
    assert "Customer 17" in client.requests[2]["messages"][-1]["content"]


def test_choice_of_a_parent_folder_can_be_confirmed(vault: Vault):
    client = ScriptedClient(file("bank"), file("bank"))
    assert FilingAgent(client, vault).run("PROMPT").folder == vault.root / "bank"


def test_search_leads_to_the_folder(vault: Vault):
    client = ScriptedClient(call("search", query="phone"), file("invoices"), file("invoices"))
    FilingAgent(client, vault).run("PROMPT")
    assert "- invoices/ → 2024_phone.txt" in client.requests[1]["messages"][-1]["content"]


def test_reading_a_folder_counts_as_seeing_it(vault: Vault):
    client = ScriptedClient(call("read_file", path="invoices"), file("invoices"))
    assert FilingAgent(client, vault).run("PROMPT").folder == vault.root / "invoices"


def test_reading_one_file_does_not_count_as_seeing_its_folder(vault: Vault):
    client = ScriptedClient(call("read_file", path="invoices/2024_phone.txt"), file("invoices"), file("invoices"))
    FilingAgent(client, vault).run("PROMPT")
    assert "Not filed yet." in client.requests[2]["messages"][-1]["content"]
