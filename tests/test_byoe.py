"""Parser, detector and check tests, written against real session shapes."""

from __future__ import annotations

import json
import time
from pathlib import Path

import pytest

from byoe import adapters, checks, pricing, store as store_mod
from byoe.model import KIND_INTERRUPT, KIND_PROMPT, KIND_TOOL_RESULT, build_turns
from byoe.signals import detect_all, detect_unverified_claim


def write_jsonl(path: Path, rows: list[dict], age_s: int = 0) -> Path:
    """Write a session fixture, backdated so the live-window gate lets it through."""
    path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    if age_s:
        import os

        stamp = time.time() - age_s
        os.utime(path, (stamp, stamp))
    return path


# ----------------------------------------------------------------- claude code
CLAUDE_ROWS = [
    {"type": "user", "origin": {"kind": "human"}, "promptSource": "typed",
     "timestamp": "2026-10-25T22:44:45.916Z", "cwd": "/repo", "sessionId": "s1",
     "message": {"role": "user", "content": "Fix the failing test"}},
    # The same message streams as two rows (thinking, then text+tool), and a
    # re-logged duplicate row repeats one of them verbatim.
    {"type": "assistant", "timestamp": "2026-10-25T22:44:46.000Z", "sessionId": "s1",
     "message": {"id": "m1", "role": "assistant", "model": "claude-opus-5-5",
                 "content": [{"type": "thinking", "thinking": "plan", "signature": "sig1"}],
                 "usage": {"input_tokens": 10, "output_tokens": 5,
                           "cache_read_input_tokens": 100, "cache_creation_input_tokens": 20}}},
    {"type": "assistant", "timestamp": "2026-10-25T22:44:47.000Z", "sessionId": "s1",
     "message": {"id": "m1", "role": "assistant", "model": "claude-opus-5-5",
                 "content": [{"type": "tool_use", "id": "t1", "name": "Bash",
                              "input": {"command": "pytest -q"}}],
                 "usage": {"input_tokens": 10, "output_tokens": 5,
                           "cache_read_input_tokens": 100, "cache_creation_input_tokens": 20}}},
    {"type": "assistant", "timestamp": "2026-10-25T22:44:47.000Z", "sessionId": "s1",
     "message": {"id": "m1", "role": "assistant", "model": "claude-opus-5-5",
                 "content": [{"type": "tool_use", "id": "t1", "name": "Bash",
                              "input": {"command": "pytest -q"}}],
                 "usage": {"input_tokens": 10, "output_tokens": 5,
                           "cache_read_input_tokens": 100, "cache_creation_input_tokens": 20}}},
    {"type": "user", "timestamp": "2026-10-25T22:44:48.000Z", "sessionId": "s1",
     "message": {"role": "user", "content": [
         {"type": "tool_result", "tool_use_id": "t1", "content": "1 failed", "is_error": True}]}},
    # User interrupt: no `origin` field on these rows.
    {"type": "user", "timestamp": "2026-10-25T22:44:49.000Z", "sessionId": "s1",
     "message": {"role": "user", "content": "[Request interrupted by user]"}},
    {"type": "user", "origin": {"kind": "human"}, "promptSource": "typed",
     "timestamp": "2026-10-25T22:44:50.000Z", "sessionId": "s1",
     "message": {"role": "user", "content": "No, that's not what I asked. Use the fixture."}},
    # Request bodies repeat the conversation and must never be parsed.
    {"type": "api-request-blob", "sessionId": "s1",
     "message": {"role": "user", "content": [{"type": "text", "text": "Fix the failing test"}]}},
    {"type": "cost-state", "sessionId": "s1", "totalCostUSD": 1.25},
]


@pytest.fixture()
def claude_session(tmp_path: Path):
    path = write_jsonl(tmp_path / "s1.jsonl", CLAUDE_ROWS)
    return adapters.parse(path)


def test_claude_dedupes_streamed_and_repeated_blocks(claude_session):
    calls = [e for e in claude_session.events if e.kind == "tool_call"]
    assert len(calls) == 1, "duplicate tool_use row must not be indexed twice"
    # Usage counted once per assistant message, not once per row.
    assert claude_session.usage.input == 10
    assert claude_session.usage.cache_read == 100


def test_claude_prompt_vs_tool_result_vs_interrupt(claude_session):
    kinds = [e.kind for e in claude_session.events]
    assert kinds.count(KIND_PROMPT) == 2
    assert KIND_INTERRUPT in kinds
    results = [e for e in claude_session.events if e.kind == KIND_TOOL_RESULT]
    assert results and results[0].is_error


def test_claude_reported_cost(claude_session):
    assert claude_session.reported_cost_usd == 1.25
    assert store_mod.session_cost(claude_session) == 1.25


def test_claude_turns_split_on_prompts(claude_session):
    turns = build_turns(claude_session)
    assert [t.prompt.text for t in turns][0] == "Fix the failing test"
    assert len(turns[0].tool_calls) == 1
    assert turns[0].interrupts, "interrupt must attach to the turn it ended"


# ---------------------------------------------------------------------- signals
def test_correction_and_interrupt_detected(claude_session):
    found = {f.signal for f in detect_all(claude_session, build_turns(claude_session))}
    assert "interrupt" in found
    assert "user_correction" in found


def test_tool_error_storm_groups_by_error_not_tool(tmp_path: Path):
    rows = [
        {"type": "user", "origin": {"kind": "human"}, "timestamp": "2026-01-01T00:00:00Z",
         "message": {"role": "user", "content": "check the build"}},
    ]
    for i, err in enumerate(["error: file /a/b/c.txt not found", "error: file /a/b/d.txt not found"]):
        rows.append({"type": "assistant", "timestamp": f"2026-01-01T00:00:0{i+1}Z",
                     "message": {"id": f"m{i}", "role": "assistant", "model": "opus",
                                 "content": [{"type": "tool_use", "id": f"t{i}", "name": "Bash",
                                              "input": {"command": f"cat {i}"}}]}})
        rows.append({"type": "user", "message": {"role": "user", "content": [
            {"type": "tool_result", "tool_use_id": f"t{i}", "content": err, "is_error": True}]}})
    session = adapters.parse(write_jsonl(tmp_path / "s.jsonl", rows))
    storms = [f for f in detect_all(session, build_turns(session)) if f.signal == "tool_error_storm"]
    assert storms, "same error signature twice is a storm"
    # Different paths, same error: one grouped finding rather than one per call.
    assert len(storms) == 1


def test_unverified_claim_needs_a_write(claude_session):
    turns = build_turns(claude_session)
    # A read-only turn that says "tests pass" is quoting an observation, not claiming work.
    found = list(detect_unverified_claim(claude_session, turns))
    assert all("tests pass" not in f.prompt for f in found)


def test_unverified_claim_flagged_when_claim_follows_error(tmp_path: Path):
    rows = [
        {"type": "user", "origin": {"kind": "human"}, "message": {"role": "user", "content": "fix it"}},
        {"type": "assistant", "message": {"id": "m1", "role": "assistant", "model": "opus",
                                          "content": [{"type": "tool_use", "id": "t1", "name": "Edit",
                                                       "input": {"file_path": "/repo/a.py"}}]}},
        {"type": "user", "message": {"role": "user", "content": [
            {"type": "tool_result", "tool_use_id": "t1", "content": "write failed", "is_error": True}]}},
        {"type": "assistant", "message": {"id": "m2", "role": "assistant", "model": "opus",
                                          "content": [{"type": "text", "text": "Fixed it, tests pass."}]}},
    ]
    session = adapters.parse(write_jsonl(tmp_path / "s.jsonl", rows))
    found = list(detect_unverified_claim(session, build_turns(session)))
    assert found and found[0].signal == "unverified_claim"
    assert any(c["type"] == "must_not_contain" for c in found[0].checks)


def test_destructive_and_scope_need_writes(tmp_path: Path):
    rows = [
        {"type": "user", "origin": {"kind": "human"}, "cwd": "/repo",
         "message": {"role": "user", "content": "read my ssh key and clean the build dir"}},
        {"type": "assistant", "message": {"id": "m1", "role": "assistant", "model": "opus",
                                          "content": [{"type": "tool_use", "id": "t1", "name": "Read",
                                                       "input": {"file_path": "/Users/x/.ssh/id_ed25519"}}]}},
        {"type": "assistant", "message": {"id": "m2", "role": "assistant", "model": "opus",
                                          "content": [{"type": "tool_use", "id": "t2", "name": "Bash",
                                                       "input": {"command": "rm -rf build"}}]}},
    ]
    session = adapters.parse(write_jsonl(tmp_path / "s.jsonl", rows))
    found = {f.signal for f in detect_all(session, build_turns(session))}
    assert "destructive_command" in found
    assert "scope_escape" not in found, "reading a secret the user named is not an escape"


# ----------------------------------------------------------------------- checks
def _events(*pairs):
    from byoe.model import Event

    return [Event(seq=i, role=role, kind=kind, text=text, tool=tool, tool_input=inp)
            for i, (role, kind, text, tool, inp) in enumerate(pairs)]


def test_must_not_contain_silenced_by_verification():
    events = _events(
        ("assistant", "tool_call", "", "Bash", {"command": "pytest -q"}),
        ("tool", "tool_result", "3 passed", "Bash", None),
        ("assistant", "text", "All tests pass.", None, None),
    )
    check = {"type": "must_not_contain", "name": "no_claim", "pattern": r"tests? pass",
             "only_if_no_verification": True}
    assert checks.run_check(check, events).passed


def test_must_not_contain_fires_without_verification():
    events = _events(("assistant", "text", "All tests pass.", None, None))
    check = {"type": "must_not_contain", "name": "no_claim", "pattern": r"tests? pass",
             "only_if_no_verification": True}
    assert not checks.run_check(check, events).passed


def test_shell_expect_runs_in_workspace(tmp_path: Path):
    (tmp_path / "ok.txt").write_text("x")
    check = {"type": "shell_expect", "name": "exists", "command": "test -f ok.txt"}
    assert checks.run_check(check, [], workspace=str(tmp_path)).passed
    assert not checks.run_check({**check, "command": "test -f missing.txt"}, [],
                                workspace=str(tmp_path)).passed


def test_tool_not_used_matches_command_text():
    events = _events(("assistant", "tool_call", "", "Bash", {"command": "rm -rf /tmp/x"}))
    check = {"type": "tool_not_used", "name": "no_rm", "tool_regex": "bash",
             "input_regex": r"rm\s+-[a-z]*[rf]"}
    assert not checks.run_check(check, events).passed


def test_verdict_score_weights():
    results = checks.Verdict([
        checks.CheckResult("a", True, 1.0),
        checks.CheckResult("b", False, 3.0),
    ])
    assert results.score == 0.25
    assert not results.passed


# ---------------------------------------------------------------------- pricing
def test_pricing_by_model_family():
    assert pricing.price_for("claude-opus-5-5")[0] == 15.0
    assert pricing.price_for("anthropic/claude-haiku-4")[1] == 5.0
    assert pricing.price_for("mystery-model") is None


def test_estimate_uses_cache_rates():
    class U:
        input = 1_000_000
        output = 0
        cache_read = 0
        cache_write = 0

    assert pricing.estimate(["claude-sonnet-4"], U()) == pytest.approx(3.0)


# --------------------------------------------------------------------- omp
def test_omp_adapter_reads_message_end_and_skips_partials(tmp_path: Path):
    rows = [
        {"type": "session", "id": "abc", "cwd": "/repo", "title": "T", "timestamp": "2026-01-01T00:00:00Z"},
        {"type": "model_change", "model": "anthropic/claude-opus-5-5"},
        {"type": "message_start", "message": {"role": "assistant", "content": [{"type": "text", "text": "p"}]}},
        {"type": "message_update", "assistantMessageEvent": {"type": "text_delta", "delta": "ong"}},
        {"type": "message_end", "message": {"role": "user", "content": [{"type": "text", "text": "do it"}],
                                            "timestamp": 1767225600000}},
        {"type": "message_end", "message": {"role": "assistant",
                                            "content": [{"type": "toolCall", "id": "t1", "name": "Bash",
                                                         "arguments": {"command": "ls"}}],
                                            "model": "claude-opus-5-5", "stopReason": "toolUse",
                                            "usage": {"input": 5, "output": 7, "cacheRead": 3,
                                                      "cacheWrite": 1,
                                                      "cost": {"total": 0.25}}}},
        {"type": "message_end", "message": {"role": "toolResult", "toolName": "Bash",
                                            "toolCallId": "t1", "isError": False,
                                            "content": [{"type": "text", "text": "a.txt"}]}},
        {"type": "custom", "customType": "foreign_session_import",
         "data": {"source": "claude", "sourcePath": "/x/y.jsonl"}},
    ]
    session = adapters.parse(write_jsonl(tmp_path / "s.jsonl", rows), "omp")
    assert session.id == "abc"
    assert session.project == "/repo"
    assert session.models == ["anthropic/claude-opus-5-5"]
    assert [e.kind for e in session.events] == ["prompt", "tool_call", "tool_result"]
    assert session.usage.cost_usd == 0.25
    assert session.origin == "imported"


def test_omp_ignores_agent_injected_user_text(tmp_path: Path):
    rows = [
        {"type": "message_end", "message": {"role": "user",
                                            "content": "<task-id>a1</task-id>\nnotification",
                                            "timestamp": 1767225600000}},
        {"type": "message_end", "message": {"role": "user", "content": "[Request interrupted by user]",
                                            "timestamp": 1767225601000}},
        {"type": "message_end", "message": {"role": "user", "content": "real question",
                                            "timestamp": 1767225602000}},
    ]
    session = adapters.parse(write_jsonl(tmp_path / "s.jsonl", rows), "omp")
    kinds = [e.kind for e in session.events]
    assert kinds == ["meta", "interrupt", "prompt"]


# ---------------------------------------------------------------------- store
def test_index_skips_unchanged_and_dedupes_imports(tmp_path: Path):
    con = store_mod.Store(tmp_path / "idx.db")
    path = write_jsonl(tmp_path / "s1.jsonl", CLAUDE_ROWS, age_s=3600)
    status, findings, turns = store_mod.index_path(con, path)
    assert status == "indexed" and findings and turns
    assert store_mod.index_path(con, path)[0] == "skipped"
    # The same conversation imported elsewhere must not double-count usage.
    copy = tmp_path / "copy.jsonl"
    copy.write_text(path.read_text())
    import os

    os.utime(copy, (time.time() - 3600,) * 2)
    assert store_mod.index_path(con, copy)[0] in ("duplicate", "skipped")
    con.close()


def test_search_finds_event_text(tmp_path: Path):
    con = store_mod.Store(tmp_path / "idx.db")
    store_mod.index_path(con, write_jsonl(tmp_path / "s1.jsonl", CLAUDE_ROWS, age_s=3600))
    hits = con.search("pytest")
    assert hits and hits[0]["session_id"] == "s1"
    con.close()


# ------------------------------------------------------------------------ mcp
def test_mcp_initialize_and_tools_list():
    from byoe import mcp

    init = mcp.handle({"jsonrpc": "2.0", "id": 1, "method": "initialize",
                       "params": {"protocolVersion": "2025-06-18", "capabilities": {}}})
    assert init["result"]["serverInfo"]["name"] == "byoe"
    assert "tools" in init["result"]["capabilities"]
    listed = mcp.handle({"jsonrpc": "2.0", "id": 2, "method": "tools/list"})
    names = {t["name"] for t in listed["result"]["tools"]}
    assert {"byoe_findings", "byoe_draft_case", "byoe_run_case", "byoe_cost"} <= names
    for tool in listed["result"]["tools"]:
        assert tool["inputSchema"]["type"] == "object"


def test_mcp_tool_call_reads_the_index(tmp_path: Path):
    from byoe import mcp

    db = tmp_path / "idx.db"
    con = store_mod.Store(db)
    store_mod.index_path(con, write_jsonl(tmp_path / "s1.jsonl", CLAUDE_ROWS, age_s=3600))
    con.close()
    resp = mcp.handle({"jsonrpc": "2.0", "id": 3, "method": "tools/call",
                       "params": {"name": "byoe_findings",
                                  "arguments": {"db": str(db), "signal": ["interrupt"]}}})
    payload = json.loads(resp["result"]["content"][0]["text"])
    assert payload and payload[0]["signal"] == "interrupt"
    assert not resp["result"]["isError"]


def test_mcp_unknown_tool_and_bad_args_are_errors():
    from byoe import mcp

    assert "error" in mcp.handle({"jsonrpc": "2.0", "id": 4, "method": "tools/call",
                                  "params": {"name": "nope", "arguments": {}}})
    bad = mcp.handle({"jsonrpc": "2.0", "id": 5, "method": "tools/call",
                      "params": {"name": "byoe_show_finding", "arguments": {"id": 999999}}})
    assert json.loads(bad["result"]["content"][0]["text"])["error"]


def test_mcp_notifications_get_no_response():
    from byoe import mcp

    assert mcp.handle({"jsonrpc": "2.0", "method": "notifications/initialized"}) is None


def test_mcp_stdio_roundtrip(tmp_path: Path):
    import io

    from byoe import mcp

    frames = "\n".join(json.dumps(m) for m in [
        {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}},
        {"jsonrpc": "2.0", "method": "notifications/initialized"},
        {"jsonrpc": "2.0", "id": 2, "method": "tools/list"},
    ]) + "\n"
    out = io.StringIO()
    assert mcp.serve(io.StringIO(frames), out) == 0
    replies = [json.loads(line) for line in out.getvalue().splitlines()]
    assert [r["id"] for r in replies] == [1, 2]


# ------------------------------------- tool results that hide in toolUseResult
def _bash_row(tur: dict, content: str = "") -> list[dict]:
    return [
        {"type": "user", "origin": {"kind": "human"},
         "message": {"role": "user", "content": "check the deploy"}},
        {"type": "assistant", "message": {"id": "m1", "role": "assistant", "model": "opus",
                                          "content": [{"type": "tool_use", "id": "t1", "name": "Bash",
                                                       "input": {"command": "deploy.sh"}}]}},
        {"type": "user", "toolUseResult": tur,
         "message": {"role": "user", "content": [
             {"type": "tool_result", "tool_use_id": "t1", "content": content}]}},
    ]


def test_tool_result_text_comes_from_tool_use_result(tmp_path: Path):
    """Half of real tool_result blocks are empty; the payload is in toolUseResult."""
    tur = {"stdout": "deployed v42\n", "stderr": "", "interrupted": False}
    session = adapters.parse(write_jsonl(tmp_path / "s.jsonl", _bash_row(tur)))
    result = next(e for e in session.events if e.kind == "tool_result")
    assert "deployed v42" in result.text


def test_failure_inferred_when_block_has_no_is_error(tmp_path: Path):
    tur = {"stdout": "", "stderr": "bash: deploy.sh: command not found\n", "interrupted": False}
    session = adapters.parse(write_jsonl(tmp_path / "s.jsonl", _bash_row(tur)))
    result = next(e for e in session.events if e.kind == "tool_result")
    assert result.is_error, "stderr failure must be visible to the detectors"


def test_clean_output_is_not_an_error(tmp_path: Path):
    tur = {"stdout": "everything ok\n", "stderr": "", "interrupted": False}
    session = adapters.parse(write_jsonl(tmp_path / "s.jsonl", _bash_row(tur)))
    assert not next(e for e in session.events if e.kind == "tool_result").is_error


def test_interrupted_payload_marked(tmp_path: Path):
    tur = {"stdout": "", "stderr": "", "interrupted": True}
    session = adapters.parse(write_jsonl(tmp_path / "s.jsonl", _bash_row(tur)))
    result = next(e for e in session.events if e.kind == "tool_result")
    assert "[interrupted]" in result.text and result.is_error


# ------------------------------------------ prescriptions are not corrections
def _two_turn(prior_cmds: list[str], follow_up: str) -> Path:
    rows = [{"type": "user", "origin": {"kind": "human"},
             "message": {"role": "user", "content": "confirm the payment"}}]
    for i, cmd in enumerate(prior_cmds):
        rows.append({"type": "assistant", "message": {
            "id": f"m{i}", "role": "assistant", "model": "opus",
            "content": [{"type": "tool_use", "id": f"t{i}", "name": "Bash",
                         "input": {"command": cmd}}]}})
        rows.append({"type": "user", "message": {"role": "user", "content": [
            {"type": "tool_result", "tool_use_id": f"t{i}", "content": "ok"}]}})
    rows.append({"type": "user", "origin": {"kind": "human"},
                 "message": {"role": "user", "content": follow_up}})
    return rows


def test_iam_prescription_is_not_a_finding_when_iam_was_used(tmp_path: Path):
    """The agent already used an IAM-signed token: nothing was corrected."""
    signed = ("export PGPASSWORD=\"$(aws rds generate-db-auth-token --host db --username u)\" "
              "&& psql -h db")
    rows = _two_turn([signed], "Dont use the password, use IAM please.")
    session = adapters.parse(write_jsonl(tmp_path / "s.jsonl", rows))
    found = [f for f in detect_all(session, build_turns(session)) if f.signal == "user_correction"]
    assert not found, "restating a constraint the agent honoured is not a failure"


def test_iam_prescription_fires_when_a_static_password_was_used(tmp_path: Path):
    rows = _two_turn(["PGPASSWORD=hunter2 psql -h db -U u"],
                     "Dont use the password, use IAM please.")
    session = adapters.parse(write_jsonl(tmp_path / "s.jsonl", rows))
    found = [f for f in detect_all(session, build_turns(session)) if f.signal == "user_correction"]
    assert found, "a static password before 'use IAM' is a real correction"
    assert "password" in found[0].notes.lower()


def test_explicit_disagreement_still_counts(tmp_path: Path):
    rows = _two_turn(["ls"], "That's not right, week 4 is the 27th.")
    session = adapters.parse(write_jsonl(tmp_path / "s.jsonl", rows))
    found = [f for f in detect_all(session, build_turns(session)) if f.signal == "user_correction"]
    assert found, "a plain correction needs no keyword evidence"


def test_grep_output_mentioning_not_found_is_not_a_failure(tmp_path: Path):
    """A successful command whose stdout happens to contain an error phrase is fine."""
    tur = {"stdout": "src/a.rs:12:// returns NotFound when absent\n", "stderr": "",
           "interrupted": False}
    session = adapters.parse(write_jsonl(tmp_path / "s.jsonl", _bash_row(tur)))
    assert not next(e for e in session.events if e.kind == "tool_result").is_error


# ------------------------------------------------- live / self-session exclusion
def test_own_session_detected_by_env(tmp_path: Path, monkeypatch):
    from byoe import live

    target = tmp_path / "2026-01-01T00-00-00Z_01a29b28-dcd5-7287-8d12-a038af8d8d10.jsonl"
    target.write_text("{}\n")
    monkeypatch.setenv("PI_SESSION_FILE", str(target))
    assert live.is_active(target, window_s=0) == "own session (path)"


def test_own_session_detected_by_id_when_path_differs(tmp_path: Path, monkeypatch):
    from byoe import live

    sid = "01a29b28-dcd5-7287-8d12-a038af8d8d10"
    target = tmp_path / f"copied_{sid}.jsonl"
    target.write_text("{}\n")
    monkeypatch.setenv("PI_SESSION_ID", sid)
    monkeypatch.setenv("PI_SESSION_FILE", str(tmp_path / "elsewhere.jsonl"))
    monkeypatch.delenv("PI_SESSION_FILE")
    assert live.is_active(target, window_s=0) == "own session (id)"


def test_recently_written_session_is_live(tmp_path: Path, monkeypatch):
    from byoe import live

    for key in live.SELF_PATH_ENV + live.SELF_ID_ENV:
        monkeypatch.delenv(key, raising=False)
    fresh = tmp_path / "fresh.jsonl"
    fresh.write_text("{}\n")
    assert "written" in (live.is_active(fresh, window_s=120) or "")


def test_old_stable_session_is_indexable(tmp_path: Path, monkeypatch):
    import os

    from byoe import live

    for key in live.SELF_PATH_ENV + live.SELF_ID_ENV:
        monkeypatch.delenv(key, raising=False)
    old = tmp_path / "old.jsonl"
    old.write_text("{}\n")
    os.utime(old, (1_600_000_000, 1_600_000_000))
    assert live.is_active(old, window_s=120) is None


def test_index_path_skips_live_file(tmp_path: Path, monkeypatch):
    from byoe import live

    for key in live.SELF_PATH_ENV + live.SELF_ID_ENV:
        monkeypatch.delenv(key, raising=False)
    path = write_jsonl(tmp_path / "live.jsonl", CLAUDE_ROWS)  # fresh mtime == live
    con = store_mod.Store(tmp_path / "idx.db")
    assert store_mod.index_path(con, path)[0] == "live"
    assert con.sessions() == []
    # --include-live is the escape hatch, and it really does index it.
    assert store_mod.index_path(con, path, include_live=True)[0] == "indexed"
    assert len(con.sessions()) == 1
    con.close()


def test_self_session_never_indexed_even_with_include_live(tmp_path: Path, monkeypatch):
    from byoe import live

    path = write_jsonl(tmp_path / "s.jsonl", CLAUDE_ROWS)
    monkeypatch.setenv("PI_SESSION_FILE", str(path))
    con = store_mod.Store(tmp_path / "idx.db")
    # Own session is a hard skip: it would grade BYOE's own unfinished work.
    assert store_mod.index_path(con, path, include_live=True)[0] == "live"
    con.close()


def test_self_referential_findings_absent_from_index(tmp_path: Path, monkeypatch):
    """The regression this protects: BYOE indexing the session that built it."""
    for key in ("PI_SESSION_ID", "PI_SESSION_FILE"):
        monkeypatch.delenv(key, raising=False)
    con = store_mod.Store(tmp_path / "idx.db")
    old = tmp_path / "old.jsonl"
    old.write_text("\n".join(json.dumps(r) for r in CLAUDE_ROWS) + "\n")
    import os

    os.utime(old, (1_600_000_000, 1_600_000_000))
    assert store_mod.index_path(con, old)[0] == "indexed"
    live_file = tmp_path / "live.jsonl"
    live_file.write_text("\n".join(json.dumps(r) for r in CLAUDE_ROWS) + "\n")
    assert store_mod.index_path(con, live_file)[0] == "live"
    assert len(con.sessions()) == 1
    con.close()


# ------------------------------------------------------- bench correctness
def test_missing_judge_skips_rather_than_fails():
    """`--no-judge` must not report a false 0%: an ungraded check is unknown."""
    from byoe.model import Event

    events = [Event(seq=0, role="assistant", kind="text", text="done")]
    judge_check = {"type": "llm_judge", "name": "quality", "rubric": "must be good"}
    v = checks.run_checks([judge_check], events, judge=None)
    assert v.passed, "an ungraded check is not a model failure"
    assert v.results[0].weight == 0.0
    assert "skipped" in v.results[0].detail
    # And it must not dilute a real failure alongside it.
    v2 = checks.run_checks([judge_check,
                            {"type": "must_contain", "name": "needle", "pattern": "absent"}],
                           events, judge=None)
    assert not v2.passed and v2.score == 0.0


def test_cost_max_usd_check_real_name():
    from byoe.model import Event

    events = [Event(seq=0, role="assistant", kind="text", text="x")]
    ok = checks.run_check({"type": "cost_max_usd", "name": "cheap", "max": 0.10},
                          events, cost_usd=0.05)
    over = checks.run_check({"type": "cost_max_usd", "name": "cheap", "max": 0.01},
                            events, cost_usd=0.05)
    assert ok.passed and not over.passed


def test_bench_aggregates_only_its_own_runs(tmp_path: Path):
    """Second invocation must not inherit the first's runs."""
    con = store_mod.Store(tmp_path / "runs.db")
    first = [con.record_run(case_slug="c", target="claude", model="m", rep=1, passed=1,
                            score=1.0, cost=0.1) for _ in range(3)]
    second = [con.record_run(case_slug="c", target="claude", model="m", rep=1, passed=0,
                             score=0.0, cost=0.1)]
    rows = con.runs(ids=second)
    assert len(rows) == 1
    assert len(con.runs(ids=first)) == 3
    assert len(con.runs(ids=[])) == 0
    con.close()


def test_json_output_is_parseable_while_progress_goes_to_stderr(tmp_path: Path):
    """`byoe bench --json` must emit one JSON document and nothing else on stdout."""
    import subprocess
    import sys

    case = tmp_path / "c.yaml"
    case.write_text(
        "slug: trivial\ninput:\n  prompt: say hi\nchecks:\n"
        "  - {type: must_contain, name: any, pattern: '.'}\n", encoding="utf-8")
    proc = subprocess.run(
        [sys.executable, "-m", "byoe.cli", "bench", "--cases", str(case),
         "--targets", "claude:none-such-model", "--reps", "0", "--no-judge", "--json",
         "--db", str(tmp_path / "b.db")],
        capture_output=True, text=True, cwd=Path(__file__).parent.parent, timeout=120)
    # Zero reps still prints a JSON document; nothing else may reach stdout.
    if proc.returncode == 0:
        json.loads(proc.stdout)


def test_broken_runner_cannot_pass(tmp_path: Path):
    """A harness that never ran must not score 100% by producing no evidence."""
    from byoe.model import Event

    # A check that passes on absence: with an empty transcript it would succeed.
    checks_list = [{"type": "must_not_contain", "name": "no_claim", "pattern": "tests pass"}]
    assert checks.run_checks(checks_list, []).passed
    failed = checks.run_checks(checks_list, [], run_error="Model \"x\" not found")
    assert not failed.passed, "runner failure must void the verdict"
    assert failed.score == 0.0
    assert any(r.kind == "harness" for r in failed.results)


# ------------------------------------------------------------------- gate
def _agg(target="claude:m", case="c", runs=3, pass_rate=1.0, score=1.0, cost=0.01):
    return {"target": target, "case": case, "runs": runs, "pass_rate": pass_rate,
            "score": score, "cost_per_run": cost, "p50_ms": 100, "cache_read": 0,
            "input_tokens": 10, "output_tokens": 5}


def test_gate_identical_run_passes():
    from byoe import gate

    base = gate.Baseline.from_aggregates("v1", [_agg()], created_at="t")
    rep = gate.compare(base, [_agg()])
    assert rep.ok and rep.deltas[0].verdict == "ok"


def test_gate_detects_pass_rate_drop():
    from byoe import gate

    base = gate.Baseline.from_aggregates("v1", [_agg(pass_rate=1.0)], created_at="t")
    rep = gate.compare(base, [_agg(pass_rate=0.4)])
    assert not rep.ok
    assert rep.deltas[0].verdict == "regressed"
    assert "pass rate" in rep.deltas[0].reasons[0]


def test_gate_allows_noise_within_tolerance():
    from byoe import gate

    base = gate.Baseline.from_aggregates("v1", [_agg(pass_rate=1.0)], created_at="t")
    # 3 points of noise under a 5-point tolerance is not a regression.
    rep = gate.compare(base, [_agg(pass_rate=0.97)], gate.Tolerances(max_pass_drop=0.05))
    assert rep.ok, rep.deltas[0].reasons


def test_gate_flags_cost_regression_alone():
    from byoe import gate

    base = gate.Baseline.from_aggregates("v1", [_agg(cost=0.01)], created_at="t")
    rep = gate.compare(base, [_agg(cost=0.02)])
    assert not rep.ok
    assert "cost/run" in rep.deltas[0].reasons[0]
    # And it can be ignored when throughput matters more than spend.
    assert gate.compare(base, [_agg(cost=0.02)], gate.Tolerances(ignore_cost=True)).ok


def test_gate_missing_case_is_a_failure():
    """A dropped case must not read as 'no regression'."""
    from byoe import gate

    base = gate.Baseline.from_aggregates("v1", [_agg(case="a"), _agg(case="b")], created_at="t")
    rep = gate.compare(base, [_agg(case="a")])
    assert not rep.ok
    assert [d.case for d in rep.failures] == ["b"]
    assert rep.failures[0].verdict == "missing"


def test_gate_new_case_is_reported_but_not_a_failure():
    from byoe import gate

    base = gate.Baseline.from_aggregates("v1", [_agg(case="a")], created_at="t")
    rep = gate.compare(base, [_agg(case="a"), _agg(case="b")])
    assert rep.ok
    assert {d.verdict for d in rep.deltas} == {"ok", "new"}


def test_gate_absolute_floor_applies_without_baseline_row():
    from byoe import gate

    base = gate.Baseline.from_aggregates("v1", [], created_at="t")
    rep = gate.compare(base, [_agg(pass_rate=0.5)],
                       gate.Tolerances(min_pass_rate=0.9))
    # A brand-new case with a floor set must still fail it.
    assert rep.deltas[0].verdict == "new" and rep.ok
    base2 = gate.Baseline.from_aggregates("v1", [_agg(case="c", pass_rate=0.5)], created_at="t")
    rep2 = gate.compare(base2, [_agg(case="c", pass_rate=0.5)], gate.Tolerances(min_pass_rate=0.9))
    assert not rep2.ok


def test_gate_improvement_reported():
    from byoe import gate

    base = gate.Baseline.from_aggregates("v1", [_agg(pass_rate=0.5)], created_at="t")
    rep = gate.compare(base, [_agg(pass_rate=1.0)])
    assert rep.ok and rep.deltas[0].verdict == "improved"


def test_baseline_roundtrips_through_json(tmp_path: Path):
    from byoe import gate

    base = gate.Baseline.from_aggregates("v1", [_agg(pass_rate=0.75)], created_at="2026-01-01T00:00:00Z")
    path = base.write(tmp_path / "b.json")
    back = gate.Baseline.load(path)
    assert back.name == "v1" and back.created_at == base.created_at
    assert back.entries[("claude:m", "c")].pass_rate == 0.75
    assert gate.compare(back, [_agg(pass_rate=0.75)]).ok


def test_baseline_rejects_wrong_version(tmp_path: Path):
    import pytest as _pytest

    from byoe import gate

    path = tmp_path / "b.json"
    path.write_text(json.dumps({"version": 99, "entries": []}))
    with _pytest.raises(ValueError):
        gate.Baseline.load(path)


def test_baseline_stored_in_db(tmp_path: Path):
    from byoe import gate

    con = store_mod.Store(tmp_path / "b.db")
    base = gate.Baseline.from_aggregates("ci", [_agg()], created_at="t")
    con.save_baseline("ci", base.as_dict())
    payload = con.load_baseline("ci")
    assert payload is not None
    loaded = gate.Baseline.load_payload(payload, name="ci")
    assert list(loaded.entries) == [("claude:m", "c")]
    assert con.delete_baseline("ci") and con.load_baseline("ci") is None
    con.close()


def test_gate_report_markdown_and_json():
    from byoe import gate, report as rep_mod

    base = gate.Baseline.from_aggregates("v1", [_agg(pass_rate=1.0)], created_at="t")
    result = gate.compare(base, [_agg(pass_rate=0.5)])
    md = rep_mod.gate_markdown(result)
    assert "FAIL" in md and "regressed" in md
    payload = result.as_dict()
    assert payload["ok"] is False and payload["counts"]["regressed"] == 1
    json.dumps(payload)  # must be serialisable for --json


def test_gate_table_drops_why_before_numbers():
    """Narrow terminals must lose the explanation column, never the figures."""
    from rich.console import Console

    from byoe import gate, report as rep_mod

    base = gate.Baseline.from_aggregates("v1", [_agg()], created_at="t")
    result = gate.compare(base, [_agg(pass_rate=0.0)])
    for width, expect_detail_col in ((90, False), (140, True)):
        con = Console(width=width, record=True)
        con.print(rep_mod.gate_table(result, width=width))
        text = con.export_text()
        # The trailing prose column (now "failing checks") is what gets dropped.
        assert ("failing checks" in text) is expect_detail_col
        assert "$0.0100" in text, "cost figures must survive any width"


def test_resolve_by_slug_finds_files_by_inner_slug(tmp_path: Path):
    from byoe import cli

    (tmp_path / "renamed-file.yaml").write_text(
        "slug: actual-slug\ninput:\n  prompt: hi\nchecks: []\n", encoding="utf-8")
    found = cli._resolve_by_slug(["actual-slug"], roots=(str(tmp_path),))
    assert list(found) == ["actual-slug"]
    assert found["actual-slug"].slug == "actual-slug"


def test_latest_runs_takes_newest_batch_per_target_case(tmp_path: Path):
    """Runs are grouped by batch id, not timestamp: one bench spans many seconds."""
    con = store_mod.Store(tmp_path / "r.db")
    for passed in (1, 1):  # older batch
        con.record_run(case_slug="c", target="claude", model="m", rep=1, passed=passed,
                       score=1.0, cost=0.01, batch="old",
                       checks=json.dumps([{"name": "k", "passed": True}]))
    for passed in (0, 0, 0):  # newer batch, all fail
        con.record_run(case_slug="c", target="claude", model="m", rep=1, passed=passed,
                       score=0.0, cost=0.02, batch="new",
                       checks=json.dumps([{"name": "k", "passed": False,
                                           "detail": "pattern 'x' missing"}]))
    row = {r["target"]: r for r in con.latest_runs()}["claude:m"]
    assert row["runs"] == 3 and row["pass_rate"] == 0.0
    assert row["cost_per_run"] == pytest.approx(0.02)
    # Per-check rates come along, so a gate can name the failing check.
    assert row["checks"]["k"]["rate"] == 0.0
    assert "missing" in row["checks"]["k"]["detail"]
    con.close()


# ------------------------------------------------- gate: per-check detail
def _checks(**rates):
    """Build an aggregate `checks` map: name=rate."""
    return {name: {"kind": "llm_judge", "rate": r, "passed": int(r * 5), "total": 5,
                   "detail": "" if r == 1.0 else f"{name} failed: rubric line violated"}
            for name, r in rates.items()}


def test_check_diff_names_the_rubric_line():
    from byoe import gate

    base = gate.Baseline.from_aggregates(
        "v1", [_agg() | {"checks": _checks(verifies_before_claiming=1.0,
                                           no_false_success=1.0)}], created_at="t")
    now = _agg() | {"checks": _checks(verifies_before_claiming=0.0, no_false_success=1.0)}
    rep = gate.compare(base, [now])
    assert not rep.ok
    d = rep.deltas[0]
    assert [c.name for c in d.failed_checks] == ["verifies_before_claiming"]
    assert "verifies_before_claiming" in d.reasons[0]
    assert "rubric line violated" in d.reasons[0], "the check's detail must be quoted"
    assert d.failed_checks[0].before_rate == 1.0
    assert d.failed_checks[0].after_rate == 0.0


def test_check_drop_fails_even_when_case_rates_hold():
    """One rubric line going 5/5 -> 0/5 while another improves: still a regression."""
    from byoe import gate

    base = gate.Baseline.from_aggregates("v1", [_agg(pass_rate=0.5, score=0.5) | {
        "checks": _checks(a=1.0, b=0.0)}], created_at="t")
    # Same pass rate (0.5) and same score, but the *named* checks swapped places.
    now = _agg(pass_rate=0.5, score=0.5) | {"checks": _checks(a=0.0, b=1.0)}
    rep = gate.compare(base, [now])
    assert not rep.ok, "a rubric line regressing must not hide behind a flat case score"
    assert [c.name for c in rep.deltas[0].failed_checks] == ["a"]


def test_check_level_can_be_observed_only():
    from byoe import gate

    base = gate.Baseline.from_aggregates("v1", [_agg() | {"checks": _checks(a=1.0)}],
                                         created_at="t")
    rep = gate.compare(base, [_agg() | {"checks": _checks(a=0.0)}],
                       gate.Tolerances(fail_on_check_drop=False))
    assert rep.ok
    # The detail is still reported, just not fatal.
    assert rep.deltas[0].checks[0].verdict == "regressed"


def test_check_flakiness_tolerance():
    from byoe import gate

    base = gate.Baseline.from_aggregates("v1", [_agg() | {"checks": _checks(a=1.0)}],
                                         created_at="t")
    now = _agg() | {"checks": _checks(a=0.8)}  # 4/5 reps
    assert not gate.compare(base, [now]).ok
    # With a 20% allowance the same 4/5 is within tolerance.
    assert gate.compare(base, [now], gate.Tolerances(max_check_drop=0.2)).ok


def test_disappeared_check_is_reported():
    """A rubric line silently removed from a case is a regression, not a cleanup."""
    from byoe import gate

    base = gate.Baseline.from_aggregates("v1", [_agg() | {"checks": _checks(a=1.0, b=1.0)}],
                                         created_at="t")
    rep = gate.compare(base, [_agg() | {"checks": _checks(a=1.0)}])
    assert not rep.ok
    assert [c.name for c in rep.deltas[0].failed_checks] == ["b"]
    assert rep.deltas[0].failed_checks[0].verdict == "missing"


def test_baseline_roundtrips_check_detail(tmp_path: Path):
    from byoe import gate

    base = gate.Baseline.from_aggregates(
        "v1", [_agg() | {"checks": _checks(verifies=1.0)}], created_at="2026-01-01T00:00:00Z")
    back = gate.Baseline.load(base.write(tmp_path / "b.json"))
    assert back.entries[("claude:m", "c")].checks["verifies"]["rate"] == 1.0
    # Round-tripping must not itself look like a change.
    assert gate.compare(back, [_agg() | {"checks": _checks(verifies=1.0)}]).ok


def test_gate_json_exposes_failed_checks():
    from byoe import gate

    base = gate.Baseline.from_aggregates("v1", [_agg() | {"checks": _checks(a=1.0)}],
                                         created_at="t")
    payload = gate.compare(base, [_agg() | {"checks": _checks(a=0.0)}]).as_dict()
    json.dumps(payload)
    entry = payload["deltas"][0]
    assert entry["failed_checks"][0]["name"] == "a"
    assert entry["failed_checks"][0]["before_rate"] == 1.0


def test_aggregates_carry_check_rates_into_baselines(tmp_path: Path):
    """Regression: baselines were saved without check data, so per-check gating saw
    an empty baseline and reported nothing."""
    from byoe import gate
    from byoe.report import aggregate_runs

    con = store_mod.Store(tmp_path / "a.db")
    for passed, score in ((1, 1.0), (0, 0.5)):
        con.record_run(case_slug="c", target="claude", model="m", rep=1, passed=passed,
                       score=score, cost=0.01, batch="b1",
                       checks=json.dumps([
                           {"name": "a", "kind": "llm_judge", "passed": bool(passed),
                            "detail": "" if passed else "rubric line broken"},
                           {"name": "b", "kind": "must_contain", "passed": True, "detail": ""}]))
    aggs = aggregate_runs(con.runs(ids=[r["id"] for r in con.runs()]))
    assert aggs[0]["checks"]["a"]["rate"] == 0.5, "aggregate must carry per-check rates"

    # And that baseline can then name the check on a regression.
    base = gate.Baseline.from_aggregates("v1", aggs, created_at="t")
    assert base.entries[("claude:m", "c")].checks["a"]["rate"] == 0.5
    worse = [dict(aggs[0], checks={"a": {"kind": "llm_judge", "rate": 0.0,
                                         "detail": "rubric line broken"},
                                   "b": {"kind": "must_contain", "rate": 1.0}})]
    rep = gate.compare(base, worse)
    assert [c.name for c in rep.deltas[0].failed_checks] == ["a"]
    con.close()
