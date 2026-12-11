"""Offline cache requests, cold-write budgets and warm-read accounting for both workflows."""
import copy
import json
from types import SimpleNamespace

import pytest
from PIL import Image

from mesh_jig import agent, anthropic_sweep as native, cli, gauntlet, llm, metrics, rig_agent, visual_agent
from mesh_jig.gauntlet_sweep import Meter, estimate_cost
from test_anthropic_sweep import events, stream_events
from test_gauntlet import seed, fake_eval
from test_rig_agent import root as rig_root


def api(kind="native"):
    if kind == "native":
        return llm.Backend("anthropic", gauntlet.URL, "claude-opus-5-5", "offline")
    if kind == "router":
        return llm.Backend("openrouter", llm.DEFAULT_URL, "anthropic/claude-opus-5.5", "offline")
    return llm.Backend("local", "http://localhost:1234/v1", "local", "offline")


def marked(body):
    return "cache_control" in json.dumps(body)


TOOL = [{"type": "function", "function": {"name": "submit", "description": "", "parameters": {"type": "object"}}}]


def test_native_breakpoints_keep_images_and_previous_request_beyond_lookback_without_mutation():
    picture = {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}}
    msgs = [{"role": "system", "content": "rules"},
            {"role": "user", "content": [{"type": "text", "text": "brief"}, picture]},
            {"role": "assistant", "content": "first"},
            {"role": "user", "content": "previous request endpoint"}]
    previous = native.payload(msgs, TOOL, {}, api().model, 10)
    msgs += [{"role": "assistant", "content": "second"},
             {"role": "user", "content": [copy.deepcopy(picture) for _ in range(25)]}]
    original = copy.deepcopy(msgs)
    body = native.payload(msgs, TOOL, {}, api().model, 10)
    assert msgs == original
    assert body["system"][-1]["cache_control"] == {"type": "ephemeral", "ttl": "5m"}
    users = [m for m in body["messages"] if m["role"] == "user"]
    assert all(m["content"][-1]["cache_control"]["ttl"] == "5m" for m in users)
    assert users[0]["content"][-1]["type"] == "image"
    assert users[1]["content"] == previous["messages"][-1]["content"]
    assert len(users[-1]["content"]) == 25
    assert json.dumps(body).count('"cache_control"') == 4
    assert not marked(native.payload(msgs, TOOL, {}, api().model, 10, cache=False))


@pytest.mark.parametrize("kind,mode,expected", [
    ("native", "auto", True), ("router", "auto", True), ("local", "auto", False),
    ("native", "off", False), ("router", "off", False), ("local", "on", True),
])
@pytest.mark.parametrize("workflow", ["visual", "rig"])
def test_cache_policy(tmp_path, seed, monkeypatch, kind, mode, expected, workflow):
    factories, loops = [], []
    def factory(*a, **kw):
        factories.append(kw)
        return lambda *a: pytest.fail("the fake loop must not dispatch")
    def loop(*a, **kw):
        loops.append(kw)
        return {"final": None, "done": False}
    monkeypatch.setattr(native, "chat_for", factory)
    monkeypatch.setattr(agent, "chat_for", factory)
    monkeypatch.setattr(gauntlet, "run", loop)
    monkeypatch.setattr(rig_agent, "run", loop)
    if workflow == "visual":
        result, _ = visual_agent.run(seed, api(kind), cache=mode, log=lambda s: None)
    else:
        result, _ = rig_agent.drive(tmp_path, api(kind), cache=mode, log=lambda s: None)
        assert loops[0]["keep_images"] == (None if expected else rig_agent.KEEP_IMAGE_TURNS)
    assert factories[0]["cache"] is expected
    assert result["cache"] == mode
    assert result["cached_tokens"] is None  # no calls is not a measured zero


def test_native_cold_write_and_warm_read_match_budget_meter_and_stage_metrics(tmp_path):
    counts = iter([
        {"input_tokens": 100, "cache_read_input_tokens": 0, "cache_creation_input_tokens": 900,
         "cache_creation": {"ephemeral_5m_input_tokens": 900, "ephemeral_1h_input_tokens": 0}},
        {"input_tokens": 50, "cache_read_input_tokens": 900, "cache_creation_input_tokens": 50},
    ])
    bodies = []
    def opener(req, **kw):
        bodies.append(json.loads(req.data))
        response = events()
        response[0]["message"]["usage"] = next(counts)
        return stream_events(response)
    budget = native.Budget(tmp_path / "budget.json", 10)
    meter = Meter(native.chat_for(api(), budget, "test", opener=opener), tmp_path, api().model)
    with metrics.stage(tmp_path / "metrics", "model"):
        first, cold = meter([{"role": "user", "content": "reference"}], TOOL)
        _, warm = meter([{"role": "user", "content": "reference"}, first,
                         {"role": "tool", "tool_call_id": "call1", "content": "brief"}], TOOL)
    assert cold["prompt_tokens"] == warm["prompt_tokens"] == 1000
    assert cold["prompt_tokens_details"]["cache_write_tokens"] == 900
    assert warm["prompt_tokens_details"]["cached_tokens"] == 900
    # Opus: fresh input $4/M, five-minute writes $5/M, reads $0.20/M, output $20/M.
    assert estimate_cost(cold, api().model) == pytest.approx(.0069)
    assert estimate_cost(warm, api().model) == pytest.approx(.00263)
    assert budget.committed() == pytest.approx(.00953)
    account = meter.summary()
    assert account["estimated_usd"] == pytest.approx(budget.committed())
    assert account["prompt_tokens"] == 2000 and account["cached_tokens"] == 900
    assert account["cache_write_tokens"] == 950 and account["cache_read_fraction"] == .45
    rows = [e["usage"] for e in metrics.read(tmp_path / "metrics") if "usage" in e]
    assert sum(r["input_tokens"] for r in rows) == 2000
    assert sum(r["cache_write_tokens"] for r in rows) == 950
    assert all(marked(b) for b in bodies)


def test_cold_cache_reservation_covers_entire_input_and_survives_restart(tmp_path):
    budget = native.Budget(tmp_path / "budget.json", 7)
    ticket = budget.reserve(65536, "all cold", cache=True)
    assert budget.committed() == pytest.approx(6.81072)
    restored = native.Budget(budget.path, 7)
    restored.settle(ticket, {"input_tokens": 0, "cache_read_input_tokens": 0,
                            "cache_creation_input_tokens": 1_100_000, "output_tokens": 65536})
    assert restored.entries[ticket]["state"] == "completed"
    assert restored.committed() == pytest.approx(6.81072)


def test_cache_write_budget_can_block_before_http_even_when_uncached_reservation_would_fit(tmp_path):
    budget = native.Budget(tmp_path / "budget.json", 6)
    with pytest.raises(llm.LLMError, match="budget stop"):
        native.chat_for(api(), budget, "cold", opener=lambda *a, **kw: pytest.fail("must not dispatch"))(
            [{"role": "user", "content": "hello"}], [])
    assert budget.committed() == 0


@pytest.mark.parametrize("raw", [
    {"input_tokens": 1, "output_tokens": 1, "cache_creation_input_tokens": -1},
    {"input_tokens": 1, "output_tokens": 1, "cache_read_input_tokens": float("nan")},
    {"input_tokens": True, "output_tokens": 1},
    {"input_tokens": 1, "output_tokens": 1, "cache_creation_input_tokens": 10,
     "cache_creation": {"ephemeral_5m_input_tokens": 9, "ephemeral_1h_input_tokens": 0}},
])
def test_invalid_usage_cannot_release_a_reservation(tmp_path, raw):
    budget = native.Budget(tmp_path / "budget.json", 7)
    ticket = budget.reserve(65536, "invalid", cache=True)
    with pytest.raises(llm.LLMError):
        budget.settle(ticket, {"cache_read_input_tokens": 0, "cache_creation_input_tokens": 0, **raw})
    assert budget.entries[ticket]["state"] == "reserved"
    assert budget.committed() == pytest.approx(6.81072)


def test_missing_cache_usage_keeps_the_full_reservation(tmp_path):
    budget = native.Budget(tmp_path / "budget.json", 7)
    ticket = budget.reserve(65536, "missing", cache=True)
    with pytest.raises(llm.LLMError, match="missing cache usage"):
        budget.settle(ticket, {"input_tokens": 100, "output_tokens": 100})
    assert budget.committed() == pytest.approx(6.81072)


def test_known_mixed_ttls_are_priced_but_unknown_ttl_is_not_guessed():
    raw = {"input_tokens": 100, "cache_read_input_tokens": 500,
           "cache_creation_input_tokens": 400, "output_tokens": 100,
           "cache_creation": {"ephemeral_5m_input_tokens": 300, "ephemeral_1h_input_tokens": 100}}
    assert estimate_cost(native.normalize_usage(raw), api().model) == pytest.approx(.0048)
    raw.pop("cache_creation")
    with pytest.raises(llm.LLMError, match="TTL"):
        native.normalize_usage(raw)
    assert estimate_cost({"prompt_tokens": 1000, "completion_tokens": 100,
                          "prompt_tokens_details": {"cached_tokens": 800, "cache_write_tokens": 300,
                                                   "cache_write_tokens_5m": 300}}, api().model) is None


def test_missing_cache_counters_or_failed_calls_are_unknown_not_zero(tmp_path):
    replies = iter([({"content": "ok"}, {"prompt_tokens": 100, "completion_tokens": 10})])
    meter = Meter(lambda *a: next(replies), tmp_path)
    meter([], [])
    assert meter.summary()["cached_tokens"] is None
    assert meter.summary()["cache_read_fraction"] is None
    with pytest.raises(StopIteration):
        meter([], [])
    assert meter.summary()["unpriced_calls"] == 1
    assert meter.summary()["cache_read_calls"] == 0


def test_inconsistent_disjoint_cache_totals_are_unavailable(tmp_path):
    usage = {"prompt_tokens": 100, "completion_tokens": 1,
             "prompt_tokens_details": {"cached_tokens": 80, "cache_write_tokens": 60}}
    normalized = metrics.normalize(usage)
    assert normalized["input_tokens"] == 100
    assert normalized["cache_read_tokens"] is normalized["cache_write_tokens"] is None
    meter = Meter(lambda *a: ({"content": "ok"}, usage), tmp_path)
    meter([], [])
    assert meter.summary()["cached_tokens"] is None
    assert meter.summary()["cache_read_fraction"] is None


@pytest.mark.parametrize("mode", ["on", "off"])
@pytest.mark.parametrize("workflow", ["visual", "rig"])
def test_cli_passes_cache_option_to_visual_and_rig(seed, tmp_path, monkeypatch, mode, workflow):
    calls = []
    monkeypatch.setattr(llm, "resolve_backend", lambda **kw: api("router"))
    monkeypatch.setattr(rig_agent, "problems", lambda *a: [])
    def run(*a, **kw):
        calls.append(kw)
        return {"done": True, "final": "a01"}, tmp_path
    module = visual_agent if workflow == "visual" else rig_agent
    monkeypatch.setattr(module, "run" if workflow == "visual" else "drive", run)
    monkeypatch.setattr(module, "summary", lambda *a: "ok")
    assert cli.main(["agent", str(seed.root), "--workflow", workflow, "--cache", mode]) == 0
    assert calls[0]["cache"] == mode


@pytest.mark.parametrize("mode", ["auto", "off"])
def test_rig_native_requests_preserve_opening_images_only_while_caching(rig_root, monkeypatch, mode):
    bodies = []
    factory = native.chat_for
    call = rig_agent.Tools.call
    picture = rig_root / "sample.png"
    Image.new("RGB", (8, 8), "green").save(picture)
    script = rig_root / "attempts/a01/rig.py"
    script.parent.mkdir(parents=True)
    script.write_text("def rig(): pass")
    def with_picture(self, name, args):
        text, pictures = call(self, name, args)
        return text, pictures + [SimpleNamespace(path=picture, caption="Pose")]
    monkeypatch.setattr(rig_agent.Tools, "call", with_picture)
    def opener(req, **kw):
        bodies.append(json.loads(req.data))
        response = events()
        response[4]["delta"]["partial_json"] = json.dumps({"path": "attempts/a01/rig.py"})
        response[0]["message"]["usage"] = {"input_tokens": 100 if mode == "auto" else 1000,
                                               "cache_read_input_tokens": 900 if mode == "auto" else 0,
                                               "cache_creation_input_tokens": 0}
        return stream_events(response)
    monkeypatch.setattr(native, "chat_for", lambda *a, **kw: factory(*a, **kw, opener=opener))
    result, out = rig_agent.drive(rig_root, api(), max_turns=6, cache=mode, log=lambda s: None)
    assert len(bodies) == 6
    assert all(marked(b) == (mode == "auto") for b in bodies)
    first = bodies[0]["messages"][0]["content"]
    last = bodies[-1]["messages"][0]["content"]
    assert any(b["type"] == "image" for b in first)
    if mode == "auto":
        assert first == last
    # Opening references always stay; earlier tool pictures are retained only with caching.
    images = sum(b["type"] == "image" for m in bodies[-1]["messages"] for b in m["content"])
    assert images == (7 if mode == "auto" else 4)
    saved = json.loads((out / "report.json").read_text())
    assert saved["cached_tokens"] == result["cached_tokens"] == (5400 if mode == "auto" else 0)
    assert saved["cache_write_tokens"] == 0
    assert saved["cache_read_fraction"] == (.9 if mode == "auto" else 0)


@pytest.mark.parametrize("mode", ["auto", "off"])
def test_visual_native_requests_cover_builder_and_fresh_reviewer(seed, monkeypatch, mode):
    bodies = []
    factory, loop = native.chat_for, gauntlet.run
    monkeypatch.setattr(gauntlet, "run", lambda *a, **kw: loop(*a, **kw, evaluate_fn=fake_eval))
    def opener(req, **kw):
        body = json.loads(req.data)
        bodies.append(body)
        if body.get("tools"):
            if any(b["type"] == "tool_result" for b in body["messages"][-1]["content"]):
                block = {"type": "tool_use", "id": "submit", "name": "submit", "input": {}}
            else:
                import re
                text = json.dumps(body["messages"])
                path = re.search(r"Current directory: (attempts/[^/]+/)", text)[1]
                block = {"type": "tool_use", "id": "write", "name": "write_file",
                         "input": {"path": path + "model.py", "text": "def build(): pass"}}
        else:
            assert len(body["messages"]) == 1  # independent review remains a fresh context
            block = {"type": "text", "text": "Keep the face and lengthen the tail."}
        response = [
            {"type": "message_start", "message": {"model": api().model, "usage": {
                "input_tokens": 100 if mode == "auto" else 1100,
                "cache_read_input_tokens": 900 if mode == "auto" else 0,
                "cache_creation_input_tokens": 100 if mode == "auto" else 0}}},
            {"type": "content_block_start", "index": 0, "content_block": block},
            {"type": "message_delta", "usage": {"output_tokens": 100}}, {"type": "message_stop"}]
        return stream_events(response)
    monkeypatch.setattr(native, "chat_for", lambda *a, **kw: factory(*a, **kw, opener=opener))
    result, out = visual_agent.run(seed, api(), attempts=1, cache=mode, log=lambda s: None)
    assert result["done"], result["error"]
    assert len(bodies) == 3
    assert all(marked(b) == (mode == "auto") for b in bodies)
    assert result["prompt_tokens"] == 3300
    assert result["cached_tokens"] == (2700 if mode == "auto" else 0)
    assert result["cache_write_tokens"] == (300 if mode == "auto" else 0)
    saved = json.loads((out / "report.json").read_text())
    assert saved["accounting"]["cache_read_calls"] == 3
    assert saved["accounting"]["cache_write_calls"] == 3


@pytest.mark.parametrize("mode", ["auto", "off"])
@pytest.mark.parametrize("workflow", ["visual", "rig"])
def test_openrouter_payloads(tmp_path, seed, monkeypatch, mode, workflow):
    sent = []
    def stream(backend, messages, **kw):
        sent.append(copy.deepcopy(messages))
        return {"message": {"role": "assistant", "content": "ok"}, "usage": {
            "prompt_tokens": 1000, "completion_tokens": 100, "cost": .01,
            "prompt_tokens_details": {"cached_tokens": 800 if mode == "auto" else 0,
                                      "cache_write_tokens": 100 if mode == "auto" else 0}}}
    def loop(root, chat, **kw):
        messages = [{"role": "system", "content": "rules"}, {"role": "user", "content": "references"}]
        answer, _ = chat(messages, TOOL)
        chat(messages + [answer, {"role": "user", "content": "continue"}], TOOL)
        return {"done": False, "final": None}
    monkeypatch.setattr(llm, "chat_stream", stream)
    monkeypatch.setattr(gauntlet, "run", loop)
    monkeypatch.setattr(rig_agent, "run", loop)
    if workflow == "visual":
        result, out = visual_agent.run(seed, api("router"), cache=mode, log=lambda s: None)
    else:
        result, out = rig_agent.drive(tmp_path, api("router"), cache=mode, log=lambda s: None)
    assert len(sent) == 2 and all(marked(body) == (mode == "auto") for body in sent)
    assert result["cached_tokens"] == (1600 if mode == "auto" else 0)
    assert result["cache_write_tokens"] == (200 if mode == "auto" else 0)
    assert result["cache_read_fraction"] == (.8 if mode == "auto" else 0)
    assert result["cost_usd"] == .02 and result["cost_kind"] == 'reported'
    assert result["accounting"]["cost_kind"] == 'reported'
    assert result["accounting"]["pricing_url"] is None
    assert json.loads((out / "report.json").read_text())["cached_tokens"] == result["cached_tokens"]


# -- shared prefix: what every round's request of one role sends unchanged ---------------------------------------

def opening_round(feedback):
    """A builder's opening as gauntlet writes it: brief and references marked shared, then the round's own text."""
    picture = {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}}
    refs = gauntlet.shared([{"type": "text", "text": "brief"}, {"type": "text", "text": "Reference: front"}, picture])
    return [{"role": "system", "content": "rules"},
            {"role": "user", "content": refs + [{"type": "text", "text": feedback}]}]


def breakpoints(body):
    """(role, block index, block type) of every native cache breakpoint."""
    out = [("system", i, b["type"]) for i, b in enumerate(body["system"]) if "cache_control" in b]
    for m in body["messages"]:
        out += [(m["role"], i, b["type"]) for i, b in enumerate(m["content"]) if "cache_control" in b]
    return out


def test_native_shared_prefix_replaces_the_system_mark_and_is_byte_identical_across_rounds():
    one, two = (native.payload(opening_round(f), TOOL, {}, api().model, 10) for f in ("review one", "review two"))
    # the prefix breakpoint sits on the last reference picture; the opening's end keeps its own
    assert breakpoints(one) == [("user", 2, "image"), ("user", 3, "text")]
    # everything up to the prefix breakpoint is the same in both rounds: what one round writes, the next reads
    assert one["system"] == two["system"] and one["tools"] == two["tools"]
    assert one["messages"][0]["content"][:3] == two["messages"][0]["content"][:3]
    assert one["messages"][0]["content"][3] != two["messages"][0]["content"][3]
    assert llm.PREFIX not in json.dumps(one)


def test_native_request_with_no_tools_marks_only_its_shared_prefix():
    review = opening_round("candidate pictures")
    assert breakpoints(native.payload(review, [], {}, api().model, 10)) == [("user", 2, "image")]
    # with no prefix mark, a tool-less request keeps the system mark alone: its end is never read back
    plain = [{"role": "system", "content": "rules"}, {"role": "user", "content": "strips"}]
    assert breakpoints(native.payload(plain, [], {}, api().model, 10)) == [("system", 0, "text")]


def test_native_breakpoints_stay_within_four_with_a_shared_prefix():
    msgs = opening_round("review")
    for n in range(3):
        msgs += [{"role": "assistant", "content": f"turn {n}"}, {"role": "user", "content": f"result {n}"}]
    marks = breakpoints(native.payload(msgs, TOOL, {}, api().model, 10))
    assert len(marks) == 4 and marks[0] == ("user", 2, "image")


def test_router_shared_prefix_marks_the_caption_before_it_and_is_never_sent():
    one = llm.cache_marks(opening_round("review one"))
    parts = one[1]["content"]
    assert [i for i, p in enumerate(parts) if "cache_control" in p] == [1, 3]   # the caption, the opening's end
    assert llm.PREFIX not in json.dumps(one)
    review = llm.cache_marks(opening_round("candidate pictures"), ongoing=False)
    assert [i for i, p in enumerate(review[1]["content"]) if "cache_control" in p] == [1]
    assert not marked(llm.cache_marks([{"role": "user", "content": "x"}], ongoing=False))


def test_shared_prefix_mark_never_reaches_an_endpoint_uncached():
    payload = llm.shape_payload(api("local"), opening_round("review"), None, None)
    assert llm.PREFIX not in json.dumps(payload) and not marked(payload)


def test_gauntlet_builder_reviewer_and_comparer_share_their_reference_prefix(seed):
    """One run's requests: within each role, the parts up to the prefix mark are the same in every round."""
    import re
    sent = []

    def chat(messages, tools, *rest):
        sent.append((bool(tools), copy.deepcopy(messages)))
        usage = {"prompt_tokens": 1, "completion_tokens": 1}
        if not tools:
            return {"role": "assistant", "content": "A\nfix the ears"}, usage
        if messages[-1]["role"] == "tool":
            call = {"name": "submit", "arguments": "{}"}
        else:
            name = re.search(r"attempts/(a\d\d)/", json.dumps(messages[1]["content"])).group(1)
            call = {"name": "write_file", "arguments": json.dumps({"path": f"attempts/{name}/model.py",
                                                                    "content": "print('model')\n"})}
        return {"role": "assistant", "content": "",
                "tool_calls": [{"id": f"c{len(sent)}", "type": "function", "function": call}]}, usage

    report = gauntlet.run(seed, chat, iterations=3, evaluate_fn=fake_eval, log=lambda s: None, keep_better=True)
    assert report["done"], report["error"]

    def prefix(messages):
        user = messages[1]["content"]
        at = [i for i, p in enumerate(user) if p.get(llm.PREFIX)]
        assert len(at) == 1
        return messages[0]["content"], user[:at[0] + 1]

    openings = [m for tools, m in sent if tools and len(m) == 2]
    builders = [prefix(m) for m in openings]
    reviews = [prefix(m) for tools, m in sent if not tools and m[0]["content"] == gauntlet.REVIEWER]
    comparisons = [prefix(m) for tools, m in sent if not tools and m[0]["content"] == gauntlet.COMPARER]
    # round 3's comparer keeps round 2's build ("A" is the incumbent in odd rounds), so that round has no review
    assert len(builders) == 3 and len(reviews) == 2 and len(comparisons) == 2
    for group in (builders, reviews, comparisons):
        assert all(p == group[0] for p in group)
    # past the prefix, the builder's later openings go on to the review they were given
    assert "fix the ears" in json.dumps(openings[1][1]["content"][len(builders[0][1]):])
