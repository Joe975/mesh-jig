"""Four fresh workflow arms with request-level accounting; private outputs only."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import time

from . import agent, cpu, evaluate, gauntlet, metrics, project, sheet

ARMS = {"gauntlet": "none", "mesh-jig": None,
        "checks-builder": "builder", "checks-both": "both"}
PRICING_URL = "https://platform.claude.com/docs/en/about-claude/pricing"
MODELS = (gauntlet.MODEL, "claude-sonnet-5-5", "claude-opus-5-5")


def estimate_cost(usage, model=gauntlet.MODEL):
    """USD list-price estimate, per request (not invoice), with disjoint cache writes.

    Compatibility API prompt_tokens includes cached tokens. Refuse unknown cache
    writes rather than guessing their TTL. Reasoning is already in completion_tokens.
    """
    if "prompt_tokens" not in usage or "completion_tokens" not in usage:
        return None
    details = usage.get("prompt_tokens_details") or {}
    prompt, output = usage["prompt_tokens"], usage["completion_tokens"]
    cached = details.get("cached_tokens", 0)
    writes = details.get("cache_write_tokens", usage.get("cache_creation_input_tokens", 0))
    five = details.get("cache_write_tokens_5m", 0)
    hour = details.get("cache_write_tokens_1h", 0)
    if any(metrics.number(v) is None for v in (prompt, output, cached, writes, five, hour)):
        return None
    if cached + writes > prompt or five + hour != writes:
        return None
    if model == gauntlet.MODEL:
        multiplier = 5 if prompt > 100_000 else 1
        input_rate, output_rate, cache_rate = .10 * multiplier, .50 * multiplier, .01 * multiplier
    elif model == "claude-sonnet-5-5":
        input_rate, output_rate, cache_rate = 2., 10., .10
    elif model == "claude-opus-5-5":
        input_rate, output_rate, cache_rate = 4., 20., .20
    elif model == "claude-fable-5-2":
        input_rate, output_rate, cache_rate = 8., 40., .20
    else:
        return None
    return round(((prompt - cached - writes) * input_rate + cached * cache_rate
                  + (1.25 * five + 2 * hour) * input_rate + output * output_rate) / 1_000_000, 8)


def effort_control(model, effort):
    'The compatibility endpoint ignores reasoning_effort. Do not pretend it sets effort.'
    if effort is None:
        return "provider default"
    if model == "claude-sonnet-5-5" and effort == "high":
        return "documented provider default high; compatibility reasoning_effort is ignored"
    if model == "claude-opus-5-5" and effort == "high":
        return "native Messages API output_config.effort=high"
    raise ValueError("explicit effort is supported only for Sonnet 5.5 high (its documented default)")


class Meter:
    def __init__(self, chat, root, model=gauntlet.MODEL, *, price_fn=estimate_cost, cost_kind="estimated",
                 resume=False, track_pending=False):
        self.chat, self.root = chat, root
        self.model = model
        self.price_fn = price_fn
        self.cost_kind = cost_kind
        self.track_pending = track_pending
        self.started = time.monotonic()
        self.calls = []
        path = root / "accounting.json"
        if resume and path.is_file():
            data = json.loads(path.read_text(encoding="utf-8"))
            self.calls = data["calls"]
            for call in self.calls:
                call.setdefault("model", data["model"])
            self.started -= self.calls[-1]["elapsed_s"] if self.calls else 0

    def __call__(self, messages, schemas, *left):
        started = time.monotonic()
        role = "implementor" if schemas else "reviewer"
        event = {"role": role, "model": self.model, "started_s": round(started - self.started, 3)}
        if self.track_pending:
            event.update(wall_s=0.0, elapsed_s=event["started_s"], estimated_usd=None)
            self.calls.append(event)
            gauntlet.write_json(self.root / "accounting.json", self.summary())
        try:
            message, usage = self.chat(messages, schemas, *left)
            event.update(usage=usage, estimated_usd=self.price_fn(usage, self.model),
                         tool_names=[t.get("function", {}).get("name") for t in message.get("tool_calls") or []])
            return message, usage
        except Exception as error:
            event.update(error=str(error), estimated_usd=None)
            raise
        finally:
            event["wall_s"] = round(time.monotonic() - started, 3)
            event["elapsed_s"] = round(time.monotonic() - self.started, 3)
            if not self.track_pending:
                self.calls.append(event)
            gauntlet.write_json(self.root / "accounting.json", self.summary())

    def summary(self):
        known = [c["estimated_usd"] for c in self.calls if c.get("estimated_usd") is not None]
        counts = [metrics.normalize(c.get("usage")) for c in self.calls]
        reads = [c["cache_read_tokens"] for c in counts if c["cache_read_tokens"] is not None]
        writes = [c["cache_write_tokens"] for c in counts if c["cache_write_tokens"] is not None]
        inputs = [c.get("usage", {}).get("prompt_tokens") for c in self.calls]
        complete = len(reads) == len(self.calls) and all(metrics.number(i) is not None for i in inputs)
        return {"cost_kind": self.cost_kind, "model": self.model,
                "pricing_url": PRICING_URL if self.cost_kind == "estimated" else None,
                "pricing_date": "2026-10-09" if self.cost_kind == "estimated" else None,
                "estimated_usd": round(sum(known), 6), "unpriced_calls": len(self.calls) - len(known),
                "api_wall_s": round(sum(c["wall_s"] for c in self.calls), 3),
                "prompt_tokens": sum(c.get("usage", {}).get("prompt_tokens", 0) for c in self.calls),
                "completion_tokens": sum(c.get("usage", {}).get("completion_tokens", 0) for c in self.calls),
                "cached_tokens": sum(reads) if reads else None,
                "cache_write_tokens": sum(writes) if writes else None,
                "cache_read_calls": len(reads), "cache_write_calls": len(writes),
                "cache_read_fraction": sum(reads) / sum(inputs) if complete and sum(inputs) else None,
                "calls": self.calls}


def trajectory(proj, result, meter):
    rows = []
    rounds = {r["name"]: r for r in result.get("rounds", [])}
    names = list(rounds) if rounds else [a["name"] for a in result.get("attempts", []) if a.get("ok")]
    for name in names:
        path = proj.attempts_dir / name / "eval.json"
        if not path.is_file():
            continue
        rec = json.loads(path.read_text(encoding="utf-8"))
        row = {"name": name, "numeric": rec.get("numeric"),
               "failed_gates": evaluate.failed_gates(rec),
               "gate_count": len(evaluate.acceptance_gates(rec)),
               "evaluation_wall_s": rec.get("wall_s")}
        if name in rounds:
            end = rounds[name]["calls_end"]
            row.update(elapsed_s=rounds[name]["elapsed_s"], round_wall_s=rounds[name]["wall_s"])
        else:
            # The next model call begins only after tool execution has finished.
            # This records an upper bound including other tools in the same reply.
            index = names.index(name)
            following = next((i for i, c in enumerate(result.get("calls", []))
                              if c.get("evaluations", 0) >= index + 1), None)
            end = following if following is not None else len(meter.calls)
            row["elapsed_s"] = (meter.calls[following]["started_s"] if following is not None
                                else result.get("wall_s"))
            row["timing_note"] = "at next API call after evaluation; includes same-turn tools"
        priced = [c.get("estimated_usd") for c in meter.calls[:end]]
        row["cumulative_estimated_usd"] = round(sum(v for v in priced if v is not None), 6)
        row["unpriced_calls"] = sum(v is None for v in priced)
        rows.append(row)
    return rows


def sweep(source, out, *, iterations=10, workers=4, model=gauntlet.MODEL, effort=None,
          idle_s=180, call_timeout_s=600, budget_usd=None, resume=False):
    if not 1 <= iterations <= 10 or not 1 <= workers <= 4:
        raise ValueError("iterations must be 1..10; workers must be 1..4")
    if model not in MODELS:
        raise ValueError("no verified pricing for the requested model")
    if idle_s <= 0 or call_timeout_s < idle_s:
        raise ValueError("call timeout must be at least the positive idle timeout")
    effort_source = effort_control(model, effort)
    if model == "claude-opus-5-5" and (effort != "high" or budget_usd is None):
        raise ValueError("Opus requires explicit high effort and a budget")
    if budget_usd is not None and (model != "claude-opus-5-5" or not 0 < budget_usd <= 50):
        raise ValueError("budget is supported only for Opus and must be in (0, 50]")
    api = gauntlet.backend(model)
    api.timeout_s = call_timeout_s
    if out.exists() and not resume:
        raise ValueError("use a fresh output directory")
    if not resume:
        gauntlet.clone_seed(source, out / "seed")
    seed = project.load(out / "seed")
    if not seed.references:
        sheet.write_refs(seed)
        seed = project.load(seed.root)
    if seed.problems():
        raise ValueError("; ".join(seed.problems()))
    hashes = {p.relative_to(seed.root).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
              for p in gauntlet.seed_files(seed)}
    if not resume:
        for arm in ARMS:
            if gauntlet.clone_seed(seed, out / arm) != hashes:
                raise ValueError("seeds differ")
    repo = Path(__file__).resolve().parents[2]
    source_hashes = {p.relative_to(repo).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
                     for folder in ("src", "skill") for p in (repo / folder).rglob("*")
                     if p.is_file() and "__pycache__" not in p.parts and p.suffix != ".pyc"}
    # a budget means the native transport, which takes the models' whole reply (thinking and the reply share the
    # cap); the compatibility endpoint keeps the cap its sweeps were run at
    from .anthropic_sweep import MAX_OUTPUT_TOKENS
    max_tokens = gauntlet.MAX_TOKENS
    manifest = {"status": "running", "started_utc": datetime.now(timezone.utc).isoformat(),
                "model": model, "endpoint": gauntlet.URL, "iterations": iterations,
                "workers": workers, "max_tokens": max_tokens, "max_turns_per_iteration": 24,
                "effort": effort or "provider default", "effort_control": effort_source,
                "idle_s": idle_s, "call_timeout_s": call_timeout_s,
                "cache_requested": False,
                "seed_sha256": hashes, "harness_sha256": source_hashes, "arms": {}}
    if resume:
        old = json.loads((out / "sweep.json").read_text(encoding="utf-8"))
        if (any(old[key] != manifest[key] for key in ("model", "iterations", "effort", "seed_sha256"))
                or old.get("budget_usd") != budget_usd):
            raise ValueError("resume the sweep with its original seed, model, effort, iterations and budget")
        manifest.update(started_utc=old["started_utc"], arms=old["arms"])
    budget = None
    if budget_usd is not None:
        from .anthropic_sweep import Budget
        budget = Budget(out / "budget.json", budget_usd)
        manifest["budget_usd"] = budget_usd
        manifest["transport"] = "native Messages; no automatic retries"
    gauntlet.write_json(out / "sweep.json", manifest)
    start = time.monotonic()

    def run_arm(arm):
        proj = project.load(out / arm)
        def log(text):
            with (proj.root / "run.log").open("a", encoding="utf-8") as f:
                f.write(text + "\n")
        if budget is not None:
            from .anthropic_sweep import chat_for
            chat = chat_for(api, budget, arm, max_tokens=max_tokens, log=log)
        else:
            chat = agent.chat_for(api, max_tokens=max_tokens, idle_s=idle_s, log=log)
        meter = Meter(chat, proj.root, model, resume=resume)
        print(f"START {arm}", flush=True)
        if arm == "mesh-jig":
            target = proj.root / "agent" / "control"
            result = asdict(agent.run(proj, meter, attempts=iterations, max_turns=24 * iterations,
                                     model=model, url=gauntlet.URL,
                                     out=target, log=log, resume=resume and agent.run_checkpoint.exists(target)))
        else:
            result = gauntlet.run(proj, meter, iterations=iterations, checks=ARMS[arm], model=model,
                                  max_tokens=max_tokens, log=log,
                                  resume=resume and agent.run_checkpoint.exists(proj.root / "gauntlet"))
        result["effort"] = effort or "provider default"
        result["effort_control"] = effort_source
        account = meter.summary()
        result["accounting"] = {k: v for k, v in account.items() if k != "calls"}
        result["trajectory"] = trajectory(proj, result, meter)
        gauntlet.write_json(proj.root / "result.json", result)
        print(f"END {arm}: {len(result['trajectory'])} evaluations; {result['wall_s']}s; "
              f"estimated ${account['estimated_usd']:.4f}; {result.get('error', '')}", flush=True)
        return result

    def complete(arm):
        result = manifest["arms"].get(arm, {})
        return len(result.get("trajectory", [])) == iterations and not result.get("error")

    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = {pool.submit(run_arm, arm): arm for arm in ARMS if not complete(arm)}
        for future in as_completed(futures):
            arm = futures[future]
            try:
                manifest["arms"][arm] = future.result()
            except Exception as error:
                manifest["arms"][arm] = {"error": str(error), "done": False}
            gauntlet.write_json(out / "sweep.json", manifest)
    manifest["wall_s"] = round(time.monotonic() - start, 3)
    manifest["status"] = "complete" if all(complete(arm) for arm in ARMS) else "incomplete"
    gauntlet.write_json(out / "sweep.json", manifest)
    return manifest


def main(argv=None):
    cpu.govern()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--iterations", type=int, default=10)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--model", choices=MODELS, default=gauntlet.MODEL)
    parser.add_argument("--effort", choices=("high",), default=None)
    parser.add_argument("--idle-seconds", type=float, default=180)
    parser.add_argument("--call-timeout-seconds", type=float, default=600)
    parser.add_argument("--budget-usd", type=float)
    parser.add_argument("--resume", action="store_true", help="continue the existing sweep in --out")
    args = parser.parse_args(argv)
    out = args.out.resolve()
    with agent.run_checkpoint.lock(out.parent / agent.run_checkpoint.PRIVATE / out.name):
        result = sweep(project.load(args.source.resolve()), out, iterations=args.iterations, workers=args.workers,
                       model=args.model, effort=args.effort, idle_s=args.idle_seconds,
                       call_timeout_s=args.call_timeout_seconds, budget_usd=args.budget_usd, resume=args.resume)
    return 0 if result["status"] == "complete" else 1


if __name__ == "__main__":
    raise SystemExit(main())
