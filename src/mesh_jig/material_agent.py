"""The material stage of an API run: after modelling, the builder gives the selected build's surfaces PBR maps.

It writes, in its own directory `attempts/<name>-material/`, a surface-map script (`maps.py`, `surface_maps`) or
asks an image model for a surface (only when the person running mesh-jig names a provider), and a
`material_review.json` (docs/JIG.md, Material review). `finish` applies the list to the selected build's GLB
(`material_review.apply`), checks it, and renders the plain and the finished model in Cycles (`material_look`); the
builder sees the pictures and may revise, up to `rounds` finishes. Nothing here changes the modelling score.
"""
from __future__ import annotations

import json
from pathlib import Path

from . import glb, llm, material_look, material_review, surface_maps
from .agent import FILE_TOOLS, MAX_FILE_READ, Rejected, _fn, S

FILES = ("maps.py", "material_review.json")
SYSTEM = """You are giving a finished 3D model its surface materials. The model's geometry and base colour are
done and stay as they are. For each kind of surface the reference shows (fur, cloth, leather, metal, stone, skin,
glass...), make a seamless normal map and ORM map at the right physical scale, then bind them to the model's mesh
nodes in a material_review list, and check the result in the lit renders.

Files you may write, in the material directory you are given: maps.py and material_review.json. No shell.
Tools: make_maps runs maps.py and shows its maps lit; finish applies material_review.json to the model and shows
it rendered under a warm raking key and a cool fill, plain beside finished, then hero and a close-up.

material_review.json is a JSON list. Each entry: region, nodes (mesh node names, each in one entry only), cue (what
in the reference shows the surface), check (what to look at), channels and maps. Channels: roughness and metallic
(factors 0..1; metallic multiplies the ORM's blue channel, so bare metal needs "metallic": 1), normal_map,
roughness_map, occlusion_map (true, each with a file in maps; roughness_map and occlusion_map both take the ORM
file). Optional per entry: normal_strength (scales the relief, above 0 to 4) and tile (repeats the maps across the
model's texture atlas). Map paths are relative to the project, for example
"attempts/a05-material/textures/wool-normal.png". A part with only a gloss change (an eye, a nose) takes factors and
no maps.

The texture atlas spreads one copy of a map over every object's UVs, so a fine weave needs tile: roughly the size of
the model in millimetres divided by the map's tile width. Judge the scale in the close-up and correct it.
Keep relief subtle on a stylised model. When the finish is right, or the finishes are used, call done."""
MAKE_MAPS = _fn("make_maps", "Run maps.py: write each surface's seamless normal and ORM maps under textures/ and "
                "show them lit. " + surface_maps.CONTRACT, {}, [])
IMAGE_MAP = _fn("image_map", "One surface's maps from an image model (a paid call): a flat swatch drawn from the "
                "reference views and the prompt, then its normal, roughness and AO, made seamless.",
                {"name": S, "prompt": S, "tile_mm": {"type": "number"}, "metallic": {"type": "number"}},
                ["name", "prompt", "tile_mm"])
FINISH = _fn("finish", "Apply material_review.json to the model, check it, and render it plain and finished.",
             {"closeup": {"type": "string", "description": "optional 'x y z r': close-up centre and radius in "
                                                            "Blender metres, +Z up, front +Y"}}, [])
DONE = _fn("done", "End the material stage: say which surfaces read as their material and what is still wrong.",
           {"summary": S}, ["summary"])


def node_names(path: Path) -> list[str]:
    doc, _ = glb.read_glb(path)
    return sorted({doc["nodes"][i].get("name", f"node{i}") for i, _ in glb.mesh_nodes(doc)})


class Stage:
    def __init__(self, proj, base: Path, folder: Path, provider: str | None, generate=None, look=None):
        self.proj, self.base, self.folder = proj, base, folder
        self.provider = provider
        self.generate = generate
        self.look = look or material_look.render
        self.finishes, self.last = 0, None

    def path(self, raw: str) -> Path:
        name = Path(str(raw)).name
        if name not in FILES:
            raise Rejected(f"only {', '.join(FILES)} in {self.rel(self.folder)} may be read or written")
        return self.folder / name

    def rel(self, p: Path) -> str:
        return Path(p).resolve().relative_to(self.proj.root.resolve()).as_posix()

    def file_tool(self, name: str, args: dict) -> str:
        p = self.path(args.get("path", ""))
        if name == "read_file":
            if not p.is_file():
                return f"ERROR: no such file {self.rel(p)}"
            return p.read_text(encoding="utf-8")[:MAX_FILE_READ * 4]
        if name == "write_file":
            text = args.get("text", args.get("content"))
            if not isinstance(text, str):
                return "ERROR: write_file needs `text`, the whole file"
            p.write_text(text, encoding="utf-8")
            return f"wrote {len(text)} chars to {self.rel(p)}"
        edits = args.get("edits")
        text = p.read_text(encoding="utf-8") if p.is_file() else ""
        if not isinstance(edits, list) or not edits:
            return "ERROR: edit_file needs `edits`, a list of {old, new}"
        for n, edit in enumerate(edits, 1):
            old, new = (edit or {}).get("old"), (edit or {}).get("new")
            if not isinstance(old, str) or not isinstance(new, str) or text.count(old) != 1:
                return f"ERROR: edit {n}: `old` must appear exactly once; nothing applied"
            text = text.replace(old, new)
        p.write_text(text, encoding="utf-8")
        return f"edited {self.rel(p)} ({len(edits)} change(s))"

    def maps_reply(self, res) -> tuple[str, list]:
        text = "\n".join(res.lines()).replace(str(self.proj.root) + "\\", "").replace(self.proj.root.as_posix() + "/", "")
        if res.surfaces:
            text += "\nPaths for material_review.json: " + ", ".join(
                f"{self.rel(Path(s['normal']))} and {self.rel(Path(s['orm']))}" for s in res.surfaces.values())
        return text, ({"maps": res.sheet} if res.sheet else {})

    def make_maps(self) -> tuple[str, list]:
        return self.maps_reply(surface_maps.from_script(self.folder / "maps.py", self.folder / "textures"))

    def image_map(self, args: dict) -> tuple[str, dict]:
        if not self.provider:
            raise Rejected("image maps are off for this run")
        generate = self.generate or surface_maps.generator(self.provider)
        res = surface_maps.from_image(str(args["name"]), str(args["prompt"]), [Path(p) for p in self.proj.references.values()],
                                      self.folder / "textures", tile_mm=float(args["tile_mm"]),
                                      metallic=float(args.get("metallic") or 0), generate=generate)
        return self.maps_reply(res)

    def finish(self, args: dict, rounds: int) -> tuple[str, dict]:
        if self.finishes >= rounds:
            return f"REFUSED: the {rounds} finishes are used; call done.", {}
        source = self.folder / "material_review.json"
        if not source.is_file():
            return "ERROR: write material_review.json first", {}
        rows = json.loads(source.read_text(encoding="utf-8"))
        self.finishes += 1
        out = self.folder / "finished" / f"f{self.finishes:02d}"
        finished = out / "finished.glb"
        material_review.apply(self.base, finished, self.proj.root, rows)
        issues = material_review.check(finished, rows)
        near = [float(x) for x in str(args.get("closeup") or "").split()] or None
        if near is not None and len(near) != 4:
            raise ValueError('closeup is "x y z r", four numbers')
        pictures, err = self.look(self.base, finished, out / "look", closeup=near)
        self.last = {"finish": self.finishes, "glb": self.rel(finished), "issues": issues,
                     "pictures": {k: self.rel(Path(v)) for k, v in pictures.items()}, "render_error": err}
        text = (f"Finish {self.finishes} of {rounds}: " + ("; ".join(issues) or "bindings pass") +
                (f"\nrender failed: {err}" if err else "") + "\nLook at the pictures below. Revise "
                "material_review.json (or maps.py, then make_maps) and finish again, or call done.")
        return text, pictures


def run(proj, chat_fn, base: Path, folder: Path, *, rounds=3, max_turns=24, provider=None, generate=None,
        look=None, log=print) -> dict:
    """The material stage for one built GLB. -> its record (also written to folder/material.json)."""
    folder.mkdir(parents=True, exist_ok=True)
    stage = Stage(proj, base, folder, provider, generate, look)
    schemas = [t for t in FILE_TOOLS if t["function"]["name"] in ("read_file", "write_file", "edit_file")]
    schemas += [MAKE_MAPS, FINISH, DONE] + ([IMAGE_MAP] if provider else [])
    from .gauntlet import pictures, shared
    nodes = node_names(base)
    opening = shared([{"type": "text", "text": proj.brief}] + pictures(proj.references, "Reference"))
    opening += [{"type": "text", "text":
                 f"The model to finish: {stage.rel(base)}. Its mesh nodes: {', '.join(nodes)}. Your material "
                 f"directory: {stage.rel(folder)}/ (write maps.py and material_review.json there). You have "
                 f"{rounds} finishes. " + ("make_maps (code) and image_map (an image model) both make maps."
                                           if provider else "Make the maps with code: make_maps.")}]
    messages = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": opening}]
    record = {"base": stage.rel(base), "folder": stage.rel(folder), "rounds": rounds, "turns": 0,
              "finishes": [], "summary": "", "done": False, "error": ""}

    def save():
        (folder / "material.json").write_text(json.dumps(record, indent=1) + "\n", encoding="utf-8")

    try:
        for turn in range(max_turns):
            message, usage = chat_fn(messages, schemas)
            record["turns"] += 1
            message = {k: v for k, v in message.items() if k in ("role", "content", "tool_calls", "reasoning_details")}
            message["role"] = "assistant"
            try:
                parsed = llm.parse_tool_batch(message.get("tool_calls") or [])
            except (ValueError, TypeError) as failure:
                messages.extend(llm.rejected_tool_turn(message, failure))
                continue
            messages.append(message)
            if not parsed:
                messages.append({"role": "user", "content": "Use the tools: write the files, make_maps, finish, done."})
                continue
            shown: list = []
            for tool, fn, args in parsed:
                name = fn.get("name")
                try:
                    if name == "done":
                        record.update(summary=str(args.get("summary") or ""), done=True)
                        result = "ok"
                    elif name in ("read_file", "write_file", "edit_file"):
                        result = stage.file_tool(name, args)
                    elif name == "make_maps":
                        result, pics = stage.make_maps()
                        shown += pictures(pics, "Maps: normal | ORM | lit, tiled 2 x 2")
                    elif name == "image_map":
                        result, pics = stage.image_map(args)
                        shown += pictures(pics, "Maps: normal | ORM | lit, tiled 2 x 2")
                    elif name == "finish":
                        result, pics = stage.finish(args, rounds)
                        if stage.last and stage.last["finish"] > len(record["finishes"]):
                            record["finishes"].append(stage.last)
                        shown += pictures({k: v for k, v in pics.items() if k == "flat_vs_finished"},
                                          "Plain | finished: hero, then close-up")
                        shown += pictures({k: v for k, v in pics.items() if k == "showcase"},
                                          "Finished: front, hero, side, rear, close-up")
                    else:
                        raise Rejected(f"unknown tool {name}")
                except (Rejected, ValueError, OSError, KeyError, TypeError, json.JSONDecodeError) as failure:
                    result = f"ERROR: {failure}"
                messages.append({"role": "tool", "tool_call_id": tool["id"], "content": result})
            save()
            if record["done"]:
                break
            if shown:
                messages.append({"role": "user", "content": shown})
            log(f"material stage: turn {turn + 1}, {stage.finishes} finish(es)")
    except Exception as error:          # the stage never costs the modelling run its result
        record["error"] = str(error)
        log(f"material stage stopped: {error}")
    save()
    return record
