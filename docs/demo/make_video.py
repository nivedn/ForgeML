"""T58: build the demo video from the repository itself, with no screen recorder.

    uv run --with pillow --with playwright --with imageio-ffmpeg python docs/demo/make_video.py

Writes docs/demo/forgeml-demo.mp4 (captions burned in). One clip of narration per screen, 14 in all
(the lines are in SCREENS below and, with what is on each screen, in docs/demo/voiceover-script.md).
A clip's length is the length of its audio, so the picture follows the voice.

Voice: if docs/demo/voice/NN.(m4a|wav|mp3|aiff|aac|flac) exists (NN = 01..14), that recording is used,
with silence trimmed from both ends; a missing one is read by macOS `say` (Samantha) instead, and the
script says which. Every terminal screen is the real output of the command shown, captured when this
script runs (so `just build` must have been run); every page screen is a screenshot of
docs/case-study.html in Chrome.

Needs macOS (say), Google Chrome (playwright drives the installed one), and the build in build/.
"""

import re
import subprocess
import sys
import tempfile
from pathlib import Path

import imageio_ffmpeg
from PIL import Image, ImageDraw, ImageFont
from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "docs" / "demo" / "forgeml-demo.mp4"
FFMPEG = imageio_ffmpeg.get_ffmpeg_exe()
W, H = 1920, 1080
CAPTION_H = 190
BG, FG, DIM, ACCENT = "#0d1117", "#e6edf3", "#8b949e", "#58a6ff"
MONO = ImageFont.truetype("/System/Library/Fonts/Menlo.ttc", 22)
SANS = ImageFont.truetype("/System/Library/Fonts/Helvetica.ttc", 31)
BIG = ImageFont.truetype("/System/Library/Fonts/Helvetica.ttc", 96)
LINE = 30
MAX_COLS = 140

VOICE = ROOT / "docs" / "demo" / "voice"
AUDIO_EXT = (".m4a", ".wav", ".mp3", ".aiff", ".aac", ".flac")

# The screens, in order: (what is shown, the line spoken while it is shown). A screen is
# ("page", anchor, extra_scroll_px), ("term", name) or ("end",); terminal output comes from main().
SCREENS = [
    (("page", "", 0), "This is ForgeML, a small neural-network compiler I built on MLIR, with four experiments around it. I built it to learn how these systems work. Read the yellow box first: the CPU code runs at three to twenty-five percent of PyTorch's speed, the NPU is invented and simulated, the KV-cache work is a simulation, and the GPU kernel inside vLLM is not faster than stock."),
    (("page", "pipeline", 0), "A PyTorch model is imported into my own dialect, called forge. Four passes then fuse operations, tile the matmuls, and plan memory. From there the model goes three ways: to the CPU through upstream MLIR, to a simulated NPU, and to Triton source for a GPU."),
    (("term", "demo_a"), "One command, just demo, runs the whole CPU pipeline on a small two-layer model, one stage at a time. Stage one imports the model: two matmuls, two adds and a relu. Stage two runs my passes. Fusion turns them into two linear ops, each with a tile size, and every intermediate value gets an offset in one shared arena of about twelve thousand bytes."),
    (("term", "demo_b"), "Stage three lowers the forge ops to linalg. Stage four turns the tiles into scf for loops, one loop over the output columns and one over the reduction dimension."),
    (("term", "demo_c"), "Stage five turns the operations of a tile into vector ops, and stage six lowers everything to the LLVM dialect. Stage seven runs it on the CPU and compares it with PyTorch. The first values are identical, the worst element uses point four percent of the tolerance, and it prints match."),
    (("term", "ir"), "This is the IR after the passes, on a second two-layer model. Every value has an offset in one shared arena, and every linear op carries a tile size: eight by sixteen by sixteen for the first one."),
    (("page", "memory", 0), "Each intermediate value is alive from the op that makes it to its last reader. Values that are never alive together can share bytes. Here weight two reuses the space of weight one once weight one is dead, so the arena is twelve thousand two hundred and eighty-eight bytes, where separate buffers would take seventeen thousand four hundred and eight."),
    (("term", "memory"), "I ran it on four models. With fusion, the arena is twenty-nine to sixty-eight percent smaller than giving every value its own space, and it equals the lower bound in every case. The catch, which I measured and wrote down: the CPU program does not use this plan yet."),
    (("term", "triton"), "From the same tiled IR, a second tool, forge-triton, writes a Triton kernel. Masks appear only where a tile does not divide the problem, here eight rows and ten columns against tiles of sixteen. The bias and the relu come after the dot, and there is no K loop because K fits in one tile. It matches torch on an RTX 4090. I have not timed it."),
    (("page", "gpu", 0), "I also wrote a fused linear-plus-relu Triton kernel by hand and measured it on an RTX 4090, against ceilings I measured on the card itself. At decode shapes it reaches ninety-five to ninety-nine percent of the card's bandwidth. But the fusion itself did not pay anywhere: it is only one point oh one to one point one two times a separate relu."),
    (("page", "gpu", 520), "Then I put the kernel inside vLLM, replacing the first layer of OPT's MLP. It generates correct text, and decode speed is the same as stock vLLM. I expected that: decode is bound by reading the weights, and fusion does not change how many bytes are read. Time to first token was fifteen to twenty percent worse at thirty-two streams, and I do not know why."),
    (("page", "wrong", 0), "What I am proudest of is this list of mistakes the tests caught. A CPU benchmark that was measuring a memory leak. TF32 hiding inside a matmul. A split-K kernel I wrote on a wrong hypothesis, which a sweep showed never wins. A baseline flattered by vLLM's prefix cache. And two implementations of the KV scheduler that agreed with each other and were both wrong."),
    (("page", "scope", 0), "And this is the honest scope. Everything is built and tested, with its limit written next to it: the CPU program does not use the memory plan, the KV cache is a simulation, the NPU is an invented machine, and the generated kernels are not timed. Not done: dynamic shapes, attention, softmax and normalization in the compiler, and Metal runs. Every claim here is a command you can run, and CI runs the tests on every push."),
    (("end",), "That is ForgeML. The code, the tests and the write-ups are at github dot com slash nivedn slash ForgeML. Thanks for watching."),
]


def chunks(text: str, limit: int = 200) -> list[str]:
    """The line cut at sentence ends into pieces of at most about `limit` characters, shown one after
    another as captions (a whole paragraph would not fit under the picture)."""
    out, cur = [], ""
    for sentence in re.split(r"(?<=\.)\s+", text):
        if cur and len(cur) + len(sentence) > limit:
            out.append(cur)
            cur = sentence
        else:
            cur = f"{cur} {sentence}".strip()
    return out + [cur]


def run(cmd: str) -> str:
    done = subprocess.run(cmd, shell=True, cwd=ROOT, capture_output=True, text=True, check=False)
    if done.returncode != 0:
        sys.exit(f"{cmd!r} failed:\n{done.stderr[-1500:]}")
    # uv warns when this script itself runs under `uv run`; that is not what the viewer should see
    return "\n".join(l for l in done.stdout.splitlines() if not l.startswith("warning: `VIRTUAL_ENV"))


def clip(line: str) -> str:
    return line if len(line) <= MAX_COLS else line[: MAX_COLS - 1] + "…"


def caption(img: Image.Image, text: str) -> None:
    text = text.replace("github dot com slash nivedn slash ForgeML", "github.com/nivedn/ForgeML")
    d = ImageDraw.Draw(img)
    d.rectangle([0, H - CAPTION_H, W, H], fill="#161b22")
    d.line([0, H - CAPTION_H, W, H - CAPTION_H], fill="#30363d", width=2)
    words, lines, cur = text.split(), [], ""
    for w in words:
        trial = f"{cur} {w}".strip()
        if d.textlength(trial, font=SANS) > W - 160:
            lines.append(cur)
            cur = w
        else:
            cur = trial
    lines.append(cur)
    y = H - CAPTION_H + (CAPTION_H - len(lines) * 42) // 2
    for ln in lines:
        d.text((80, y), ln, font=SANS, fill=FG)
        y += 42


def terminal(command: str, lines: list[str], text: str) -> Image.Image:
    img = Image.new("RGB", (W, H), BG)
    d = ImageDraw.Draw(img)
    d.rectangle([0, 0, W, 54], fill="#161b22")
    for i, c in enumerate(("#ff5f56", "#ffbd2e", "#27c93f")):
        d.ellipse([24 + i * 34, 17, 42 + i * 34, 35], fill=c)
    d.text((W // 2 - 130, 12), "ForgeML — terminal", font=SANS, fill=DIM)
    y = 80
    d.text((50, y), "$ " + command, font=MONO, fill=ACCENT)
    y += LINE + 8
    room = (H - CAPTION_H - y - 20) // LINE
    for ln in lines[:room]:
        d.text((50, y), clip(ln), font=MONO, fill=FG)
        y += LINE
    caption(img, text)
    return img


def end_card(text: str) -> Image.Image:
    img = Image.new("RGB", (W, H), BG)
    d = ImageDraw.Draw(img)
    d.text((W // 2, 330), "ForgeML", font=BIG, fill=FG, anchor="mm")
    d.text((W // 2, 450), "an MLIR neural-network compiler, built to learn how these systems work", font=SANS, fill=DIM, anchor="mm")
    d.text((W // 2, 560), "github.com/nivedn/ForgeML", font=SANS, fill=ACCENT, anchor="mm")
    d.text((W // 2, 640), "CPU pipeline · simulated NPU with int8 · KV-cache allocator · Triton codegen · vLLM op", font=SANS, fill=DIM, anchor="mm")
    caption(img, text)
    return img


def pages(anchors: list[tuple[str, str, int]], out: Path) -> dict[tuple[str, int], Path]:
    """Screenshots of docs/case-study.html at 1920x(1080 - caption) pixels, one per (anchor, scroll)."""
    shots = {}
    h = H - CAPTION_H
    with sync_playwright() as p:
        browser = p.chromium.launch(channel="chrome")
        page = browser.new_page(viewport={"width": 1280, "height": h * 2 // 3}, device_scale_factor=1.5)
        page.goto((ROOT / "docs" / "case-study.html").as_uri())
        page.wait_for_load_state("networkidle")
        for _, anchor, extra in anchors:
            if anchor:
                page.evaluate(f"document.getElementById('{anchor}').scrollIntoView()")
            else:
                page.evaluate("window.scrollTo(0, 0)")
            if extra:
                page.evaluate(f"window.scrollBy(0, {extra})")
            page.wait_for_timeout(300)
            path = out / f"page-{anchor or 'top'}-{extra}.png"
            page.screenshot(path=str(path))
            shots[(anchor, extra)] = path
        browser.close()
    return shots


def seconds(wav: Path) -> float:
    err = subprocess.run([FFMPEG, "-i", str(wav)], capture_output=True, text=True, check=False).stderr
    h, m, s = re.search(r"Duration: (\d+):(\d+):([\d.]+)", err).groups()
    return int(h) * 3600 + int(m) * 60 + float(s)


ON_SCREEN = [
    "the case study page, top: the title, four result cards, the yellow 'Read this first' box",
    "the pipeline diagram",
    "terminal: `just demo`, stages 1 and 2 (import, then the passes)",
    "terminal: `just demo`, stages 3 and 4 (linalg, then the loops)",
    "terminal: `just demo`, stages 5 to 7 (vectors, LLVM, the run and MATCH)",
    "terminal: `forge-opt ... --forge-pipeline | head -8`",
    "the page: the memory-planning diagram (boxes packed into 12 KiB)",
    "terminal: `just memory`, the table of four models",
    "terminal: `forge-opt ... | forge-triton -`, the generated kernel",
    "the page: the RTX 4090 roofline chart",
    "the page: the vLLM bar charts (throughput, time per token, time to first token)",
    "the page: 'What went wrong, and what caught it'",
    "the page: the 'Honest scope' table",
    "the end card: ForgeML, the repository address",
]


def write_script() -> None:
    """docs/demo/voiceover-script.md: what is on screen and what to say, for each clip."""
    out = [
        "# Voice-over script (T58)\n",
        "Fourteen clips, one per screen. Read each aloud **in your own words if you like**: the numbers matter, the",
        "wording does not. Save clip N as `docs/demo/voice/NN.m4a` (`01.m4a` ... `14.m4a`), then run",
        "`uv run --with pillow --with playwright --with imageio-ffmpeg python docs/demo/make_video.py`. The picture",
        "lasts as long as your clip, so you do not have to match any timing. Silence at the start and end of a clip is",
        "trimmed. A missing clip is read by the synthetic voice, so you can do a few at a time.\n",
        "Recording on a Mac: Voice Memos (one memo per clip, then drag out the `.m4a`), or QuickTime Player > File >",
        "New Audio Recording. Quiet room, the same distance from the microphone each time, a normal pace. About",
        f"{sum(len(t.split()) for _, t in SCREENS)} words in all, roughly {round(sum(len(t.split()) for _, t in SCREENS) / 150)} minutes.\n",
    ]
    for n, ((screen, text), shown) in enumerate(zip(SCREENS, ON_SCREEN), start=1):
        spoken = text.replace("github dot com slash nivedn slash ForgeML", "github.com/nivedn/ForgeML")
        out += [f"## {n:02d}  ({len(text.split())} words, about {len(text.split()) * 60 // 150} s)", f"**On screen:** {shown}\n", f"> {spoken}\n"]
    (ROOT / "docs" / "demo" / "voiceover-script.md").write_text("\n".join(out))


def recording(n: int) -> Path | None:
    for ext in AUDIO_EXT:
        f = VOICE / f"{n:02d}{ext}"
        if f.exists():
            return f
    return None


def main() -> int:
    if "--script" in sys.argv:
        write_script()
        return 0
    tmp = Path(tempfile.mkdtemp(prefix="forge-video-"))
    print("working in", tmp)
    demo = run("cd python && uv run forge-demo 2>&1").splitlines()
    stage = {n: next(i for i, l in enumerate(demo) if l.startswith(f"[{n}/7]")) for n in range(1, 8)}
    ir_cmd = "build/bin/forge-opt test/Forge/Inputs/two_layer.mlir --forge-pipeline 2>/dev/null | head -8"
    tri_cmd = "build/bin/forge-opt test/Forge/Inputs/two_layer.mlir --forge-fuse --forge-tile 2>/dev/null | build/bin/forge-triton - | head -30"
    terms = {  # name: (command shown, the output lines)
        "demo_a": ("just demo", demo[: stage[3]]),
        "demo_b": ("just demo", demo[stage[3] : stage[5]]),
        "demo_c": ("just demo", demo[stage[5] :]),
        "ir": (ir_cmd, run(ir_cmd).splitlines()),
        "memory": ("just memory", run("cd python && uv run forge-memory 2>&1").splitlines()),
        "triton": (tri_cmd.replace("test/Forge/Inputs/", "").replace(" 2>/dev/null", ""), run(tri_cmd).splitlines()),
    }
    anchors = sorted({s[0][1:] for s in SCREENS if s[0][0] == "page"})
    shots = pages([("page", a, e) for a, e in anchors], tmp)

    list_lines, wavs, used, said = [], [], [], []
    for n, (screen, text) in enumerate(SCREENS, start=1):
        wav = tmp / f"{n:02d}.wav"
        rec = recording(n)
        if rec:
            # trim the silence at both ends (the start, then the end by reversing), then 0.5 s of pause
            trim = "silenceremove=start_periods=1:start_threshold=-45dB:start_silence=0.1"
            subprocess.run([FFMPEG, "-y", "-loglevel", "error", "-i", str(rec), "-ar", "44100", "-ac", "1",
                            "-af", f"{trim},areverse,{trim},areverse,apad=pad_dur=0.5", str(wav)], check=True)  # fmt: skip
            used.append(n)
        else:
            aiff = tmp / f"{n:02d}.aiff"
            subprocess.run(["say", "-v", "Samantha", "-r", "170", "-o", str(aiff), text], check=True)
            subprocess.run([FFMPEG, "-y", "-loglevel", "error", "-i", str(aiff), "-ar", "44100", "-ac", "1",
                            "-af", "apad=pad_dur=0.6", str(wav)], check=True)  # fmt: skip
            said.append(n)
        wavs.append(wav)
        total = seconds(wav)
        pieces = chunks(text)
        weight = sum(len(c) for c in pieces)
        for i, piece in enumerate(pieces):
            if screen[0] == "page":
                img = Image.new("RGB", (W, H), BG)
                img.paste(Image.open(shots[(screen[1], screen[2])]).convert("RGB").resize((W, H - CAPTION_H)), (0, 0))
                caption(img, piece)
            elif screen[0] == "term":
                command, lines = terms[screen[1]]
                img = terminal(command, lines, piece)
            else:
                img = end_card(piece)
            png = tmp / f"{n:02d}-{i}.png"
            img.save(png)
            list_lines += [f"file '{png}'", f"duration {total * len(piece) / weight:.3f}"]
    list_lines.append(list_lines[-2])  # the concat demuxer ignores the last duration without a repeated file
    (tmp / "frames.txt").write_text("\n".join(list_lines) + "\n")
    (tmp / "audio.txt").write_text("".join(f"file '{w}'\n" for w in wavs))
    subprocess.run([FFMPEG, "-y", "-loglevel", "error", "-f", "concat", "-safe", "0", "-i", str(tmp / "audio.txt"),
                    "-c", "copy", str(tmp / "audio.wav")], check=True)  # fmt: skip
    subprocess.run([FFMPEG, "-y", "-loglevel", "error", "-f", "concat", "-safe", "0", "-i", str(tmp / "frames.txt"),
                    "-i", str(tmp / "audio.wav"), "-vf", "fps=15,format=yuv420p", "-c:v", "libx264", "-crf", "26",
                    "-preset", "medium", "-c:a", "aac", "-b:a", "96k", "-shortest", "-movflags", "+faststart",
                    str(OUT)], check=True)  # fmt: skip
    print(f"your recordings used for clips: {used or 'none'}; read by `say` for clips: {said or 'none'}")
    print(f"wrote {OUT.relative_to(ROOT)}: {seconds(OUT):.0f} s, {OUT.stat().st_size / 1e6:.1f} MB")
    return 0


if __name__ == "__main__":
    sys.exit(main())
