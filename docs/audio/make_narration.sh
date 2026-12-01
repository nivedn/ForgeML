#!/usr/bin/env bash
# Builds memory-planner.m4a (the spoken walkthrough) and timings.js (when each step starts) for memory-planner-player.html.
# One segment per animation step, in the order "Play all" runs them. Start times are printed at the end.
#
# Better voice: System Settings > Accessibility > Spoken Content > System Voice > Manage Voices,
# download a Premium or Enhanced voice (for example Zoe, Ava, Evan), then:  VOICE="Zoe (Premium)" ./make_narration.sh
# List installed voices with:  say -v '?'
set -euo pipefail

VOICE="${VOICE:-Daniel}"
RATE="${RATE:-165}"      # words per minute; lower is calmer
GAP="${GAP:-0.7}"        # seconds of silence between steps
cd "$(dirname "$0")"
WORK="$(mktemp -d)"
trap 'rm -rf "$WORK"' EXIT

# id|spoken text. [[slnc N]] is N milliseconds of silence inside a segment.
cat > "$WORK/script.txt" <<'EOF'
intro|Imagine a model that makes five temporary results as it runs. [[slnc 400]] The easy way gives every result its own patch of memory, forever. [[slnc 500]] But a result is only needed while something still reads it. [[slnc 400]] So let's share the space, and see exactly how much we can save.
p1s0|First, the ground rules. [[slnc 300]] The values the model makes along the way get a place in one shared block of memory, which we call the arena. [[slnc 400]] The input, and the weights, belong to the caller, so we leave those out. [[slnc 400]] And the ops run top to bottom, in a fixed order.
p1s1|Op zero makes A. [[slnc 300]] It's last read by op three, so A is alive from op zero, all the way to op three. Both ends count. [[slnc 400]] It's four hundred bytes, exactly, taken from its shape. [[slnc 300]] With no sharing, A would get its own range of addresses.
p1s2|Op one makes B. Two hundred bytes. [[slnc 300]] Op two is the last to read it, so B lives only for ops one and two. A short life.
p1s3|Op two makes C. A hundred bytes, alive for ops two and three.
p1s4|Now op three makes D, four hundred bytes. [[slnc 300]] Notice that op three also reads A. So A and D are alive together, which means they can never share space.
p1s5|And op four makes E, the output. [[slnc 300]] It stays until the very end, so the caller can still collect it.
p1s6|Now add up what's alive at each op. [[slnc 400]] Four hundred. Six hundred. Seven hundred. [[slnc 300]] Nine hundred. [[slnc 300]] And five hundred. [[slnc 500]] The busiest moment is nine hundred bytes, so no plan, however clever, can use less. That's our lower bound. [[slnc 400]] With no sharing at all, we'd need twelve hundred.
p2s0|Part two, the placing. [[slnc 300]] Greedy by size decides the offsets for the biggest values first. A, then D, then B, C and E. [[slnc 400]] That's only the order we make decisions in. The ops still run zero to four, down the side.
p2s1|A goes first. Nothing else is placed yet, so it takes offset zero.
p2s2|Next, D, four hundred bytes. [[slnc 300]] D is alive at the same time as A, so A's range is blocked. [[slnc 300]] The first spot that fits is four hundred.
p2s3|Now B. [[slnc 300]] B overlaps A in time, but D is already gone by op three. So B only has to avoid A, and it lands at four hundred, right on top of D's addresses. [[slnc 400]] That's safe, because they're never alive together. That's the whole trick.
p2s4|C is alive with A, with B, and with D. Three ranges are blocked, so C goes past all of them, at eight hundred.
p2s5|And last, E. It only overlaps D in time, so it slides all the way back to offset zero, reusing A's old space. [[slnc 500]] Done. The arena needs nine hundred bytes. That equals the lower bound, so it can't be beaten.
p3s0|Part three. Now we actually run. [[slnc 300]] The ops go in their original order, and they simply use the offsets from the table. Op zero runs, and only A is alive.
p3s1|Op one. A and B are alive. Six hundred bytes.
p3s2|Op two. A, B and C. Seven hundred.
p3s3|Op three, the busiest moment. A, C and D are all alive, nine hundred bytes, and the arena is exactly that big. [[slnc 300]] B is gone, and D is using the space it left.
p3s4|Op four. D and E. Five hundred bytes alive, and we're done. [[slnc 500]] Twelve hundred bytes of results, in a nine hundred byte arena.
outro|One last thing. Linear scan places values in the order they run, and never sees what's coming. Pick it in the dropdown and replay part two. [[slnc 400]] When D arrives, B has left a gap of only two hundred bytes. D needs four hundred, so it goes past the end, and the arena grows to eleven hundred. [[slnc 500]] Same values, same lifetimes. Just a worse order of decisions.
EOF

python3 - "$WORK" "$VOICE" "$RATE" "$GAP" <<'PY'
import subprocess, sys, wave, pathlib
work, voice, rate, gap = pathlib.Path(sys.argv[1]), sys.argv[2], sys.argv[3], float(sys.argv[4])
segs = [l.split("|", 1) for l in (work / "script.txt").read_text().splitlines() if l.strip()]
out, t, params, starts = [], 0.0, None, {}
for sid, text in segs:
    aiff, wav = work / f"{sid}.aiff", work / f"{sid}.wav"
    subprocess.run(["say", "-v", voice, "-r", rate, "-o", str(aiff), text], check=True)
    subprocess.run(["afconvert", "-f", "WAVE", "-d", "LEI16@22050", "-c", "1", str(aiff), str(wav)], check=True)
    with wave.open(str(wav)) as w:
        params = w.getparams()
        frames = w.readframes(w.getnframes())
        dur = w.getnframes() / w.getframerate()
    print(f"{t:7.1f}s  {sid:6s} ({dur:4.1f}s)")
    starts[sid] = round(t, 2)
    out.append(frames + b"\x00" * int(params.framerate * gap) * params.sampwidth * params.nchannels)
    t += dur + gap
with wave.open(str(work / "all.wav"), "wb") as w:
    w.setparams(params)
    w.writeframes(b"".join(out))
print(f"total {t:.1f}s")
open("timings.js", "w").write("window.STARTS = " + __import__("json").dumps(starts) + ";\n")
PY

afconvert -f m4af -d aac -b 64000 "$WORK/all.wav" memory-planner.m4a
echo "wrote $(pwd)/memory-planner.m4a  (voice: $VOICE)"
