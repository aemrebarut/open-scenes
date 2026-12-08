# Loops

A loop is a standing research question with a number attached, after karpathy/autoresearch: change one thing,
measure, keep it if the number improved, put the old version back if not, write a line either way, repeat.

    loops/<name>/program.md    what the loop is for, what may be changed, what may not, ideas not yet tried
    loops/<name>/loop.json     scene, target files, what to capture, which judges, the metric (lower is better)
    loops/<name>/results.tsv   every experiment: score, keep or discard, what was tried
    loops/<name>/kept/         the target files as of the last kept experiment, and its full scores

    harness/scene try <name> "<what changed>"

Rules that hold for every loop:
- The judges are fixed while a loop runs. Changing a judge is its own decision, written in the climb log, and the
  loop's baseline is measured again afterwards.
- One change per experiment, described in one line before it is run.
- A number that improves while the picture gets worse means the judge is wrong: stop, look at the frames, fix the
  judge. Every tenth experiment, look at the frames regardless.
- The blind panel is the held-out check. Loops do not optimise against it directly.
