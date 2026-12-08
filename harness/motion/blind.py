"""Order-counterbalanced visual comparisons on local, offline vision-language weights."""

import argparse
import json
from pathlib import Path

import cv2
from PIL import Image


def board(folder):
    tiles = 7
    sheet = Image.new("RGB", (tiles * 154, 4 * 144), "#202222")
    for v, name in enumerate(["walk.mp4", "studio.mp4"]):
        cap = cv2.VideoCapture(str(folder / name))
        n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        fps = cap.get(cv2.CAP_PROP_FPS)
        if n == 0:
            raise ValueError(f"Missing review video {folder / name}")
        for location, start in enumerate((0.17, 0.65)):
            for j in range(tiles):
                cap.set(
                    cv2.CAP_PROP_POS_FRAMES,
                    min(n - 1, round((n - 1) * start + j * 0.20 * fps)),
                )
                ok, frame = cap.read()
                if not ok:
                    raise ValueError(f"Unable to read {name}")
                tile = Image.fromarray(frame[:, :, ::-1])
                tile.thumbnail((154, 144))
                sheet.paste(
                    tile, (154 * j + (154 - tile.width) // 2, (v * 2 + location) * 144)
                )
        cap.release()
    return sheet


def run(args):
    import torch
    from transformers import AutoModelForImageTextToText, AutoProcessor

    processor = AutoProcessor.from_pretrained(args.weights, local_files_only=True)
    model = AutoModelForImageTextToText.from_pretrained(
        args.weights,
        device_map={"": "cuda:0"},
        dtype=torch.bfloat16,
        local_files_only=True,
    )
    base, *others = args.actors
    boards = {actor: board(args.review / actor) for actor in args.actors}
    trials = []
    for other in others:
        for order in [(base, other), (other, base)]:
            content = []
            for label, actor in zip("AB", order):
                content.extend(
                    [
                        {"type": "text", "text": "Performance " + label},
                        {"type": "image", "image": boards[actor]},
                    ]
                )
            content.append(
                {
                    "type": "text",
                    "text": "Two performances on the same street. Each image has four rows. Rows one and two show two walking sequences at 0.20 s intervals in the street. Rows three and four show the same times from side and front in the studio. Which performance shows the more plausible transfer of weight, knee bend and upper-body response across steps? Ignore costume, image sharpness and background. If you cannot distinguish the motion, choose TIE. First word must be A, B or TIE, followed by one sentence on visible evidence.",
                }
            )
            inputs = processor.apply_chat_template(
                [{"role": "user", "content": content}],
                tokenize=True,
                return_dict=True,
                return_tensors="pt",
                add_generation_prompt=True,
                enable_thinking=False,
            ).to(model.device)
            with torch.inference_mode():
                tokens = model.generate(**inputs, max_new_tokens=80, do_sample=False)
            answer = processor.batch_decode(
                tokens[:, inputs.input_ids.shape[1] :], skip_special_tokens=True
            )[0].strip()
            pick = answer.split()[0].upper().strip("*:.,-") if answer else ""
            trials.append(
                dict(
                    order=order,
                    answer=answer,
                    vote=dict(A=order[0], B=order[1], TIE="tie").get(pick),
                )
            )
            args.out.write_text(
                json.dumps(
                    dict(
                        model=args.weights.name,
                        reference=base,
                        interval_s=0.20,
                        trials=trials,
                    ),
                    indent=2,
                )
                + "\n"
            )
            print(order, answer, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for k in ["weights", "review", "out"]:
        p.add_argument(k, type=Path)
    p.add_argument("actors", nargs="+")
    run(p.parse_args())
