"""Export numbered video frames and initialize an empty human-review annotation."""

import argparse
import hashlib
import json
from pathlib import Path
import subprocess

from evaluation.evaluate_pipeline import video_timestamps


def collect(video, output, stride):
    output.mkdir(parents=True, exist_ok=False)
    images = output / "frames"
    images.mkdir()
    with video.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    stamps = video_timestamps(video)
    subprocess.run(["ffmpeg","-v","error","-i",str(video),"-vf",f"select=not(mod(n\\,{stride}))",
                    "-fps_mode","vfr","-start_number","0",str(images/"%06d.jpg")],check=True)
    (output / "frame-index.json").write_text(json.dumps([
        {"image":f"frames/{i//stride:06d}.jpg","frame":i,"seconds":stamps[i]}
        for i in range(0,len(stamps),stride)
    ],indent=2))
    (output / f"{video.stem}.json").write_text(json.dumps({
        "source_sha256":digest,"reviewed":False,"frames":{},"events":[]
    },indent=2))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("video",type=Path)
    p.add_argument("output",type=Path)
    p.add_argument("--stride",type=int,default=1)
    args=p.parse_args()
    if args.stride<1:
        p.error("--stride must be positive.")
    collect(args.video,args.output,args.stride)
