"""Download the example's Roman WFI L2 images from MAST into data/.

    python download.py                      # every file in images.txt, into data/
    python download.py --list images.txt --dest data --workers 4

Needs astroquery 0.4.11 or later (`pip install "astroquery>=0.4.11"`). Files already in the destination are skipped,
and each file is written to a temporary name and renamed when complete, so an interrupted download is never mistaken
for a finished one: run the script again to resume.

Until the data are public, MAST serves them only to an authenticated session: set the environment variable
MAST_API_TOKEN to a token from https://auth.mast.stsci.edu/token. Without it, the script downloads anonymously.
"""
import argparse
import os
import sys
from concurrent.futures import ThreadPoolExecutor

from astroquery.mast import MastMissions

HERE = os.path.dirname(os.path.abspath(__file__))


def read_list(path):
    """The file names in an image list: one per line, blank lines and lines starting with '#' skipped."""
    with open(path) as f:
        return [s for s in (line.strip() for line in f) if s and not s.startswith("#")]


def download_one(missions, name, dest):
    """Download one file to `dest` through a temporary name; returns an error message, or None."""
    part = f"{dest}.{os.getpid()}.part"
    try:
        status, msg, _ = missions.download_file(name, local_path=part, cache=False, verbose=False)
        if status == "COMPLETE" and os.path.exists(part):
            os.replace(part, dest)
            return None
        return msg or status
    except Exception as err:  # astroquery and requests raise various errors
        return f"{type(err).__name__}: {err}"
    finally:
        if os.path.exists(part):
            os.remove(part)


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--list", default=os.path.join(HERE, "images.txt"), help="the image list (default: images.txt)")
    p.add_argument("--dest", default=os.path.join(HERE, "data"), help="where to put the files (default: data/)")
    p.add_argument("--workers", type=int, default=4, help="downloads at a time (default: 4)")
    args = p.parse_args()

    names = read_list(args.list)
    os.makedirs(args.dest, exist_ok=True)
    todo = [n for n in names if not os.path.exists(os.path.join(args.dest, n))]
    print(f"{len(names)} file{'s' if len(names) != 1 else ''} in {args.list}: {len(names) - len(todo)} already in {args.dest}, "
          f"{len(todo)} to download")
    if not todo:
        return 0

    missions = MastMissions(mission="roman")
    token = os.environ.get("MAST_API_TOKEN")
    if token:
        missions.login(token=token)
    else:
        print("MAST_API_TOKEN is not set: downloading anonymously, which works only once the data are public")

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        errors = list(pool.map(lambda n: download_one(missions, n, os.path.join(args.dest, n)), todo))
    failed = [(n, e) for n, e in zip(todo, errors) if e is not None]
    for n, e in failed:
        print(f"failed: {n}: {e}", file=sys.stderr)
    print(f"downloaded {len(todo) - len(failed)} of {len(todo)}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
