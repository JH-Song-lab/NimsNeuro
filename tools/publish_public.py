"""Publish the committed code to the public GitHub repository, the update source of update_nims.bat.

The public repository keeps its own history: each publish adds ONE commit on top of the public main whose
files are exactly the committed files of a local branch (default: the current one). The development history
(other people's commits and e-mail addresses) and uncommitted changes are never sent.

    python tools/publish_public.py              # publish the current branch
    python tools/publish_public.py --dry-run    # show what would be published, send nothing
    python tools/publish_public.py --ref main   # publish another branch
"""
import argparse
import re
import subprocess
import sys

REMOTE = "public"
URL = "https://github.com/JH-Song-lab/NimsNeuro.git"
BRANCH = "main"
# public commits carry the GitHub no-reply address, not a personal e-mail
NAME = "JH-Song-lab"
EMAIL = "318078086+JH-Song-lab@users.noreply.github.com"
SOURCE_TAG = "Source-commit:"


def git(*args, check=True):
    r = subprocess.run(["git", *args], capture_output=True, text=True, encoding="utf-8")
    if check and r.returncode != 0:
        sys.exit(f"git {' '.join(args)} failed:\n{r.stderr.strip()}")
    return r.stdout.strip()


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--ref", default="HEAD", help="local branch or commit to publish (default: current branch)")
    ap.add_argument("--dry-run", action="store_true", help="show what would be published, send nothing")
    a = ap.parse_args()

    remotes = git("remote").split()
    if REMOTE not in remotes:
        git("remote", "add", REMOTE, URL)
        print(f"added remote '{REMOTE}' -> {URL}")

    src = git("rev-parse", "--verify", f"{a.ref}^{{commit}}")
    tree = git("rev-parse", f"{src}^{{tree}}")

    has_main = bool(git("ls-remote", "--heads", REMOTE, BRANCH))
    parent = last_src = None
    if has_main:
        git("fetch", "--quiet", REMOTE, BRANCH)
        parent = git("rev-parse", f"refs/remotes/{REMOTE}/{BRANCH}")
        if git("rev-parse", f"{parent}^{{tree}}") == tree:
            print(f"Nothing to publish: public {BRANCH} already has the files of {src[:7]}.")
            return
        m = re.search(rf"^{SOURCE_TAG}\s*([0-9a-f]{{40}})", git("log", "-1", "--format=%B", parent), re.M)
        last_src = m.group(1) if m else None

    changes = ""
    if last_src and subprocess.run(["git", "merge-base", "--is-ancestor", last_src, src],
                                   capture_output=True).returncode == 0:
        changes = git("log", "--no-merges", "--format=- %s", f"{last_src}..{src}")
    version = re.search(r'__version__\s*=\s*"([^"]+)"', git("show", f"{src}:nims/__init__.py"))
    title = f"NIMS Neuro {version.group(1) if version else ''} ({src[:7]})".replace("  ", " ")
    title = ("Update: " if has_main else "First public version: ") + title
    body = f"{title}\n\n" + (f"Changes:\n{changes}\n\n" if changes else "") + f"{SOURCE_TAG} {src}\n"

    print(body)
    if a.dry_run:
        print("(dry run: nothing sent)")
        return

    env_args = ["-c", f"user.name={NAME}", "-c", f"user.email={EMAIL}"]
    cmd = ["git", *env_args, "commit-tree", tree, "-F", "-"] + (["-p", parent] if parent else [])
    r = subprocess.run(cmd, input=body, capture_output=True, text=True, encoding="utf-8")
    if r.returncode != 0:
        sys.exit(f"git commit-tree failed:\n{r.stderr.strip()}")
    new = r.stdout.strip()
    git("push", REMOTE, f"{new}:refs/heads/{BRANCH}")
    git("fetch", "--quiet", REMOTE, BRANCH)
    print(f"Published {src[:7]} as {REMOTE}/{BRANCH} {new[:7]}: {URL.removesuffix('.git')}")


if __name__ == "__main__":
    main()
