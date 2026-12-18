#!/usr/bin/env python3
"""Feed the stain-normalization runs to Slurm only while nobody else is waiting.

Run it in tmux on the GPU node and leave it:

    tmux new -s stain-arms
    python embed/virchow/dispatch-stain-arms.py

The runs are slide-level embeddings of TCGA and CPTAC with and without stain
normalization:

    CPTAC  none, macenko, reinhard   (all 11 collections as one corpus)
    TCGA   macenko, reinhard         (TCGA "none" is the existing embeddings/virchow)

Each arm is cut into short shards (`embed-corpus.sbatch` jobs, ~1 h each at the
pipeline's ~1200 tiles/s), then one `aggregate.sbatch` job writes its hist.h5. All
are slide-level only (no per-tile features) with 1024 px thumbnails. CPTAC goes
first, since its three arms are a quarter of the work and finish early.

**Why a dispatcher and not a queue full of jobs.** On this cluster every job has
priority 1, so `--nice` does nothing and Slurm runs jobs strictly in submission
order. Jobs submitted up front would hold places in line ahead of everyone who
came later. Even capped at 2 GPUs, they would starve anyone's 3- or 4-GPU job:
every time one of ours finished, our next one would take the freed GPU. So this
holds the work itself and submits a shard only when, at that moment:

* no job of anyone else's that could run on this node is waiting for resources
  (state PENDING, reason Priority, Resources or None). Only this node is
  watched, since the data lives here: a job in a partition this node is not in,
  or pinned to another node, does not count,
* fewer than `--max-gpus` of ours are running, and
* a GPU on the node is free right now, so the shard starts immediately rather
  than waiting in line,

and only once all of that has held for `--settle-checks` checks in a row. That
pause is for job chains: when someone's job ends, the next job in their chain
(`--dependency`) frees from "Dependency" a moment *after* the GPU frees, and a
dispatcher that pounced on the free GPU would take it from them. Jobs still
waiting on a dependency otherwise do not count, or anyone's long chain would
stall the run indefinitely.

A job of ours that is somehow still pending when someone else's job arrives is
cancelled and put back, so nobody ever waits behind us in the queue. Our running
jobs are never touched: Slurm can't preempt, and a shard is short, so the most
anyone waits for one of our GPUs is the remainder of one shard (`--time-limit`).
Your own other jobs count as "someone else" too.

**How it knows a job's outcome.** There is no sacct here, so each job writes its
exit code to `<state-dir>/status/<jobid>.exit` (see STATUS_DIR in the sbatch
scripts). A shard that exits 0 is done. Any other code is retried, up to
`--max-attempts` in total. Resume makes a retry cheap: slides already embedded
are skipped. So is a job that vanished without a file, which is a time-limit
kill. An arm's aggregate job is submitted once every one of its shards is done.
An arm with a shard out of attempts is reported and never aggregated.

**State survives restarts.** Progress is saved to `<state-dir>/state.json` after
every change, so Ctrl-C or a dead tmux loses nothing. Jobs already running keep
running, and rerunning the same command picks up where it left off. To stop for
good, Ctrl-C and `scancel` the running jobs, which the status line lists. Job
logs go to `<state-dir>/logs/`.

Only the standard library is used, and only `squeue`, `sbatch`, `scancel`,
`scontrol` and `sinfo`, all of which come with every Slurm install. Each job runs in the
virchow-embedder image, so rebuild it before the first run (README.md#build).
"""

from __future__ import annotations

import argparse
import datetime
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
EMBED_SBATCH = HERE / "embed-corpus.sbatch"
AGGREGATE_SBATCH = HERE / "aggregate.sbatch"

# pending reasons that mean "waiting for a GPU or for its turn". Others --
# Dependency, BeginTime, JobHeld*, ... -- are not waiting on us and must not
# stall the dispatcher indefinitely
COMPETING_REASONS = {"Priority", "Resources", "None"}
# a finished job's status file can lag its disappearance from squeue by a
# filesystem flush; wait this long before calling a missing file a kill
STATUS_GRACE_S = 120
# environment every embed job gets: slide-level only, small thumbnails
COMMON_ENV = {"FEATURES": "0", "THUMBNAIL_WIDTH": "1024"}


def now() -> str:
    return datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def log(msg: str):
    print(f"[{now()}] {msg}", flush=True)


def run(cmd: list[str], **kw) -> str:
    return subprocess.run(
        cmd, check=True, capture_output=True, text=True, **kw
    ).stdout.strip()


# -------------------------------------------------------------------- plan


def build_plan(root: Path, tcga_shards: int, cptac_shards: int) -> list[dict]:
    """Every job of the run, in dispatch order: each arm's shards, then its aggregate."""
    tcga, cptac = root / "tcga", root / "cptac"
    arms = [
        (
            "cptac",
            "none",
            cptac / "primary-tumor-wsis",
            cptac / "embeddings/virchow",
            cptac_shards,
        ),
        (
            "cptac",
            "macenko",
            cptac / "primary-tumor-wsis",
            cptac / "embeddings/virchow-macenko",
            cptac_shards,
        ),
        (
            "cptac",
            "reinhard",
            cptac / "primary-tumor-wsis",
            cptac / "embeddings/virchow-reinhard",
            cptac_shards,
        ),
        (
            "tcga",
            "macenko",
            tcga / "primary-tumor-dx-wsis",
            tcga / "embeddings/virchow-macenko",
            tcga_shards,
        ),
        (
            "tcga",
            "reinhard",
            tcga / "primary-tumor-dx-wsis",
            tcga / "embeddings/virchow-reinhard",
            tcga_shards,
        ),
    ]
    items = []
    for corpus, stain, slides, out, shards in arms:
        arm = f"{corpus}-{stain}"
        env = {"STAIN_NORM": stain, "SLIDE_DIR": str(slides), "OUT_DIR": str(out)}
        for i in range(shards):
            items.append(
                {
                    "key": f"{arm}/{i:02d}",
                    "arm": arm,
                    "kind": "embed",
                    "env": {
                        **COMMON_ENV,
                        **env,
                        "SHARD": str(i),
                        "SHARDS": str(shards),
                    },
                }
            )
        items.append(
            {
                "key": f"{arm}/aggregate",
                "arm": arm,
                "kind": "aggregate",
                "env": {"OUT_DIR": str(out)},
            }
        )
    return items


# ------------------------------------------------------------------- slurm


def squeue() -> list[dict]:
    """Every job in the queue, all users: id, user, state, reason, requested nodes, partitions."""
    out = run(["squeue", "-h", "-o", "%i|%u|%T|%r|%n|%P"])
    jobs = []
    for line in out.splitlines():
        parts = line.split("|")
        if len(parts) != 6:
            continue
        job_id, user, state, reason, reqnodes, partitions = (p.strip() for p in parts)
        jobs.append(
            {
                "id": job_id,
                "user": user,
                "state": state,
                "reason": reason,
                "reqnodes": reqnodes,
                # a pending job submitted to several partitions lists them all
                "partitions": set(filter(None, partitions.split(","))),
            }
        )
    return jobs


_hostnames_cache: dict[str, list[str]] = {}


def could_use_node(reqnodes: str, node: str) -> bool:
    """Whether a pending job could land on `node`: true unless pinned elsewhere."""
    if not reqnodes or reqnodes == "(null)":
        return True
    if reqnodes not in _hostnames_cache:
        try:
            _hostnames_cache[reqnodes] = run(
                ["scontrol", "show", "hostnames", reqnodes]
            ).split()
        except subprocess.CalledProcessError:
            _hostnames_cache[reqnodes] = [node]  # can't tell: assume it competes
    return node in _hostnames_cache[reqnodes]


def tres_gpus(tres: str) -> int | None:
    """`gres/gpu=N` out of a TRES string such as `cpu=8,gres/gpu=2`, or None if absent."""
    m = re.search(r"(?:^|,)gres/gpu=(\d+)", tres)
    return int(m.group(1)) if m else None


def gres_gpus(gres: str) -> int | None:
    """GPU count out of a GRES string, or None if it names no GPUs.

    Typed or not, with or without socket and index annotations:
    `gpu:h200_rail0:2(S:0),gpu:h200_rail1:2(S:1)` -> 4, and the GresUsed form
    `gpu:h200_rail0:1(IDX:0),gpu:h200_rail1:0(IDX:N/A)` -> 1. Commas inside the
    parentheses (`IDX:0,2`) are not separators.
    """
    total, found = 0, False
    for part in re.split(r",(?![^()]*\))", gres):
        fields = re.sub(r"\(.*?\)", "", part).strip().split(":")
        if fields[0] != "gpu":
            continue
        found = True
        if len(fields) >= 2 and fields[-1].isdigit():
            total += int(fields[-1])
        else:  # `gpu` or `gpu:TYPE` with no count means one
            total += 1
    return total if found else None


def node_info(node: str) -> tuple[int | None, set[str] | None]:
    """(free GPUs, partitions) of `node`; either is None if Slurm does not say.

    Free means not allocated to anyone. Where GPUs are counted as TRES, scontrol's
    CfgTRES / AllocTRES carry both numbers. Where they are not -- typed GRES such
    as kg35-nvl02's `gpu:h200_rail0:2,gpu:h200_rail1:2` -- the total comes from
    the node's `Gres=` and the allocated count from sinfo's GresUsed, since
    scontrol does not show it. Called once a cycle.
    """
    try:
        out = run(["scontrol", "show", "node", node, "-o"])
    except subprocess.CalledProcessError:
        return None, None
    fields = dict(f.split("=", 1) for f in out.split() if "=" in f)
    partitions = set(filter(None, fields.get("Partitions", "").split(","))) or None

    total = tres_gpus(fields.get("CfgTRES", ""))
    if total is not None:
        return total - (tres_gpus(fields.get("AllocTRES", "")) or 0), partitions
    total = gres_gpus(fields.get("Gres", ""))
    if total is None:
        return None, partitions
    used = gres_gpus(fields["GresUsed"]) if "GresUsed" in fields else None
    if used is None:
        try:
            used = gres_gpus(
                run(["sinfo", "-h", "-N", "-n", node, "-O", "GresUsed:500"])
            )
        except subprocess.CalledProcessError:
            used = None
    if used is None:
        return None, partitions
    return total - used, partitions


def competes(job: dict, node: str, node_partitions: set[str] | None) -> bool:
    """Whether a pending job could be waiting for `node`.

    Conservative where scontrol or squeue say nothing: an unknown partition list
    or an unpinned job counts as competing.
    """
    if (
        node_partitions is not None
        and job["partitions"]
        and not (job["partitions"] & node_partitions)
    ):
        return False
    return could_use_node(job["reqnodes"], node)


def submit(item: dict, *, state_dir: Path, time_limit: str) -> str:
    env = {**os.environ, **item["env"], "STATUS_DIR": str(state_dir / "status")}
    cmd = ["sbatch", "--parsable", f"--output={state_dir / 'logs'}/%x-%j.log"]
    if item["kind"] == "embed":
        cmd += [f"--time={time_limit}", str(EMBED_SBATCH)]
    else:
        cmd += [str(AGGREGATE_SBATCH)]
    job_id = run(cmd, env=env).split(";")[0].strip()
    # --parsable prints the id alone; anything else means the submission did
    # not do what we think, and tracking a bogus id would misread the queue
    if not job_id.isdigit():
        raise RuntimeError(f"sbatch printed {job_id!r}, not a job id")
    return job_id


# ------------------------------------------------------------------- state


class State:
    """Per-item status, persisted to JSON after every change.

    An item is `todo`, `running` (with `job_id`), `done`, or `failed` (out of
    attempts). `attempts` counts jobs that started and did not exit 0; a job we
    cancel while it is still pending does not count against it.
    """

    def __init__(self, path: Path, items: list[dict]):
        self.path = path
        self.items = {it["key"]: it for it in items}
        saved = json.loads(path.read_text()) if path.exists() else {}
        self.status = {
            k: saved.get(k, {"status": "todo", "attempts": 0}) for k in self.items
        }
        stale = sorted(set(saved) - set(self.items))
        if stale:
            raise SystemExit(
                f"{path} has items this plan does not ({', '.join(stale[:3])}...);"
                " it is from a different plan -- use another --state-dir"
            )

    def save(self):
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps(self.status, indent=1, sort_keys=True))
        os.replace(tmp, self.path)

    def with_status(self, status: str) -> list[str]:
        return [k for k, v in self.status.items() if v["status"] == status]

    def arm_shards(self, arm: str) -> list[str]:
        return [
            self.status[k]["status"]
            for k, it in self.items.items()
            if it["arm"] == arm and it["kind"] == "embed"
        ]


# -------------------------------------------------------------------- loop


def reconcile(
    state: State, queued: set[str], status_dir: Path, max_attempts: int
) -> bool:
    """Settle every `running` item whose job has left the queue. True if anything changed."""
    changed = False
    for key in state.with_status("running"):
        st = state.status[key]
        if st["job_id"] in queued:
            continue
        exit_file = status_dir / f"{st['job_id']}.exit"
        if exit_file.exists():
            rc = int(exit_file.read_text().strip() or -1)
        else:
            if "gone_since" not in st:
                st["gone_since"] = time.time()
                changed = True
            if time.time() - st["gone_since"] < STATUS_GRACE_S:
                continue
            rc = None  # killed before it could write one: a time-limit kill
        st.pop("gone_since", None)
        if rc == 0:
            st.update(status="done", job_id=None)
            log(f"{key}: job {exit_file.stem} done")
        else:
            st["attempts"] += 1
            outcome = f"exit {rc}" if rc is not None else "no exit status (killed?)"
            if st["attempts"] >= max_attempts:
                st.update(status="failed", job_id=None, last=outcome)
                log(
                    f"{key}: job {exit_file.stem} {outcome}; out of attempts, giving up"
                )
            else:
                st.update(status="todo", job_id=None, last=outcome)
                log(
                    f"{key}: job {exit_file.stem} {outcome}; will retry"
                    f" ({st['attempts']}/{max_attempts} attempts used)"
                )
        changed = True
    return changed


def main(args) -> int:
    state_dir = args.state_dir.expanduser().resolve()
    (state_dir / "status").mkdir(parents=True, exist_ok=True)
    (state_dir / "logs").mkdir(parents=True, exist_ok=True)
    items = build_plan(args.root, args.tcga_shards, args.cptac_shards)
    state = State(state_dir / "state.json", items)
    state.save()
    for d in {it["env"]["SLIDE_DIR"] for it in items if it["kind"] == "embed"}:
        if not Path(d).is_dir():
            log(f"no slide directory {d}")
            return 1
    log(
        f"{len(items)} jobs ({sum(it['kind'] == 'embed' for it in items)} shards), state in {state_dir};"
        f" at most {args.max_gpus} GPUs on {args.node}, only while nobody else is waiting"
    )

    last_line, last_line_t = "", 0.0
    clear_checks = 0
    try:
        while True:
            jobs = squeue()
            queued = {j["id"] for j in jobs}
            changed = reconcile(state, queued, state_dir / "status", args.max_attempts)

            free, node_partitions = node_info(args.node)
            ours = {state.status[k]["job_id"]: k for k in state.with_status("running")}
            foreign_waiting = [
                j
                for j in jobs
                if j["id"] not in ours
                and j["state"] == "PENDING"
                and j["reason"] in COMPETING_REASONS
                and competes(j, args.node, node_partitions)
            ]
            our_pending = [
                j["id"] for j in jobs if j["id"] in ours and j["state"] == "PENDING"
            ]

            # never sit in line ahead of someone: if anyone is waiting and one of
            # ours is too, ours goes back into the pile
            if foreign_waiting and our_pending:
                for job_id in our_pending:
                    subprocess.run(["scancel", job_id], check=False)
                    key = ours.pop(job_id)
                    state.status[key].update(status="todo", job_id=None)
                    log(
                        f"{key}: cancelled pending job {job_id} -- someone else is waiting"
                    )
                changed = True

            # an arm with a shard out of attempts can never be aggregated; settle
            # its aggregate as failed so the run can still finish
            for key in state.with_status("todo"):
                it = state.items[key]
                if it["kind"] == "aggregate" and "failed" in state.arm_shards(
                    it["arm"]
                ):
                    state.status[key].update(status="failed", last="a shard failed")
                    log(f"{key}: not aggregating, a shard of {it['arm']} failed")
                    changed = True

            # how long the coast has been clear for a new shard; see --settle-checks
            gpu_ok = free is None or free >= 1
            if not foreign_waiting and not our_pending and gpu_ok:
                clear_checks += 1
            else:
                clear_checks = 0

            # at most one submission a cycle, so squeue and the node's allocation
            # reflect it before the next decision
            if not foreign_waiting and not our_pending:
                running_embed = sum(
                    state.items[k]["kind"] == "embed" for k in ours.values()
                )
                # an unreadable GPU count does not block: a job of ours that ends
                # up pending is cancelled as soon as anyone else is waiting
                for key in state.with_status("todo"):
                    it = state.items[key]
                    if it["kind"] == "aggregate":
                        if set(state.arm_shards(it["arm"])) != {"done"}:
                            continue
                    else:
                        if running_embed >= args.max_gpus:
                            continue
                        if clear_checks < args.settle_checks:
                            continue
                    try:
                        job_id = submit(
                            it, state_dir=state_dir, time_limit=args.time_limit
                        )
                    except subprocess.CalledProcessError as exc:
                        log(f"{key}: sbatch failed: {exc.stderr.strip()}")
                        break
                    except RuntimeError as exc:
                        log(f"{key}: {exc}; not tracking it, check squeue by hand")
                        break
                    state.status[key].update(status="running", job_id=job_id)
                    # saved at once: a restart that lost this id would submit the
                    # same shard again while this job is still running
                    state.save()
                    if it["kind"] == "embed":
                        clear_checks = 0  # the next shard waits its own settle
                    log(f"{key}: submitted job {job_id}")
                    changed = True
                    break

            if changed:
                state.save()

            done, failed = state.with_status("done"), state.with_status("failed")
            running = state.with_status("running")
            if len(done) + len(failed) == len(items):
                log(f"finished: {len(done)} done, {len(failed)} failed")
                for key in failed:
                    log(f"  failed: {key} ({state.status[key].get('last')})")
                # an arm with a failed shard never got its aggregate
                return 1 if failed else 0
            running_desc = " ".join(f"{k}={state.status[k]['job_id']}" for k in running)
            line = (
                f"{len(done)}/{len(items)} done, {len(failed)} failed,"
                f" running: {running_desc or 'none'}"
                + (
                    f"; holding back for {len(foreign_waiting)} waiting job(s)"
                    if foreign_waiting
                    else ""
                )
            )
            if line != last_line or time.time() - last_line_t > 600:
                log(line)
                last_line, last_line_t = line, time.time()
            time.sleep(args.interval)
    except KeyboardInterrupt:
        state.save()
        running = [state.status[k]["job_id"] for k in state.with_status("running")]
        log(
            "stopped; nothing more will be submitted. Running jobs keep running:"
            f" {' '.join(running) or 'none'}. Rerun to resume, or scancel them to stop for good."
        )
        return 130


if __name__ == "__main__":
    p = argparse.ArgumentParser(
        description=__doc__.split("\n", 1)[0],
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument(
        "--root", type=Path, default=Path("/opt/gpudata/cancer"), help="data root"
    )
    p.add_argument(
        "--state-dir",
        type=Path,
        default=Path("~/virchow-dispatch/stain-arms"),
        help="progress, job exit codes and job logs",
    )
    p.add_argument(
        "--node", default="kg35-nvl02", help="the GPU node the jobs are pinned to"
    )
    p.add_argument(
        "--max-gpus",
        type=int,
        default=4,
        help="most of our embed jobs running at once; 4 is all of kg35-nvl02",
    )
    p.add_argument("--tcga-shards", type=int, default=48, help="shards per TCGA arm")
    p.add_argument("--cptac-shards", type=int, default=12, help="shards per CPTAC arm")
    p.add_argument(
        "--time-limit",
        default="3:00:00",
        help="sbatch --time for each shard; a shard is ~1 h at full speed",
    )
    p.add_argument(
        "--max-attempts",
        type=int,
        default=3,
        help="jobs per shard before it is given up on",
    )
    p.add_argument(
        "--interval", type=float, default=60.0, help="seconds between queue checks"
    )
    p.add_argument(
        "--settle-checks",
        type=int,
        default=2,
        help="consecutive checks the node must be free and nobody waiting before a"
        " shard is submitted, so a job chain's next link gets the GPU its last one freed",
    )
    sys.exit(main(p.parse_args()))
