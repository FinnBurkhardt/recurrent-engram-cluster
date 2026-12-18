#!/usr/bin/env python3
"""Build a reproducible cluster plan, execute seed shards, and collect outputs."""
import argparse
import csv
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import shlex
import shutil
import subprocess
import tempfile

ROOT = Path(__file__).resolve().parents[1]
MODEL_FILES = [ROOT / "src" / name for name in ("recurrent.cpp", "neuron.cpp")]
MODEL_ARGS = ("cue_drive", "width", "threshold", "plateau", "axon_gain", "spine_gain",
              "pulse_s", "period_s", "tau_ca_s", "dendritic_cue_drive", "protocol")


MECHANISM_DEFAULTS = dict(stabilization=0, stability_tau_s=30, spine_budget=0,
                          overlap_percent=0, inter_block_recovery_s=0, post_b_recovery_s=0)
PLATEAU_DEFAULTS = dict(plateau_learning=0, heterosynaptic=0, branch_competition=0)
SEQUENTIAL = ("sequential", "sequential_a_only", "sequential_rest", "alternating_matched")


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def source_hashes():
    return {str(path.relative_to(ROOT)): digest(path) for path in MODEL_FILES}


def revision():
    result = subprocess.run(["git", "-C", str(ROOT), "rev-parse", "HEAD"],
                            stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True)
    return result.stdout.strip() if result.returncode == 0 else None


def build_name(condition):
    return f"e{condition['excitatory']}_i{condition['inhibitory']}_g{condition['cohort']}"


def prepare(config, run):
    raw = json.loads(config.read_text())
    baseline = raw["baseline"]
    start, count, shard = [raw[k] for k in ("seed_base", "seeds_per_condition", "seeds_per_shard")]
    if not (0 <= start and 1 <= shard <= count <= 1000):
        raise ValueError("Invalid seed base, number of seeds or shard size")
    conditions = []
    for e in raw["population_sizes"]:
        for p in raw["cohort_percentages"]:
            if e*p % 100:
                raise ValueError("Cohort percentage gives a noninteger size")
            conditions.append(dict(baseline, name=f"e{e}_cue{p:02}", excitatory=e, cohort=e*p//100))
    if "variants" in raw or "overlap_percentages" in raw:
        conditions = [
            dict(condition, **variant, overlap_percent=overlap,
                 name=f"{condition['name']}_{variant_name}_overlap{overlap:02}")
            for condition in conditions for variant_name, variant in raw["variants"].items()
            for overlap in raw["overlap_percentages"]
        ]
    conditions += [dict(baseline, **item) for item in raw["additional_conditions"]]
    tasks, topologies, names = [], {}, set()
    for c in conditions:
        e, g = c["excitatory"], c["cohort"]
        if e % 4 or g % 2 or not (2 <= g < e/2):
            raise ValueError(f"Invalid population or cue size in {c['name']}")
        if not re.fullmatch(r"[a-z0-9_]+", c["name"]) or c["name"] in names:
            raise ValueError(f"Invalid or duplicate condition name {c['name']}")
        names.add(c["name"])
        c["inhibitory"] = e//4
        if c["pulses"] < 2 or c["pulses"] % 2 or c["recovery_s"] < 20:
            raise ValueError(f"Invalid training schedule in {c['name']}")
        sequential = c["protocol"] in SEQUENTIAL
        if c["protocol"] not in ("train", "rest", *SEQUENTIAL) or not 1 <= c["pulse_s"] < c["period_s"]:
            raise ValueError(f"Invalid cue protocol in {c['name']}")
        if any(key in c for key in PLATEAU_DEFAULTS):
            for key, default in PLATEAU_DEFAULTS.items():
                c.setdefault(key, default)
            if (type(c["plateau_learning"]) is not int or c["plateau_learning"] not in (0, 1)
                    or not 0 <= c["heterosynaptic"] <= 2
                    or not 0 <= c["branch_competition"] < float("inf")
                    or (not c["plateau_learning"] and (c["heterosynaptic"] or c["branch_competition"]))):
                raise ValueError(f"Invalid plateau parameters in {c['name']}")
        if sequential or any(key in c for key in (*MECHANISM_DEFAULTS, *PLATEAU_DEFAULTS)):
            for key, default in MECHANISM_DEFAULTS.items():
                c.setdefault(key, default)
            overlap = c["overlap_percent"]
            budget = c["spine_budget"]
            if (not isinstance(overlap, int) or not 0 <= overlap < 100
                    or overlap*g % 100 or g*(100-overlap)//100 < 2):
                raise ValueError(f"Invalid overlap in {c['name']}")
            if (budget != int(budget) or (budget != 0 and budget < 120)
                    or not 0 <= c["stabilization"] <= 100 or not c["stability_tau_s"] > 0):
                raise ValueError(f"Invalid plasticity parameters in {c['name']}")
            recoveries = (c["inter_block_recovery_s"], c["post_b_recovery_s"])
            if any(not isinstance(value, int) for value in recoveries) or (
                    sequential and min(recoveries) < 20) or (
                    not sequential and (overlap or any(recoveries))):
                raise ValueError(f"Invalid recovery schedule in {c['name']}")
        topologies.setdefault(build_name(c), len(topologies))
        c["first_seed"] = start + 1000*topologies[build_name(c)]
        c["n"] = count
        for offset in range(0, count, shard):
            tasks.append(dict(index=len(tasks), condition=c["name"],
                              first_seed=c["first_seed"]+offset, n=min(shard,count-offset)))
    plan = dict(config_sha256=digest(config), revision=revision(), sources=source_hashes(),
                conditions=conditions, tasks=tasks)
    run.mkdir(parents=True, exist_ok=True)
    with (run/"plan.json").open("x") as stream:
        json.dump(plan, stream, indent=2)
        stream.write("\n")
    print(f"{len(conditions)} conditions, {len(tasks)} shards and {len(conditions)*count} paired network runs")


def read_plan(run):
    p = run / "plan.json"
    return json.loads(p.read_text())


def build(run):
    p = read_plan(run)
    if p["sources"] != source_hashes():
        raise ValueError("Model sources differ from the run plan")
    compiler = shlex.split(os.environ.get("CXX", "g++"))
    flags = shlex.split(os.environ.get("ENGRAM_CXXFLAGS", "-O3 -std=c++17 -Wall -Wextra -pedantic"))
    version = subprocess.check_output(compiler+["--version"], text=True).splitlines()[0]
    target = run / "build"
    target.mkdir(exist_ok=True)
    for c in {build_name(c):c for c in p["conditions"]}.values():
        name = build_name(c)
        output = target / name
        info = target / (name+".json")
        settings = dict(compiler=version, invocation=compiler, flags=flags, sources=p["sources"],
                        topology=[c[k] for k in ("excitatory","inhibitory","cohort")])
        if info.exists() and output.exists():
            previous = json.loads(info.read_text())
            if previous == dict(settings, binary_sha256=digest(output)):
                print(f"Using {output}")
                continue
            raise ValueError(f"Build settings changed for {name}. Prepare a new run to rebuild.")
        with tempfile.TemporaryDirectory(dir=target) as tmp:
            binary = Path(tmp)/name
            subprocess.run(compiler+flags+["-fopenmp",
                           f"-DENGRAM_EXCITATORY={c['excitatory']}",
                           f"-DENGRAM_INHIBITORY={c['inhibitory']}",
                           f"-DENGRAM_COHORT={c['cohort']}",
                           str(MODEL_FILES[0]),"-o",str(binary)],check=True)
            stamp = Path(tmp)/(name+".json")
            stamp.write_text(json.dumps(dict(settings, binary_sha256=digest(binary)),indent=2)+"\n")
            binary.replace(output)
            stamp.replace(info)
        print(f"Built {output}")


def conditions(plan):
    return {c["name"]:c for c in plan["conditions"]}


def target_for(run, task):
    return run / "shards" / task["condition"] / f"{task['index']:04}"


def completed(target, task):
    stamp = target / "success.json"
    if not stamp.is_file():
        return False
    known = json.loads(stamp.read_text())
    return (known["task"] == task and
            all((target/name).is_file() and digest(target/name)==expected
                for name,expected in known["files"].items()))


def check_rows(rows,task,condition):
    stages = ("baseline", "recovered")
    if condition["protocol"] in SEQUENTIAL:
        stages += ("before_B", "after_B")
    expected={(s,mode,stage) for s in range(task["first_seed"],task["first_seed"]+task["n"])
              for mode in ("local","pooled") for stage in stages}
    actual={(int(row["seed"]),row["mode"],row["stage"]) for row in rows}
    if expected!=actual or len(rows)!=len(expected):
        raise ValueError(f"Incomplete or duplicated summary in shard {task['index']}")


def run_task(run,index,cpus):
    p = read_plan(run)
    task = p["tasks"][index]
    c = conditions(p)[task["condition"]]
    binary = run/"build"/build_name(c)
    info = json.loads(binary.with_suffix(".json").read_text())
    if info["sources"] != p["sources"] or info["binary_sha256"] != digest(binary):
        raise ValueError("Binary does not match the run plan")
    target = target_for(run,task)
    target.parent.mkdir(parents=True,exist_ok=True)
    with target.with_suffix(".lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        if completed(target,task):
            print(f"Shard {index} already complete",flush=True)
            return
        if target.exists():
            raise ValueError(f"Invalid completed output {target}. Preserve it before retrying.")
        with tempfile.TemporaryDirectory(prefix=f".{index}-",dir=target.parent) as tmp:
            temp=Path(tmp)
            args=[task["n"],task["first_seed"],c["pulses"],c["recovery_s"],str(temp)]
            args.extend(c[k] for k in MODEL_ARGS)
            if any(key in c for key in MECHANISM_DEFAULTS):
                args.extend(c.get(key, default) for key, default in MECHANISM_DEFAULTS.items())
            if any(key in c for key in PLATEAU_DEFAULTS):
                args.extend(c.get(key, default) for key, default in PLATEAU_DEFAULTS.items())
            env=dict(os.environ,OMP_NUM_THREADS=str(max(1,min(cpus,task["n"]))))
            subprocess.run([str(binary),*(str(x) for x in args)],env=env,check=True)
            with (temp/"runs.csv").open() as stream:
                check_rows(list(csv.DictReader(stream)),task,c)
            files={name:digest(temp/name) for name in ("config.txt","runs.csv","trace.csv","branch_probes.csv")}
            (temp/"success.json").write_text(json.dumps(dict(task=task,files=files,
                         binary_sha256=info["binary_sha256"]),indent=2)+"\n")
            # Move the fully verified directory atomically before temporary cleanup.
            temp.rename(target)
    print(f"Finished shard {index} for {c['name']}",flush=True)


def collect(run):
    p = read_plan(run)
    groups=conditions(p)
    pending=[]
    for task in p["tasks"]:
        if not completed(target_for(run,task),task):
            pending.append(str(task["index"]))
    if pending:
        raise ValueError("Missing or invalid shards: "+",".join(pending))
    result=run/"collected"
    if result.exists():
        raise ValueError(f"{result} already exists. Keep it as a snapshot or use another run.")
    with tempfile.TemporaryDirectory(prefix=".collect-",dir=run) as tmp:
        stage=Path(tmp)
        for name,c in groups.items():
            dest=stage/name
            dest.mkdir()
            rows=[]
            for task in p["tasks"]:
                if task["condition"]!=name:
                    continue
                target=target_for(run,task)
                for table in ("runs.csv","trace.csv","branch_probes.csv"):
                    if table not in json.loads((target/"success.json").read_text())["files"]:
                        if table=="branch_probes.csv":
                            continue
                        raise ValueError(f"Missing {table} in shard {task['index']}")
                    with (target/table).open() as stream:
                        reader=csv.DictReader(stream)
                        data=list(reader) if table=="runs.csv" else None
                        with (dest/table).open("a",newline="") as out:
                            writer=csv.DictWriter(out,fieldnames=reader.fieldnames)
                            if out.tell()==0:
                                writer.writeheader()
                            if data is not None:
                                check_rows(data,task,c)
                                writer.writerows(data)
                                rows.extend(data)
                            else:
                                writer.writerows(reader)
            check_rows(rows,dict(index=name,first_seed=c["first_seed"],n=c["n"]),c)
            metadata={k:v for k,v in c.items() if k not in ("name","n")}
            metadata.update(seeds=c["n"],contacts_per_branch=60)
            (dest/"config.txt").write_text(" ".join(f"{k}={v}" for k,v in metadata.items())+"\n")
        shutil.copyfile(run/"plan.json",stage/"plan.json")
        stage.rename(result)
    print(f"Collected {len(groups)} conditions at {result}")


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    commands=parser.add_subparsers(dest="action",required=True)
    for name in ("prepare","build","task","status","collect","count"):
        p=commands.add_parser(name)
        p.add_argument("run",type=Path)
        if name=="prepare":
            p.add_argument("--config",default=ROOT/"configs/experiment.json",type=Path)
        if name=="task":
            p.add_argument("index",type=int)
            p.add_argument("--cpus",type=int,default=1)
    args=parser.parse_args()
    run=args.run.resolve()
    if args.action=="prepare":
        prepare(args.config,run)
    elif args.action=="build":
        build(run)
    elif args.action=="task":
        if not 0 <= args.index < len(read_plan(run)["tasks"]) or args.cpus < 1:
            parser.error("Task index or CPU count is out of bounds")
        run_task(run,args.index,args.cpus)
    elif args.action=="collect":
        collect(run)
    elif args.action=="count":
        print(len(read_plan(run)["tasks"]))
    else:
        tasks=read_plan(run)["tasks"]
        done=sum(completed(target_for(run,t),t) for t in tasks)
        print(f"{done}/{len(tasks)} shards complete")


if __name__=="__main__":
    main()
