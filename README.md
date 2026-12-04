# horus-agent

A Horus target for machines the orchestrator cannot connect to, for example an HPC login node or a lab server behind a VPN.

The machine runs `horus-agent`. It connects **out** to a broker over HTTPS, polls it for work and runs it locally. Nothing listens on the machine, so no inbound port or VPN access is needed.

The target, kind `agent`, works like the SSH target. Each channel primitive (`launch`, `poll`, `put_file`, `get_file`, `mkdir`, ...) becomes an op that the broker queues for the agent, and the agent runs it with Horus's own `LocalTarget`. These work on agent targets exactly as they do on SSH:

- executors (shell, containers, Python environments);
- Slurm with `inner: {kind: agent, ...}`;
- the resource monitor, on open agents (see below);
- transfers.

## Install and register

The machine needs Python 3.13 or newer. `uv` downloads it if it is missing.

```sh
uv tool install horus-agent      # or: pip install horus-agent (also in a conda env)
horus-agent register --url https://api.example.com/api/v1
horus-agent run
```

`register` asks for the one-time token. It also reads it from stdin (`horus-agent register --url ... < token.txt`) or from `HORUS_AGENT_TOKEN`, so it never appears in the process list or shell history.

`register` stores the agent's credential in `~/.config/horus-agent/agent.json` (mode 0600; `run` refuses a config others can read). To use another location, set `HORUS_AGENT_CONFIG`. The agent's name comes from the token when the admin set one in the UI, else from `--name`, else the hostname.

`--work-dir PATH` sets where tasks run on this machine; the default is `~/horus-agent`. It is created if missing, stored in the config, and reported to the broker, so workflows do not set it. `horus-agent run --work-dir PATH` overrides it for one run.

| `register` option | Config key | Meaning |
|---|---|---|
| `--url` | `url` | Broker URL. Must be `https://` (plain `http://` only to `localhost`) |
| `--work-dir` | `work_dir` | Where tasks run |
| `--ca-bundle PEM` | `ca_bundle` | Trust only these CAs for the broker. Default: `SSL_CERT_FILE` or `SSL_CERT_DIR` when set, else the certifi bundle |
| `--job-env NAME` | `job_env` | Pass this variable on to tasks (repeatable) |

To change a setting later, edit `agent.json` and restart the agent, for example:

```sh
python3 -c 'import json,sys; p=sys.argv[1]; c=json.load(open(p)); c["job_env"]=["MODULEPATH","CONDA_EXE"]; json.dump(c,open(p,"w"))' ~/.config/horus-agent/agent.json
```

Which user runs the tasks is set in a root-owned file instead (see [Run tasks as another user](#run-tasks-as-another-user)).

### Pinned install

Each GitHub release has a `requirements.txt` that pins horus-agent and every dependency by hash:

```sh
python3.13 -m venv /opt/horus-agent      # or: conda create -p /opt/horus-agent python=3.13 pip
/opt/horus-agent/bin/pip install --require-hashes -r requirements.txt
```

### Defaults

- The agent refuses to run as root; `--allow-root` overrides it, and tasks then run as root too.
- Files the agent and its tasks create are private to the agent's user (umask 077), and the work dir loses any access for other users.
- Tasks get a minimal environment: `PATH`, `HOME`, `USER`, `LOGNAME`, `SHELL`, `LANG`, `LANGUAGE`, `LC_*`, `TZ`, `TERM`, `TMPDIR`, `SSL_CERT_FILE`, `SSL_CERT_DIR` and the proxy variables, plus `job_env` and the variables the workflow sets. At start the agent logs the names of the variables tasks do not get.
- Variables the workflow sets reach the task through its shell's stdin, never a command line, so other users cannot see them in `ps`.
- `poll` and `signal` act only on jobs the agent launched, and the agent never follows a symlink when it reads a job's output, exit code or pid.

### Run tasks as another user

Without `run_as`, task commands run as the agent's user and can read its token. On a shared or production machine, give tasks their own user. The agent and the task user share the work dir through the task user's group:

```sh
useradd --system --home-dir /var/lib/horus-agent --shell /usr/sbin/nologin horus-agent
useradd --system --home-dir /srv/horus-agent --no-create-home --shell /usr/sbin/nologin horus-job
usermod -aG horus-job horus-agent
install -d -o horus-agent -g horus-agent -m 700 /var/lib/horus-agent
install -d -o horus-agent -g horus-job -m 3770 /srv/horus-agent
```

Then name the task user in `/etc/horus-agent/policy.toml`. The agent refuses to start unless this file and every directory above it are owned by root and not writable by group or others, so the agent's user cannot change it:

```sh
install -d -m 755 /etc/horus-agent
printf '[jobs]\nrun_as = "horus-job"\nrun_as_via = "sudo"\n' > /etc/horus-agent/policy.toml
chmod 644 /etc/horus-agent/policy.toml
```

The same file holds the rest of the machine's policy; see [Policy and approved releases](#policy-and-approved-releases).

With `run_as` set, files are shared with that group (umask 007), never with other users. The token stays in `/var/lib/horus-agent`, which the task user cannot open. `horus-agent register` creates the work dir with this layout (mode `3770`, plus the task user's group when run as root) and adds the sticky bit to a plain `0770` one; `horus-agent run` prints the `chgrp`/`chmod` command when the layout is wrong. `horus-agent doctor` checks the layout (work dir, policy file, `run_as` user, sudo rule, job Python, state dir), one line per check, and exits non-zero when one fails. The sticky bit (`3770`) keeps the task user from renaming or replacing the agent's own folders in the work dir; a strict agent refuses to start on a group-writable work dir without it. Approved jobs get the task user's own home directory as `HOME` (`pw_dir`, outside the work dir), or `[jobs] home` when set, so conda environments, R libraries and caches installed there keep working.

The agent switches user with `/usr/bin/sudo` or `/usr/bin/setpriv`, by absolute path and with a fixed environment, and the task's environment is applied only after the switch:

- `sudo` (default, recommended): the agent itself holds no privilege. Add this rule as `/etc/sudoers.d/horus-agent`:

  ```
  horus-agent ALL=(horus-job) NOPASSWD: ALL
  ```

- `setpriv` (util-linux): the agent holds `CAP_SETUID` and `CAP_SETGID` and drops them for the task. Anyone who takes over the agent's process can then become any user, so prefer `sudo`.

Do not add the agent or task user to the `docker` group: that is root on the machine. Use rootless Podman or Apptainer for container tasks.

### Run it as a system service

`examples/horus-agent.service` is a hardened system unit: `NoNewPrivileges`, `ProtectSystem=strict` with only `/srv/horus-agent` writable, a private `/tmp`, read-only home directories, no capabilities, and Python started with `-I` so nothing in a writable directory is imported. Tasks inherit all of it. With the users and policy above:

```sh
python3.13 -m venv /opt/horus-agent
/opt/horus-agent/bin/pip install --require-hashes -r requirements.txt
sudo -u horus-agent env HORUS_AGENT_CONFIG=/var/lib/horus-agent/agent.json \
    /opt/horus-agent/bin/horus-agent register --url https://api.example.com/api/v1 \
    --work-dir /srv/horus-agent
cp examples/horus-agent.service /etc/systemd/system/
mkdir -p /etc/systemd/system/horus-agent.service.d
cp examples/horus-agent.service.d/run-as-sudo.conf /etc/systemd/system/horus-agent.service.d/
systemctl enable --now horus-agent
```

Drop-ins in `examples/horus-agent.service.d/`:

| File | When |
|---|---|
| `run-as-sudo.conf` | `run_as_via = "sudo"`: lets `sudo` start (no `NoNewPrivileges`, only the capabilities sudo needs) |
| `run-as-setpriv.conf` | `run_as_via = "setpriv"` |
| `podman.conf` | Rootless Podman tasks, with one of the two above: `newuidmap` and a container's `/proc` need what these settings turn off |

The work dir must be under `ReadWritePaths` (the agent refuses to start otherwise). To keep an existing work dir, such as `~/horus-agent`, add it there with a drop-in. Without `run_as`, create `/srv/horus-agent` with `-g horus-agent -m 700`, skip the `horus-job` user and the drop-ins; tasks then use `/var/lib/horus-agent` as `HOME`.

### Keep it running without root

As a systemd user service (see `examples/horus-agent-user.service`):

```sh
cp examples/horus-agent-user.service ~/.config/systemd/user/horus-agent.service
systemctl --user enable --now horus-agent
loginctl enable-linger "$USER"   # keep it running after logout
```

Without systemd (for example on a login node), run it in `tmux` or with `nohup horus-agent run &`.

Jobs run detached, in their own session, with their output in log files. Stopping, restarting or upgrading the agent does not stop them; the orchestrator picks them up again once the agent is back.

Proxies: the agent honours `HTTPS_PROXY` and `NO_PROXY`.

### Logs

By default the agent logs each op it receives at info level: the command it runs, or the path it reads or writes, with the run it belongs to. It also logs exit codes, the pids of launched jobs, and when each job exits. The status checks it repeats every few seconds for running jobs (`poll`, `read_output`) appear only in debug logs.

### Debug logs

`horus-agent run --debug` (or `HORUS_AGENT_DEBUG=1`) logs everything the agent does:
- every TCP and TLS connection and HTTP request;
- each poll, with how long it waited and how many ops it got;
- each op with its arguments, its duration and its result;
- every command it runs, with a preview of the output;
- file transfers, job pids, cancels, and results delivered.

Environment variables appear by name only, and their values are hidden wherever a command or its output repeats them. Passwords in URLs, presigned URL signatures, bearer tokens and `token=`, `password=`, `secret=` or `api_key=` values are hidden too. Tokens are never logged. Commands and paths are logged as given, so they can name projects or samples: read a log before you share it. Under systemd, journald's `MaxRetentionSec` sets how long logs are kept.

### Upgrading from 0.1

- The agent no longer runs as root. Move it to its own user (above), or pass `--allow-root` to `run` for now.
- The broker URL must use `https://` (or `http://localhost`). Change `url` in `agent.json` if it does not.
- A broker behind a TLS-inspecting proxy keeps working with `SSL_CERT_FILE`; to pin that CA for the broker only, set `ca_bundle` in `agent.json`. A failed certificate check names `ca_bundle` in the log.
- Tasks no longer get the agent's whole environment. The first `run` logs the names they lose; add the ones they need (for example `MODULEPATH`, `LD_LIBRARY_PATH`, `CONDA_EXE`, `XDG_RUNTIME_DIR`) to `job_env`.
- `agent.json` must be mode 0600 (`chmod 600 ~/.config/horus-agent/agent.json`).
- Under the hardened system unit, the work dir must be under `ReadWritePaths`.
- A strict agent (the default) needs `[jobs] run_as` in its policy, so tasks cannot change the agent's own files. `sudo horus-agent policy init` writes a starting policy; `sudo horus-agent policy init --open` writes one for a machine that accepts any workflow.

## Policy and approved releases

The machine's administrator decides what the agent may do, in a root-owned policy file. The cloud cannot change it.

With no policy file the agent is **strict**: it runs only workflow releases approved on this machine, and nothing else. On a machine where any workflow may run, write `mode = "open"`. In strict mode tasks must run as their own user (`[jobs] run_as`); `allow_same_user = true` overrides that. `sudo horus-agent policy init [--open] [--run-as USER]` writes a starting file. The agent reads the policy when it starts: restart it after a change.

```toml
# /etc/horus-agent/policy.toml (owned by root, mode 0644)
schema = 1
mode = "strict"                 # strict | open
work_dir = "/srv/horus-agent"   # the agent's --work-dir must be this or under it
allowed_hosts = ["api.example.com", "bucket.s3.eu-north-1.amazonaws.com"]   # broker and storage bucket
uploads = false                 # only run metadata leaves the machine
logs = "off"                    # task output stays on the machine
downloads = true
max_put_bytes = 4194304
max_fetch_bytes = 53687091200
max_unpack_bytes = 53687091200   # what one unpack may extract
max_unpack_files = 1000000
max_concurrent_runs = 4
audit_log = "/var/log/horus-agent/ops.jsonl"   # default: <work_dir>/.horus-agent/ops.jsonl

[jobs]
run_as = "horus-job"            # see Run tasks as another user
run_as_via = "sudo"

[data]
read_roots = ["/data/sequencing"]   # extra dirs a path parameter may name
```

| Key | Default |
|---|---|
| `mode` | `strict` |
| `require_release` | `true` |
| `work_dir` | the registered work dir |
| `allowed_hosts` | the broker URL's host |
| `uploads` / `logs` | `false` / `off` |
| `downloads` | `true` |

The agent refuses to start if the policy file, `/etc/horus-agent/approved/` or a parent directory is not owned by root or can be written by group or others.

In both modes:

- every path an op names must sit in the work dir; in strict mode also in its own run's directory (the folder named after its run id, which must be a UUID), with symlinks resolved; the folders of two runs never overlap;
- downloads and uploads go over https to `allowed_hosts` only, with size caps and timeouts;
- every op decision is appended to the audit log (method, run, paths, allowed or refused; never data or environment values).

### Approve a release

```sh
sudo horus-agent approve <release-id>          # downloaded with the agent's token
sudo horus-agent approve ./release.zip         # a release archive exported from the UI
sudo horus-agent approve <release-id> --expect-hash <hash> --yes
horus-agent approvals                          # hash, name, version, when, by whom
sudo horus-agent revoke <hash>                 # refused within 10 s; running jobs killed within 20 s
horus-agent policy check                       # the effective policy, or what is wrong
```

`approve` reads the release on this machine and prints what it can run before asking for `yes`: each agent task's command, script hash, Slurm options, inputs (constant values and file hashes, run parameters) and secret names. The approval is stored under its content hash, so publishing the same content again needs no new approval, and any change to a command, script, constant file, Slurm option or secret name needs one. `approve` refuses a release whose commands put a placeholder where a command runs it as code: as the program or script, as the code of `sh -c`, `eval`, `python -c`, `-e` and the like, in a heredoc fed to a shell or an interpreter, in a pipeline into a shell, in arithmetic or evaluation (`$((`, `((`, `$[`, `[[ ]]`, `let`, `declare -i`, an array subscript, `printf -v`, `trap`, `source`, a here-string), or in the arguments of `ssh` and `xargs` (only a constant file the release ships may be a script). Placeholders in quoted text, heredocs for `cat` and arguments of ordinary tools are accepted, because every value is limited to letters, digits and `._,:=+@/-`; the approve screen lists the tasks that insert values into quoted text or a heredoc as `values inserted into an embedded script or quoted text`. A `<<-` heredoc is refused, and so are control or invisible formatting characters; every field it prints is escaped. It also refuses a placeholder in a variable assignment (`LD_PRELOAD=${x}`, `export`, `env NAME=${x}`), in a command that runs what it is given (`git -c`, `tar --to-command`, `rsync -e`, `find -exec`, `sed -e`, `awk -f`, `java -jar`, `jupyter --execute` and the like), after `--` or a redirection in the position of a program or script, in a script the template writes to a file and then runs, and any template that uses `xargs`, `parallel`, `eval`, `ssh`, `su`, `watch`, `$'...'`, a command named by a variable or a heredoc with command substitution. A program named with quotes or an escape, `alias`, `exec` holding a redirection open, a file copied or linked under a name the template then runs, `sed` with the `e` flag, inline `perl`/`ruby`/`python` that starts programs, and a program the agent has no entry for (not a known data tool or interpreter) with a placeholder straight after its name are refused as well. A template it cannot follow is refused, never accepted silently, and the approve screen lists every path or value chosen at run time. `approve --dry-run <folder>` checks every task of the workflows under a folder the same way and prints the counts and the refusals, without approving anything.

Residual risk: a value chosen at run time cannot break out of quotes or a heredoc, but an approved script that itself runs its arguments or a generated file can still run it. Files the cloud writes, fetches or unpacks are never executable, and an approved script that runs one with an interpreter runs what the cloud wrote. `approve` reads at most 512 MiB of archive, prints the warnings before the tasks, and `approve <release-id>` reads the agent's config from `HORUS_AGENT_CONFIG`, your own, or `/var/lib/horus-agent/.config/horus-agent/agent.json`.

### What a strict agent runs

- Tasks of approved releases with the `shell` executor and a `command` or `python_script` runtime, on `kind: agent` or `kind: slurm` with `inner: {kind: agent}`.
- The agent renders each task's command itself from the approved template. The orchestrator only says which approved task runs and binds its placeholders: a path in the run's directory, made of letters, digits and `._+,=@:/-[]` only, or a value (a run parameter, or a value from an upstream task), which the agent renders as one quoted word. Values must fit their input's kind: a number, `true`/`false`, one of a choice's approved options, or text of letters, digits and `._,:=+@/-` that does not start with `-`. A boolean may also be `1`, `0`, `on`, `off`, or the values its `on`/`off` mapping names.
- Constant inputs and scripts are copied into the agent's own store (`<work_dir>/.horus-agent/const/<digest>/`) as they are hashed against the approval, once per content, and the command names those copies, which no op can reach. Constant folders may hold only files and folders. A task runs in its own working directory inside its run's folder, as the runtime runs it, so relative outputs land where the runtime collects them; that directory must be one the agent or its tasks made, reached through no link below the work dir. Files placed there cannot replace what runs: scripts and constants run from the agent's copies, a shipped file or folder is staged only at its own declared path with its own content (any other content at that name is refused, whichever op brings it), and a `python_script` runs with `python -I`. `python -m` and `python -c` import from the working directory on Python before 3.11 (every job has `PYTHONSAFEPATH=1`, which Python 3.11 and newer honour), so the agent keeps code out of runs instead: in strict mode no op may write a hidden name (other than the runtime's own `.horus`, `.horus_job`, `.horus_tasks` (task working dirs), `.horus_in` (inputs copied from another machine) and the agent's metadata files), a tool config name (`Makefile`, `nextflow.config`, `package.json`, `sitecustomize.py`, `conftest.py` and similar) or a file an interpreter or the loader picks up on its own (`*.py`, `*.pyc`, `*.pth`, `*.so`, `*.dll`, `*.dylib`, `*.jar`, `*.class`, `*.lua`, `*.rb`, `*.pl`, `*.pm`, `*.js`, `*.mjs`, `*.cjs`, `*.node`, `*.R`, `*.Rprofile`, a folder named `__pycache__`, `node_modules` or `site-packages`) anywhere in a run. The one exception is a script or constant the release ships: it stages when its content matches the approval. `put_file`, `fetch`, `move`, `mkdir` and `unpack` refuse the rest naming the file; a workflow that stages data under such a name needs `allow_code_suffixes = [".js"]` (default empty) in `policy.toml`, set by the machine's admin. Beyond those names, ops stage files only under names the approved release declares: the first folder and the name of each input, output and script path, and each task id, at the top of the run's folder and of a task's working directory (`approve` prints the list; deeper folders follow the names above, and also take no script or build file (`*.sh`, `*.php`, `*.jl`, `*.nf`, `Rakefile`, `justfile`, `Taskfile.yml` and similar) the release does not declare). A task does not start while its working directory (at any depth) or a folder above it up to the run's holds such a file an op wrote. With `allow_code_suffixes` set and a job Python older than 3.11, no task starts while its working directory holds code (the command is not parsed for Python: a heredoc, `bash -c`, a shebang or a wrapper would each hide it), and `approve` refuses a release whose commands name `python` when `python3` here is older than 3.11. Everything else, and every Python 3.11 or newer, runs as before.
- A script bound by a placeholder (`bash ${s}`) runs from the agent's verified copy in its own store, not from the task working directory. Scripts that locate sibling files through their own path (`$(dirname "$0")`) should use paths relative to the task working directory instead.
- Each job gets the task user's `HOME` (or `[jobs] home`; a fresh one in its job dir without `run_as`), `R_PROFILE_USER` and `R_ENVIRON_USER` set to `/dev/null`, `PYTHONSAFEPATH=1` (Python 3.11 and newer), and none of `PYTHONPATH`, `NODE_PATH`, `NODE_OPTIONS`, `PERL5LIB`, `PERL5OPT`, `RUBYOPT`, `RUBYLIB`, `JAVA_TOOL_OPTIONS`, `_JAVA_OPTIONS`, `BASH_ENV` or `ENV`; a task cannot set `LD_*` or any of these names. Files an op writes, a fetch downloads or an archive unpacks have no execute bit.
- Secrets reach the task through its shell's stdin, never a file or its command line, and only under the names the release declares.
- For Slurm the agent writes the batch script from the approved Slurm options and runs `sbatch`, `squeue`, `sacct` and `scancel` itself.
- File plumbing (hashing, packing and unpacking folders, moves, sizes) has native ops in the agent (`digest`, `pack`, `unpack`, `move`, `stat`) instead of shell commands; `AgentTarget` implements the runtime's file hooks with them: `path_digest`, `pack_folder`, `unpack_folder`, `move_file` and `file_size`. Archives are unpacked without absolute paths, `..`, links out or device files.
- Job pids and Slurm job ids come from the agent's own records, never from files in the run's directory, and each job gets a job dir the agent creates.
- With `uploads = false`, only metadata the agent or the orchestrator wrote (pid and exit code of a job, the runtime's `.horus/*.json`) can be read back; no op may write data under those names. `digest` is answered only for files this run staged or its tasks produced (and for paths that do not exist), so it cannot be used to test a guess against other files; it still tells whether a file the run holds equals a given content, as the runtime needs for incremental runs. With `logs = "off"`, job logs stay on the machine whatever `uploads` says. A strict agent has no spill folder; an open agent hands back only the spill files it wrote itself.
- The agent's state (`<work_dir>/.horus-agent`: run records, audit log) is its own: mode 0711, run records 0700, the verified-copy store 0750 in the work dir's group, so task users can read the copies but cannot change or rename any of it. A job that was cancelled, killed or lost stops counting against `max_concurrent_runs` and its job dir can be removed.
- After `revoke`, nothing new of the release starts, and within about 20 s the agent kills the running jobs (and cancels the Slurm jobs) of runs bound to it. Those runs can still be polled and cleaned up.
- No raw commands: `exec` and `launch` are refused, and file reads and writes never follow a symlink in the file's own name. A refused op fails the task with `PolicyRefusedError`, an `OperationRefusedError` of the runtime. Shared Slurm allocations, containers and Python-function executors are not accepted in approved releases.
- A strict agent runs commands unmodified, so anything that rewrites a command, such as the resource monitor's wrapper, does not work on it: strict agents provide no resource charts. The older `resource_usage` key is still accepted and ignored.

The orchestrator needs horus-agent 0.2 or newer to talk to a strict agent, and a horus-runtime that calls the target's native file hooks instead of shell commands for staging and hashing.

### Resource profiling

Open mode accepts any command, so the resource monitor's wrapper works there and the run's CPU and RAM charts are filled: set `mode = "open"` in `policy.toml`. In open mode the agent reads back the monitor's files (`resource-usage.csv`, `.horus_resource.txt`, `.horus_gpu.csv`, `.horus_host.txt`) from a task's own run folder even with `uploads = false`, as plain files of at most 4 MiB, never through a link. These are resource samples, not task output. The trade-off is that an open agent accepts any workflow the platform sends.

## Use it in a workflow

```yaml
target:
  kind: agent
  agent: lab-server          # the agent's name
```

Slurm on the agent's machine:

```yaml
target:
  kind: slurm
  inner:
    kind: agent
    agent: hpc-login
```

| Field | Default | Meaning |
|---|---|---|
| `agent` | required | Agent name |
| `working_directory` | the agent's `--work-dir` | Usually unset. Absolute: used instead of the agent's directory. Relative: taken under it |
| `offline_timeout` | `900` | Seconds without a poll before the agent's tasks count as lost |

## Orchestrator configuration

The broker is set on the orchestrator, not in workflows:

| Variable | Meaning |
|---|---|
| `HORUS_AGENT_BROKER_URL` | Broker base URL |
| `HORUS_AGENT_BROKER_TOKEN` | Token for the broker |
| `HORUS_AGENT_BROKER_TOKEN_CONTEXT_KEY` | Instead of a fixed token: the `HorusContext.data` key holding a per-run token |

The broker HTTP API is described in `src/horus_agent/protocol.py`. Temple Compute OS implements it.

## Limits

- Files over 4 MiB, in either direction, go through presigned object-storage URLs that the broker issues.
- Output from `run_command(detach=False)` is buffered and capped at 4 MiB. Long-running commands go through `launch`, the default for this target.
- The `python_function_external` executor is refused: it would load bytes written on the agent's machine as code in the orchestrator.
- A strict agent runs only approved releases (see above).
- Platforms: Linux is supported and tested. macOS is best effort and untested; known limits are no `setpriv` (use `run_as_via = "sudo"`), no `/proc` (the pid-reuse check is skipped), and group inheritance of the work dir that follows BSD rules.
- Without `run_as`, task commands run as the agent's Unix user and can read its config file. Set `run_as` on any machine others use.

## Development

```sh
uv sync --group dev
uv run make lint
uv run make test
```

`tests/integration/test_slurm.py` runs Slurm through an agent against a fake Slurm CLI (`tests/fake_slurm`) and is part of `make test`. To check it against a real cluster, start horus-slurm's docker cluster and run the opt-in test, which installs the agent in the login container:

```sh
# from a horus-slurm checkout
ITEST_DIR=/tmp/horus-agent-slurm-itest-$(id -u) \
ITEST_PROJECT=horus-agent-slurm-itest tests/integration/cluster/up.sh
# from this repo
HORUS_AGENT_SLURM_ITEST=1 uv run pytest --no-cov tests/integration/test_slurm_cluster.py
```

## Releasing

Releases use calendar versions, like tc-os: the first release of a UTC day is
tagged `vYYYY.M.D`, later ones that day `vYYYY.M.D.1`, `.2`, ... (no zero
padding). The package version is the tag without the `v`, e.g. `2026.12.4` or
`2026.12.4.1`. Merging to `main` does not release.

```bash
make release ARGS=--dry-run   # print the next tag
make release                  # signed tag on origin/main, push, GitHub release
```

Publishing the GitHub release builds the package, attaches it and a hash-locked `requirements.txt` to the release, and uploads it to PyPI. The
workflow rejects tags that are not `vYYYY.M.D[.N]`.
