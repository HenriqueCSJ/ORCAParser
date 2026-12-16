"""Discover saved fields through Parser and manage optional ORCA utilities.

Workbench requests a specific source by job and reader. The built-in
reader handles supported files directly. External utilities operate only
on isolated copies. All routes use Parser normalization and the same
field engine. No electronic-structure calculation is launched.
"""
from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass, field
import json
import os
from pathlib import Path
from glob import escape
import re
import shutil
import signal
import subprocess
import tempfile
import threading
import time
from uuid import uuid4

from orca_parser import open_reader
from orca_parser.binary import __version__ as reader_version, ChangedInput
from orca_parser.native_wavefunction import parse_density_list, read_native_wavefunction
from orca_parser.modules.geometry import MetadataModule


def _signature(path):
    stat = path.stat()
    return (str(path.resolve()), stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns)


def _inventory(path):
    """Source membership matters too: added/removed sidecars invalidate a stage."""
    paths = [path, path.with_suffix(".gbw"), path.with_suffix(".densities"), path.with_suffix(".densitiesinfo"),
             *sorted(path.parent.glob(escape(path.stem) + "*.natorbs"))]
    return tuple(_signature(item) for item in paths if item.is_file())


def _job_version(job):
    data = getattr(getattr(job, "result", None), "data", {}) or {}
    version = (data.get("metadata") or {}).get("orca_version")
    if not version:
        # Output interpretation stays with the existing Parser metadata owner.
        with Path(job.path).open(encoding="utf-8", errors="replace") as stream:
            header = []
            for _, line in zip(range(5000), stream):
                header.append(line)
        version = MetadataModule({}).parse(header).get("orca_version")
    return version if isinstance(version, str) and re.fullmatch(r"\d+\.\d+\.\d+", version) else None


def _density_companion(name):
    if not name:
        return None
    if name == "scfr" or name.endswith(".scfr"):
        return name[:-1] + "p"
    if name.endswith(".r"):
        return name[:-1] + "p"
    return None


def _windows_to_wsl(path):
    text = str(path.resolve())
    if not re.match(r"^[A-Za-z]:\\", text):
        raise ValueError("WSL extraction currently requires a local Windows drive path.")
    return "/mnt/" + text[0].lower() + text[2:].replace("\\", "/")


@dataclass
class NativeTool:
    """Session identity for the built-in binary reader or one local or WSL installation."""
    id: str
    directory: str
    distro: str | None = None

    def public(self):
        """Return the reader ID, label, transport and version or installation hint."""
        if self.id == "binary":
            return {"id": self.id, "label": "ORCA Parser binary reader", "version": reader_version,
                    "transport": "internal"}
        hint = re.search(r"orca[_-]?(\d)[._]?(\d)[._]?(\d)(?:$|[_-])", self.directory, re.I)
        return {"id": self.id, "label": self.directory + (f" · {self.distro}" if self.distro else ""),
                "transport": "wsl" if self.distro else "local", "version": ".".join(hint.groups()) if hint else None,
                "version_status": "directory_hint; compatibility is checked on extraction"}

    def command(self, *args, cwd=None):
        """Build an argument list for a local process or a command in the selected WSL distro."""
        if self.distro:
            return ["wsl.exe", "-d", self.distro, *( ["--cd", str(cwd)] if cwd else []), "--exec", *map(str, args)]
        return list(map(str, args))

    def executable(self, name):
        """Resolve an external orca_plot or orca_2json path and reject other utility names."""
        if name not in {"orca_plot", "orca_2json"}:
            raise ValueError("Only the ORCA plotting and export utilities are permitted.")
        return self.directory.rstrip("/\\") + ("/" if self.distro else os.sep) + name + (".exe" if os.name == "nt" and not self.distro else "")


@dataclass
class NativeStage:
    """Bind discovered source IDs to a reader, input inventory and optional isolated copies."""
    tool: NativeTool
    path: str
    source: Path
    signatures: dict = field(default_factory=dict)
    copied: set = field(default_factory=set)
    choices: dict = field(default_factory=dict)
    inventory: tuple = ()
    generation: str = field(default_factory=lambda: uuid4().hex)
    diagnostics: list = field(default_factory=list)


_BINARY = NativeTool("binary", "")


class NativeWavefunctions:
    """Manage saved sources and one shared Parser binary reader per Workbench session.

    By default SQLite summaries live in the user's ORCAWorkbench cache.
    ``index_path`` can select a different local database. Selection IDs are
    session-local and depend on the job, reader and source files. Call
    ``close()`` at shutdown to release sessions and external staging areas.
    """
    def __init__(self, *, index_path=None):
        if index_path is None:
            cache = Path(os.environ.get("LOCALAPPDATA") or os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache")
            index_path = cache / "ORCAWorkbench" / "binary.sqlite"
        self.reader = open_reader("binary", index_path=index_path)
        self._binary_stages = OrderedDict()
        self.tools = OrderedDict()
        self.stages = OrderedDict()
        self._lock = threading.RLock()
        self._temporary = tempfile.TemporaryDirectory(prefix="orca-workbench-native-")
        self._exports = OrderedDict()
        self._discovered = False

    @staticmethod
    def _quick(command, *, data=None, timeout=30, cwd=None):
        return subprocess.run(command, input=data, capture_output=True, text=True, encoding="utf-8", errors="replace",
                              timeout=timeout, cwd=cwd, creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0)

    def register(self, directory, distro=None):
        """Register an optional local or WSL ORCA installation and return its descriptor.

        Both orca_plot and orca_2json must be present. WSL requires a distribution
        name and an absolute Linux directory. Invalid choices raise ValueError.
        """
        with self._lock:
            return self._register(directory, distro)

    def _register(self, directory, distro=None):
        if not directory or any(character in directory for character in "\r\n\0"):
            raise ValueError("Select the directory containing orca_2json and orca_plot.")
        if distro and (os.name != "nt" or any(character in distro for character in "\r\n\0")):
            raise ValueError("A WSL distribution must be an explicit installed Windows distribution.")
        if not distro:
            directory = str(Path(directory).expanduser().resolve())
        elif not directory.startswith("/"):
            raise ValueError("A WSL ORCA directory must be an absolute Linux path.")
        for tool in self.tools.values():
            if (tool.directory, tool.distro) == (directory, distro):
                return tool.public()
        tool = NativeTool(uuid4().hex, directory, distro)
        for name in ("orca_2json", "orca_plot"):
            if distro:
                result = self._quick(tool.command("/usr/bin/test", "-x", tool.executable(name)))
                exists = result.returncode == 0
            else:
                exists = Path(tool.executable(name)).is_file()
            if not exists:
                raise ValueError(f"{name} was not found in the selected ORCA installation.")
        self.tools[tool.id] = tool
        return tool.public()

    def discover(self):
        """Probe optional local and WSL installations once and return all available readers."""
        with self._lock:
            if self._discovered:
                return self.public_tools()
            self._discovered = True
            directories = [os.environ.get("ORCA_DIR"), os.environ.get("ORCA_PATH")]
            located = shutil.which("orca_2json")
            if located:
                directories.append(str(Path(located).parent))
            for directory in filter(None, directories):
                try:
                    self.register(directory)
                except (ValueError, OSError, subprocess.SubprocessError):
                    pass
            if os.name == "nt" and shutil.which("wsl.exe"):
                try:
                    raw = subprocess.run(["wsl.exe", "--list", "--quiet"], capture_output=True, timeout=20,
                                         creationflags=subprocess.CREATE_NO_WINDOW).stdout
                    distros = raw.decode("utf-16-le" if b"\0" in raw else "utf-8", errors="replace").splitlines()
                    # Fixed script enumerates only conventional ORCA install
                    # directories. No source paths or user text enter a shell.
                    script = 'for d in "$HOME"/bin/orca* "$HOME"/orca* /opt/orca*; do if [ -x "$d/orca_2json" ] && [ -x "$d/orca_plot" ]; then printf "%s\\n" "$d"; fi; done'
                    for distro in filter(None, (item.strip() for item in distros[:8])):
                        result = self._quick(["wsl.exe", "-d", distro, "--exec", "/bin/sh", "-c", script])
                        for directory in result.stdout.splitlines()[:16]:
                            self.register(directory, distro)
                except (OSError, ValueError, subprocess.SubprocessError):
                    pass
            return self.public_tools()

    def public_tools(self):
        """List the built-in binary reader and registered tools without probing installations."""
        return {"tools": [_BINARY.public(), *(tool.public() for tool in self.tools.values())], "diagnostics": []}

    def _utility(self, stage, name, args, *, input_text=None, cancel=None, progress=None):
        token = ".workbench-pid-" + uuid4().hex
        executable = stage.tool.executable(name)
        if stage.tool.distro:
            # A fresh Linux session owns timeout, utility and all descendants.
            # Record PID/start-time together so cancellation cannot hit a reused
            # PID or merely terminate the Windows WSL client.
            wrapper = 'birth=$(awk \'{print $22}\' /proc/$$/stat); printf "%s %s\\n" "$$" "$birth" > "$1"; shift; exec "$@"'
            command = stage.tool.command("/usr/bin/setsid", "--fork", "--wait", "/bin/sh", "-c", wrapper,
                "orca-workbench", token, "/usr/bin/timeout", "--signal=TERM", "--kill-after=5", "300", executable, *args, cwd=stage.path)
            cwd = None
        else:
            command, cwd = [executable, *args], stage.path
        log_path = Path(self._temporary.name) / (uuid4().hex + ".log")
        started = time.monotonic()
        process = None
        try:
            if cancel and cancel():
                raise ValueError("Native extraction cancelled.")
            with log_path.open("wb") as log:
                process = subprocess.Popen(command, cwd=cwd, stdin=subprocess.PIPE, stdout=log, stderr=subprocess.STDOUT,
                    creationflags=(subprocess.CREATE_NO_WINDOW | subprocess.CREATE_NEW_PROCESS_GROUP) if os.name == "nt" else 0,
                    start_new_session=os.name != "nt")
                try:
                    process.stdin.write((input_text or "").encode("utf-8"))
                    process.stdin.close()
                except BrokenPipeError:
                    pass  # Read the real utility error from its retained log.
                while process.poll() is None:
                    cancelled = bool(cancel and cancel())
                    if cancelled or time.monotonic() - started > 310:
                        raise ValueError("Native extraction cancelled." if cancelled else "Native extraction exceeded its time limit.")
                    if log_path.stat().st_size > 16 * 1024 * 1024:
                        raise ValueError("ORCA utility output exceeded the bounded extraction log size.")
                    time.sleep(.1)
            text = log_path.read_text(encoding="utf-8", errors="replace")
        finally:
            if process is not None and process.poll() is None:
                self._stop_utility(stage, process, token)
            log_path.unlink(missing_ok=True)
        if process.returncode or re.search(r"GBWFile is either corrupt|different ORCA version|Error\s*\(|Error:", text, re.I):
            raise ValueError("ORCA postprocessing rejected this source. Use the matching ORCA version. " + text[-1400:])
        return text

    def _stop_utility(self, stage, process, token):
        """Stop only the process tree owned by this staged extraction."""
        try:
            if stage.tool.distro:
                # All script text is fixed. Paths/token arrive as separate args.
                script = ('for attempt in 1 2 3 4 5 6 7 8 9 10; do [ -r "$1" ] && break; sleep 0.1; done; '
                          'read pid birth < "$1" || exit 0; case "$pid:$birth" in *[!0-9:]*|:*) exit 2;; esac; '
                          'current=$(awk \'{print $22}\' "/proc/$pid/stat" 2>/dev/null) || exit 0; '
                          '[ "$current" = "$birth" ] || exit 0; '
                          '[ "$(readlink -f "/proc/$pid/cwd")" = "$2" ] || exit 2; '
                          '/bin/kill -KILL -- "-$pid"')
                self._quick(stage.tool.command("/bin/sh", "-c", script, "orca-workbench-stop", token, stage.path, cwd=stage.path), timeout=10)
            elif os.name == "nt":
                self._quick(["taskkill.exe", "/PID", str(process.pid), "/T", "/F"], timeout=10)
            else:
                try:
                    os.killpg(process.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
        finally:
            if process.poll() is None:
                process.kill()
            process.wait(timeout=10)

    def _copy(self, stage, source):
        signature = _signature(source)
        if source.name in stage.copied:
            if stage.signatures[source.name] != signature:
                raise ValueError("A saved source changed after discovery. Refresh the source list before generation.")
            return
        if stage.tool.distro:
            result = self._quick(stage.tool.command("/bin/cp", "--", _windows_to_wsl(source), stage.path + "/" + source.name), timeout=180)
            if result.returncode:
                raise ValueError("Could not stage the saved ORCA source: " + result.stderr[-800:])
        else:
            shutil.copyfile(source, Path(stage.path) / source.name)
        if signature != _signature(source):
            raise ValueError("The saved source changed during copying; extraction was stopped.")
        stage.copied.add(source.name); stage.signatures[source.name] = signature

    def _new_stage(self, path, tool):
        if tool.distro:
            result = self._quick(tool.command("/usr/bin/mktemp", "-d", "/tmp/orca-workbench-XXXXXXXX"))
            stage_path = result.stdout.strip()
            if result.returncode or not re.fullmatch(r"/tmp/orca-workbench-[A-Za-z0-9]+", stage_path):
                raise ValueError("Could not create an isolated native extraction directory.")
        else:
            stage_path = tempfile.mkdtemp(prefix="source-", dir=self._temporary.name)
        return NativeStage(tool, stage_path, path)

    @staticmethod
    def _density_choices(stage, gbw, density_records):
        for record in density_records:
            if record.get("kind") not in {"electron-density", "spin-density"} or record.get("basis") == "mo" or record.get("status") == "unsupported":
                continue
            source_id = uuid4().hex
            stage.choices[source_id] = {"mo_block_id": source_id, "native_source_id": source_id, "source_route": "saved",
                "orbital_file": gbw.name, "density_name": record["name"], "source_line": None,
                "reference_type": record.get("method_token") or "SAVED", "spin_layout": "saved_density", "channels": [],
                "status": "ready_for_validation", "available_kinds": [record["kind"]], "diagnostics": [],
                "density_context": {**{k:v for k,v in record.items() if k not in {"matrix"}}, "label": record.get("label", record["name"]), "states": []}}

    def _binary_sources(self, job):
        path = Path(job.path).resolve()
        inventory = self.reader.wavefunction_inventory(path)
        previous = self._binary_stages.get(job.id)
        if previous and previous.inventory == inventory:
            self._binary_stages.move_to_end(job.id)
            return previous
        listing = self.reader.wavefunction_sources(path)
        if self.reader.wavefunction_inventory(path) != inventory:
            raise ChangedInput("The saved sources changed during discovery. Refresh the source list.")
        stage = NativeStage(_BINARY, "", path, inventory=inventory)
        stage.diagnostics = listing["diagnostics"]
        for orbital in listing["orbitals"]:
            self._orbital_choice(stage, orbital["source"], (orbital["nAO"], orbital["channels"]), natural=False)
        self._density_choices(stage, path.with_suffix(".gbw"), listing["densities"])
        self._binary_stages[job.id] = stage
        self._binary_stages.move_to_end(job.id)
        if len(self._binary_stages) > 4:
            self._binary_stages.popitem(last=False)
        return stage

    def list_sources(self, job, toolchain_id=None):
        """List exact saved orbital and density choices for a parsed job.

        Omit ``toolchain_id`` to try the Parser binary reader first. If the
        source is unsupported or missing, or discovery reports diagnostics
        without usable densities, automatic selection may try the utility
        bridge. Pass ``"binary"`` to require direct access or a registered ID
        to require that ORCA installation. The result includes ``sources``,
        ``diagnostics`` and the selected reader ID when available.

        A changed inventory invalidates the old choices. An ambiguous external
        installation selection raises ValueError.
        """
        with self._lock:
            diagnostic = None
            binary = None
            if not toolchain_id or toolchain_id == "binary":
                try:
                    binary = self._binary_sources(job)
                except (ValueError, FileNotFoundError) as exc:
                    if toolchain_id:
                        raise
                    diagnostic = str(exc)
                if binary is not None:
                    has_density = any(c["density_name"] for c in binary.choices.values())
                    if toolchain_id or has_density or not binary.diagnostics:
                        return self._binary_listing(job, binary)
                    diagnostic = binary.diagnostics[0]
            self.discover()
            if not self.tools:
                if binary is not None:
                    return self._binary_listing(job, binary)
                return {"job_id": job.id, "sources": [], "diagnostics": [diagnostic or "Choose a saved source."]}
            version = _job_version(job)
            if toolchain_id:
                tool = self.tools.get(toolchain_id)
            else:
                matches = [candidate for candidate in self.tools.values() if candidate.public()["version"] == version] if version else []
                tool = matches[0] if matches else next(iter(self.tools.values())) if len(self.tools) == 1 else None
                if tool is None:
                    raise ValueError("Select the ORCA installation matching this output" + (f" ({version})" if version else "") + ". No unambiguous matching installation was found.")
            if tool is None:
                raise ValueError("The selected ORCA installation is no longer registered.")
            path = Path(job.path).resolve()
            key = (job.id, tool.id)
            stage = self.stages.get(key)
            current_inventory = _inventory(path)
            if stage and stage.inventory == current_inventory:
                return {"job_id": job.id, "toolchain_id": tool.id, "sources": list(stage.choices.values()),
                    "diagnostics": [f"Binary reader: {diagnostic}"] if diagnostic else []}
            if stage:
                self._discard_stage(key)
            gbw = path.with_suffix(".gbw")
            if not gbw.is_file():
                raise ValueError(f"No saved {gbw.name} was found beside this output. Keep the matching GBW and density files with the output.")
            if len(self.stages) >= 4:
                raise ValueError("Four native source sets are retained in this session. Restart the Workbench to release them before loading another.")
            stage = self._new_stage(path, tool)
            stage.inventory = current_inventory
            try:
                for source in [gbw, *(item for item in (path.with_suffix('.densities'), path.with_suffix('.densitiesinfo')) if item.is_file())]:
                    self._copy(stage, source)
                transcript = self._utility(stage, "orca_plot", [gbw.name, "-i", "-m", "4000"], input_text="9\n12\n")
                counts = self._orbital_counts(transcript)
                density_records = parse_density_list(transcript)
                self._orbital_choice(stage, gbw.name, counts, natural=False)
                self._density_choices(stage, gbw, density_records)
                natural_sources = sorted(path.parent.glob(escape(path.stem) + "*.natorbs"))
                if len(natural_sources) > 32:
                    raise ValueError("More than 32 natural-orbital files accompany this output; select a bounded source set before native discovery.")
                for source in natural_sources:
                    self._copy(stage, source)
                    transcript = self._utility(stage, "orca_plot", [source.name, "-i", "-m", "4000"], input_text="12\n")
                    self._orbital_choice(stage, source.name, self._orbital_counts(transcript), natural=True)
                if _inventory(path) != current_inventory:
                    raise ValueError("Saved source membership or contents changed during discovery. Refresh the source list.")
                self.stages[key] = stage
            except Exception:
                self._remove_stage(stage)
                raise
            return {"job_id": job.id, "toolchain_id": tool.id, "sources": list(stage.choices.values()),
                    "diagnostics": [f"Binary reader: {diagnostic}"] if diagnostic else []}

    @staticmethod
    def _binary_listing(job, stage):
        return {"job_id": job.id, "toolchain_id": "binary", "sources": list(stage.choices.values()),
                "diagnostics": stage.diagnostics}

    @staticmethod
    def _orbital_counts(transcript):
        orbitals = re.search(r"Number of available orbitals\s*:\s*(\d+)", transcript)
        operators = re.search(r"Number of operators\s*:\s*(\d+)", transcript)
        if not orbitals or not operators or not 0 < int(orbitals[1]) <= 4096 or int(operators[1]) not in (1,2):
            raise ValueError("The native orbital source did not identify supported real spatial channels.")
        return int(orbitals[1]), int(operators[1])

    @staticmethod
    def _orbital_choice(stage, filename, counts, natural):
        n, operators = counts
        source_id = uuid4().hex
        stage.choices[source_id] = {"mo_block_id": source_id, "native_source_id": source_id, "source_route": "saved",
            "orbital_file": filename, "density_name": None, "source_line": None, "reference_type": "SAVED",
            "spin_layout": "saved_orbitals", "status": "ready_for_validation", "available_kinds": ["orbital", "electron-density"] if natural else ["orbital"],
            "diagnostics": [], "density_context": {"method": "Saved natural orbitals" if natural else "Saved orbitals", "scope": "saved_orbitals", "label": filename, "states": []},
            "channels": [{"id": f"native-mo-block-1-channel-{i+1}", "spin": ("alpha" if i==0 else "beta") if operators==2 else "restricted",
                           "mo_indices": list(range(n)), "occupations": [None]*n, "status": "complete"} for i in range(operators)]}

    def source(self, job_id, source_id, toolchain_id):
        """Return the stage and selected record after checking the current inventory.

        A stale or unavailable source ID raises ValueError. Repeat discovery
        before using a replacement file or a previously evicted source.
        """
        with self._lock:
            return self._source(job_id, source_id, toolchain_id)

    def _source(self, job_id, source_id, toolchain_id):
        stage = self._binary_stages.get(job_id) if toolchain_id == "binary" else self.stages.get((job_id, toolchain_id))
        if not stage or source_id not in stage.choices:
            raise ValueError("Refresh saved wavefunction sources and select an exact available source.")
        current = self.reader.wavefunction_inventory(stage.source) if toolchain_id == "binary" else _inventory(stage.source)
        if current != stage.inventory:
            raise ValueError("The saved source changed after discovery; refresh its source list before reusing prepared fields.")
        return stage, stage.choices[source_id]

    def load_data(self, job_id, source_id, toolchain_id, *, progress=None, cancel=None):
        """Load the selected record into Parser's field contract using the chosen reader.

        Pass the job, source and toolchain IDs from discovery. A spin record
        also requests its exact electron companion when present. The binary
        route reads directly. The external route caches isolated MessagePack
        exports. ``progress(fraction, message)`` reports extraction progress
        and ``cancel()`` requests cancellation. Selection and inventory errors
        propagate without switching readers.
        """
        with self._lock:
            stage, choice = self.source(job_id, source_id, toolchain_id)
            if cancel and cancel():
                raise ValueError("Native extraction cancelled.")
            filename = choice["orbital_file"]
            selected = choice["density_name"]
            names = [selected] if selected else []
            companion = _density_companion(selected)
            available = {item["density_name"] for item in stage.choices.values()}
            if companion is not None and companion in available:
                names.append(companion)
            if toolchain_id == "binary":
                if progress:
                    progress(.05, "Reading saved orbitals and density matrices directly from binary files.")
                data = self.reader.wavefunction(stage.source.parent / filename, density_names=names)
                self.source(job_id, source_id, toolchain_id)
                if cancel and cancel():
                    raise ValueError("Binary read cancelled.")
                return data
            if progress:
                progress(.05, "Extracting the selected saved orbitals and density parameters with ORCA.")
            cache_key = (stage.generation, filename, tuple(names))
            exported = self._exports.get(cache_key)
            if not exported or not exported.is_file():
                # A spin export already contains its exact electron companion.
                # Reuse only this generation and identical saved orbital file;
                # no alias entry is created that could outlive an evicted path.
                required = set(names)
                for prior_key, prior_path in list(self._exports.items()):
                    generation, prior_filename, prior_names = prior_key
                    if generation == stage.generation and prior_filename == filename and required.issubset(prior_names) and prior_path.is_file():
                        exported = prior_path
                        self._exports.move_to_end(prior_key)
                        break
            if not exported or not exported.is_file():
                config = {"MOCoefficients": True, "Basisset": True, "JSONFormats": ["msgpack"]}
                if names:
                    config["Densities"] = names
                stem = str(Path(filename).with_suffix(""))
                conf_name = stem + ".json.conf"
                if stage.tool.distro:
                    result = self._quick(stage.tool.command("/usr/bin/tee", conf_name, cwd=stage.path), data=json.dumps(config))
                    if result.returncode:
                        raise ValueError("Could not write the isolated native extraction settings.")
                else:
                    (Path(stage.path)/conf_name).write_text(json.dumps(config), encoding="utf-8")
                self._utility(stage, "orca_2json", [filename, "-msgpack"], cancel=cancel)
                exported = Path(self._temporary.name) / (uuid4().hex + ".msgpack")
                if stage.tool.distro:
                    size = self._quick(stage.tool.command("/usr/bin/stat", "-c", "%s", stem+".msgpack", cwd=stage.path))
                    if not size.stdout.strip().isdigit() or int(size.stdout.strip()) > 768 * 1024**2:
                        raise ValueError("Native parameter export exceeded the 768 MiB limit.")
                    with exported.open("wb") as output:
                        result = subprocess.run(stage.tool.command("/bin/cat", stem+".msgpack", cwd=stage.path), stdout=output,
                            stderr=subprocess.PIPE, timeout=90, creationflags=subprocess.CREATE_NO_WINDOW)
                    if result.returncode:
                        raise ValueError("Could not retrieve the native parameter export.")
                else:
                    source = Path(stage.path)/(stem+".msgpack")
                    if source.stat().st_size > 768*1024**2:
                        raise ValueError("Native parameter export exceeded the 768 MiB limit.")
                    shutil.copyfile(source, exported)
                while len(self._exports) >= 6:
                    _, old = self._exports.popitem(last=False); old.unlink(missing_ok=True)
                self._exports[cache_key] = exported
            if progress:
                progress(.6, "Reading full-precision native basis, orbitals and the selected density matrix.")
            try:
                data = read_native_wavefunction(exported, source_name=filename, density_names=names or None)
                native = data["wavefunction_sources"]["sources"][0]["native_wavefunction"]
                if selected and selected not in native["densities"]:
                    reasons = "; ".join(item["reason"] for item in native["density_diagnostics"] if item.get("name") == selected)
                    raise ValueError(f"The exact selected density {selected} was not extracted as a supported AO matrix. {reasons}")
            except Exception:
                for prior_key in list(self._exports):
                    if self._exports[prior_key] == exported:
                        self._exports.pop(prior_key)
                exported.unlink(missing_ok=True)
                raise
            native["selected_density_name"] = selected
            native["source_label"] = choice["density_context"]["label"]
            data["wavefunction_sources"]["sources"][0]["native_export"] = {"utility": "orca_2json", "toolchain": stage.tool.public(),
                "orbital_file": str(stage.source.parent/filename), "density_name": selected, "calculation_restarted": False}
            if cancel and cancel():
                raise ValueError("Native extraction cancelled.")
            if _inventory(stage.source) != stage.inventory:
                raise ValueError("The saved source changed during extraction; refresh its source list.")
            return data

    def _discard_stage(self, key):
        stage = self.stages[key]
        self._remove_stage(stage)
        self.stages.pop(key)
        for cache_key in list(self._exports):
            if cache_key[0] == stage.generation:
                self._exports.pop(cache_key).unlink(missing_ok=True)

    def _remove_stage(self, stage):
        if stage.tool.distro:
            if not re.fullmatch(r"/tmp/orca-workbench-[A-Za-z0-9]+", stage.path):
                raise ValueError("Refusing to remove an unrecognized native staging path.")
            result = self._quick(stage.tool.command("/bin/rm", "-rf", "--", stage.path), timeout=60)
            if result.returncode:
                raise ValueError("Could not remove the isolated native staging directory.")
        else:
            path = Path(stage.path).resolve()
            if Path(self._temporary.name).resolve() not in path.parents:
                raise ValueError("Refusing to remove a native stage outside its temporary workspace.")
            if path.exists():
                shutil.rmtree(path)

    def close(self):
        """Release reader sessions and remove temporary exports and utility staging copies."""
        with self._lock:
            failures = []
            for key in list(self.stages):
                try:
                    self._discard_stage(key)
                except Exception as exc:
                    failures.append(str(exc))
            self._binary_stages.clear()
            self.reader.close()
            self._exports.clear()
            self._temporary.cleanup()
            if failures:
                raise ValueError("Native staging cleanup was incomplete: " + "; ".join(failures))
