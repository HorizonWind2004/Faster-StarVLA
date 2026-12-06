"""Conservative library compatibility policy for the public fast-path selection.

These exact release versions have CPU regression coverage; this is not a claim of
GPU or real distributed DeepSpeed coverage. Missing or unlisted dependencies
make dependent paths decline before importing their implementation. Internal
shape checks at installation provide additional protection within these releases.
"""
import importlib.metadata

VERIFIED = {  # exact release versions in the CPU verification environments
    "torch": ("2.9.1",),
    "transformers": ("4.57.0", "5.24.1"),
    "deepspeed": ("0.16.9",),
    "diffusers": ("0.36.0",),
}

_ALL = ("torch",)
_TF = ("torch", "transformers")
_DS = ("torch", "deepspeed")
_DIFF = ("torch", "diffusers")
REQUIRES = {  # the libraries whose internals each path relies on
    "sdpa": _TF, "attn_mask": _TF, "hidden_only": _TF, "vision_attn": _TF, "vision_attn_relaxed": _TF,
    "vision_pos": _TF, "worker_prep": _TF, "worker_prep_framework": _TF, "compile_lm": _TF, "compile_vision": _TF,
    "video_prep": _TF + ("diffusers",), "text_longest": _TF + ("diffusers",), "compile_world_model": _TF + ("diffusers",),
    "worker_examples": _TF, "openpi_one_pass": _TF, "unused_views": _TF, "openpi_sdpa": _TF,
    "openpi_compile": _TF + ("deepspeed",),
    "allreduce": _DS, "unit_clip": _DS, "adamw_compiled": _DS, "grad_cast": _DS, "reduce_to_owner": _DS,
    "condition_once": _DIFF, "compile_head": _DIFF + ("transformers",),
    "frozen_no_grad": _ALL, "tf32": _ALL, "gc_freeze": _ALL,
}

_installed = {}
_warned = set()


def installed(library):
    """The installed version of `library`, or None."""
    if library not in _installed:
        try:
            _installed[library] = importlib.metadata.version(library)
        except importlib.metadata.PackageNotFoundError:
            _installed[library] = None
    return _installed[library]


def _release(version):
    return version.split("+")[0]


def unverified(name):
    """[(library, version)] of the libraries `name` relies on that are missing or not verified."""
    found = []
    for library in REQUIRES.get(name, _ALL):
        version = installed(library)
        if version is None or _release(version) not in VERIFIED[library]:
            found.append((library, version or "not installed"))
    return found


def allowed(name):
    """False (after one warning) if `name` meets a version it was not verified on."""
    found = unverified(name)
    if not found:
        return True
    if name not in _warned:
        _warned.add(name)
        versions = ", ".join(f"{library} {version} (verified: {', '.join(VERIFIED[library])})"
                             for library, version in found)
        print(f"[starVLA.fast] {name}: not verified on {versions}; upstream code runs "
              f"(path declined)", flush=True)
    return False
