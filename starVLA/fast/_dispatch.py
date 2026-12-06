"""Methods replaced for chosen instances, without holding any instance.

A fast path that changes a method of one module (a layer's `forward`, a framework's `embed_prefix`) replaces that method
on the module's class, once per process, by a dispatcher, and marks the chosen instance with a state object in its own
`__dict__`. The dispatcher receives the instance it is called for (`self`): a deep copy, a pickled copy, a shallow copy
(`copy.copy`, or a class's own `__copy__`), a DataParallel replica (`_replicate_for_data_parallel`) each run on
themselves, with their own parameters, buffers and training flag. An instance without a state runs the original
method, unchanged. A state object never holds a module; what it needs of the instance it gets as an argument.

A state is a callable `state(call, instance, args, kwargs)`, where `call(*args, **kwargs)` runs the rest of the chain
(the next state, or the original method). Several states (several fast paths) can be set on one instance for the same
method, each under its own tag; a state installed later wraps the ones installed before it (as a wrapper set later
would).

The class whose definition the instance uses is the one patched (a subclass that overrides the method gets its own
dispatcher). A dispatcher applies the states only when its class is that most derived definition, so a subclass
method that calls `super()` into a patched base does not apply them twice.
"""
import functools

_PREFIX = "_starvla_"
_tags = {}  # (class, method name) -> the tags installed for it, in order
_defining = {}  # (type, method name) -> the class in the type's MRO that defines it (a cache; classes do not change)


def _definition(cls, name):
    key = (cls, name)
    found = _defining.get(key)
    if found is None:
        found = _defining[key] = next(c for c in cls.__mro__ if name in vars(c))
    return found


def _key(name, tag):
    return f"{_PREFIX}{name}_{tag}"


def _dispatcher(cls, name, original):
    tags = _tags.setdefault((cls, name), [])

    @functools.wraps(original)  # the original's signature, name and docstring (generate() inspects forward)
    def dispatch(self, *args, **kwargs):
        own = self.__dict__
        states = [own[_key(name, tag)] for tag in tags if _key(name, tag) in own]
        if not states or _definition(type(self), name) is not cls:
            return original(self, *args, **kwargs)
        call = functools.partial(original, self)
        for state in states:  # each one wraps the ones installed before it
            call = _Link(state, call, self)
        return call(*args, **kwargs)

    dispatch._starvla_dispatch = True
    dispatch._starvla_original = original
    return dispatch


class _Link:
    """One state of a call's chain: `state(call, instance, args, kwargs)` with the rest of the chain as `call`."""

    __slots__ = ("state", "call", "instance")

    def __init__(self, state, call, instance):
        self.state, self.call, self.instance = state, call, instance

    def __call__(self, *args, **kwargs):
        return self.state(self.call, self.instance, args, kwargs)


def install(instance, name, tag, state):
    """Give `instance` the state `state` for its method `name` (patching the class once). Returns the state."""
    cls = _definition(type(instance), name)
    current = vars(cls)[name]
    if not getattr(current, "_starvla_dispatch", False):
        setattr(cls, name, _dispatcher(cls, name, current))
    tags = _tags.setdefault((cls, name), [])
    if tag not in tags:
        tags.append(tag)
    vars(instance)[_key(name, tag)] = state
    return state


def ensure_installed(cls, name, tag):
    """The class side of `install` (for a state restored by unpickling in a new process)."""
    cls = _definition(cls, name)
    current = vars(cls)[name]
    if not getattr(current, "_starvla_dispatch", False):
        setattr(cls, name, _dispatcher(cls, name, current))
    tags = _tags.setdefault((cls, name), [])
    if tag not in tags:
        tags.append(tag)


def state(instance, name, tag):
    """The state of `instance` for (name, tag), or None."""
    return vars(instance).get(_key(name, tag)) if hasattr(instance, "__dict__") else None


def remove(instance, name, tag):
    """Take the state off the instance (its method runs as before); True if there was one."""
    return vars(instance).pop(_key(name, tag), None) is not None


def original(cls, name):
    """The method `name` of `cls` as it was before any dispatcher."""
    function = getattr(cls, name)
    return getattr(function, "_starvla_original", function)
