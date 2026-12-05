"""Methods of one module instance replaced by objects that hold that module (their "owner").

Several fast paths replace a method on one instance (`layer.forward`, `framework.embed_prefix`) with an object of a
module-level class that keeps the module, never a closure over it: a deep copy of the module gets an object that
holds the copy (deepcopy's memo), and the module stays picklable. A shallow copy (`copy.copy(module)`) copies the
instance dictionary by reference, so the copy would share the object, which holds the original; `install` therefore
gives the module's class a `__copy__` that makes the default shallow copy and then gives the copy its own objects,
each holding the copy. The class gets nothing else, and only when it defines no `__copy__` of its own.
"""
import copy
import inspect
import types


class Owned:
    """Base of the replacing objects: `owner` is the module, `replaced` what was on the instance before (or None)."""

    owner = None
    replaced = None
    _method_name = "forward"  # the method of the owner's class this object replaces

    @property
    def __signature__(self):  # the replaced method's parameters (generate() and other callers inspect them)
        if self.replaced is not None:
            return inspect.signature(self.replaced)
        return inspect.signature(getattr(type(self.owner), self._method_name).__get__(self.owner))

    def _starvla_rebind(self, owner):
        """This object for another module (a shallow copy of the owner)."""
        new = copy.copy(self)
        old, new.owner = self.owner, owner
        new.replaced = rebind(self.replaced, old, owner)
        new._rebound()
        return new

    def _rebound(self):
        """Hook for subclasses: drop what was built from the previous owner."""


def rebind(value, old, new):
    """`value` for module `new` if it belongs to module `old` (a replacing object, or a method bound to it)."""
    if isinstance(value, Owned) and value.owner is old:
        return value._starvla_rebind(new)
    if isinstance(value, types.MethodType) and value.__self__ is old:
        return types.MethodType(value.__func__, new)
    return value


def _shallow_copy(self):
    """copy.copy of a module with replaced methods: the default shallow copy, then each replacing object that holds
    the original is replaced by one that holds the copy (it would run the original's forward, with the original's
    training flag and parameters, otherwise)."""
    rv = self.__reduce_ex__(4)
    duplicate = copy._reconstruct(self, None, *rv)
    for key, value in list(vars(duplicate).items()):
        rebound = rebind(value, self, duplicate)
        if rebound is not value:
            vars(duplicate)[key] = rebound
    return duplicate


def install(owner, name, replacement):
    """Set `owner.<name>` = replacement on the instance, and make shallow copies of the owner's class rebind it."""
    cls = type(owner)
    if getattr(cls, "__copy__", None) is None:
        cls.__copy__ = _shallow_copy
    vars(owner)[name] = replacement
    return replacement
