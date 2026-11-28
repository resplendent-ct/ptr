"""Optional fused arithmetic for C's existing Adam update, with NumPy fallback."""
import ctypes
import numpy as np
import c_fast_predict


class Tensor(ctypes.Structure):
    _fields_ = [(name, ctypes.c_void_p) for name in ('parameter', 'first', 'second', 'gradient')] + [('count', ctypes.c_size_t)]


library = getattr(c_fast_predict, '_library', None)
run = getattr(library, 'c_adam_update', None) if library is not None else None
if run is not None:
    run.argtypes = [ctypes.POINTER(Tensor), ctypes.c_size_t, ctypes.c_double,
                   ctypes.c_double, ctypes.c_double, ctypes.c_double]
    run.restype = None


class Adam:
    names = ('w1', 'b1', 'w2', 'b2')

    def __init__(self, model):
        self.model = model
        self.tensors = (Tensor * 4)()
        self.keep = []
        self.available = run is not None and not model.meta.get('residual_state')
        for i, name in enumerate(self.names):
            arrays = [getattr(model, group)[name] for group in ('params', 'first', 'second')]
            self.available &= all(a.dtype == np.float64 and a.flags.c_contiguous for a in arrays)
            self.keep.extend(arrays)
            if self.available:
                self.tensors[i] = Tensor(*(a.ctypes.data for a in arrays), None, arrays[0].size)

    def update(self, gradients, clip, rate, step):
        if not self.available or set(gradients) != set(self.names):
            return False
        if any(g.dtype != np.float64 or not g.flags.c_contiguous for g in gradients.values()):
            return False
        # Fallback replaces moment arrays. Refresh if any caller did so.
        if any(getattr(self.model, group)[name] is not self.keep[3*i+j]
               for i, name in enumerate(self.names) for j, group in enumerate(('params', 'first', 'second'))):
            return False
        for i, name in enumerate(self.names):
            self.tensors[i].gradient = gradients[name].ctypes.data
        run(self.tensors, 4, clip, rate, 1-.9**step, 1-.999**step)
        return True
