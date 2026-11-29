"""C's canonical numeric schema, with the original validator as fallback."""
import math
from input_schema import flatten

PATHS=tuple(flatten({'sensors':[0.]*21,'settings':[0.]*3})[0])
KEYS=frozenset(('sensors','settings'))
NUMBER_TYPES=(int,float)

def supported(paths):
    return tuple(paths)==PATHS

def read(inputs,*,finite=True):
    if not isinstance(inputs,dict) or inputs.keys()!=KEYS:return None
    sensors=inputs['sensors'];settings=inputs['settings']
    if not isinstance(sensors,list) or len(sensors)!=21 or not isinstance(settings,list) or len(settings)!=3:return None
    values=sensors+settings
    if not all(type(value) in NUMBER_TYPES for value in values):return None
    if finite and not all(math.isfinite(value) for value in values):return None
    return values
