"""C prediction entry: load the unchanged SDK prediction modules on demand."""
import gc,os,sys,types

# Loading NumPy and the SDK creates many short-lived import objects. Pause
# cyclic scans only for startup; ordinary prediction keeps normal collection.
_gc_enabled=gc.isenabled()
if _gc_enabled:gc.disable()

if sys.flags.no_site:
    suffix=os.path.join('lib','python%d.%d'%sys.version_info[:2],'site-packages')
    for root in (os.path.dirname(os.path.dirname(sys.executable)),sys.base_prefix):
        path=os.path.join(root,suffix)
        if os.path.isdir(path) and path not in sys.path:sys.path.append(path)

root=os.path.dirname(os.path.abspath(__file__))
for path in (os.path.join(root,'contest_harness'),os.path.join(root,'official-sdk','contest_harness')):
    if os.path.isfile(os.path.join(path,'cli.py')):
        # Training exports in __init__ are unnecessary in this prediction-only
        # process. All protocol, validation and serving code remains the SDK's.
        package=types.ModuleType('contest_harness');package.__path__=[path]
        package.__package__='contest_harness';package.__file__=os.path.join(path,'__init__.py')
        sys.modules['contest_harness']=package
        break

try:
    from contest_harness.cli import main,load_submission
    load_submission()
finally:
    if _gc_enabled:gc.enable()

if __name__=='__main__':
    if sys.argv[1:]!=['predict']:raise SystemExit('C serving entry accepts predict only')
    raise SystemExit(main(sys.argv))
