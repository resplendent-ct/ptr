"""Read only the explicitly configured PyTRIO key; never persist or print it."""
import os

def pytrio_key():
    key=os.environ.get('PYTRIO_API_KEY','').strip()
    if key:return key,'process_environment'
    if os.name=='nt':
        import winreg
        for scope,hive,path in [('user_environment',winreg.HKEY_CURRENT_USER,'Environment'),
                                ('machine_environment',winreg.HKEY_LOCAL_MACHINE,r'SYSTEM\CurrentControlSet\Control\Session Manager\Environment')]:
            try:
                with winreg.OpenKey(hive,path) as handle:value,kind=winreg.QueryValueEx(handle,'PYTRIO_API_KEY')
            except OSError:continue
            if kind in (winreg.REG_SZ,winreg.REG_EXPAND_SZ) and isinstance(value,str) and value.strip():return value.strip(),scope
    return None,None

def status():
    value,scope=pytrio_key()
    return {'configured':bool(value),'scope':scope}
