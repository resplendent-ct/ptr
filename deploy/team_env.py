"""Create the Compose environment once. Never overwrite an existing sealing key."""

import base64
import os
import secrets
import subprocess
from pathlib import Path

root = Path(__file__).resolve().parents[1]
revision = subprocess.check_output(["git", "-C", str(root), "rev-parse", "HEAD"], text=True).strip()
path = root / ".env.team"
with open(os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), "w", encoding="utf8") as f:
    f.write(f"RSI_SOURCE_REVISION={revision}\n")
    f.write("RSI_SEAL_KEY=" + base64.urlsafe_b64encode(secrets.token_bytes(32)).decode() + "\n")
    f.write("RSI_WORKER_TOKEN=" + secrets.token_urlsafe(32) + "\n")
print(f"Created {path.name}. Back up the keys privately.")
