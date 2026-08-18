#!/usr/bin/env python
"""Deploy THIS folder's server.py + index.html to the Aurora host and restart the app.

Self-contained: it always deploys the files sitting next to it, so rolling back is:
    git checkout <version>        # e.g. git checkout good-baseline
    python deploy.py              # push that version live

Connection settings come from environment variables (never hard-code credentials):
    AURORA_DEPLOY_HOST      target host or IP
    AURORA_DEPLOY_USER      SSH username
    AURORA_DEPLOY_PASSWORD  SSH password (or configure key-based auth in your SSH agent)
    AURORA_DEPLOY_REMOTE    remote app directory (e.g. C:\\aurora)
    AURORA_DEPLOY_PORT      app port to restart (default 8080)
    AURORA_DEPLOY_TASK      Windows scheduled-task name that runs the app (default "Aurora LLM UI")

Requires: pip install paramiko
"""
import os, sys, time, paramiko

HERE   = os.path.dirname(os.path.abspath(__file__))
HOST   = os.environ.get("AURORA_DEPLOY_HOST", "")
USER   = os.environ.get("AURORA_DEPLOY_USER", "")
PW     = os.environ.get("AURORA_DEPLOY_PASSWORD", "")
REMOTE = os.environ.get("AURORA_DEPLOY_REMOTE", "")
PORT   = os.environ.get("AURORA_DEPLOY_PORT", "8080")
TASK   = os.environ.get("AURORA_DEPLOY_TASK", "Aurora LLM UI")
FILES  = ("server.py", "index.html")

def clean(s):
    s = s.replace("\r", "\n"); return "\n".join(l for l in s.split("\n") if l.strip())

def main():
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    if not (HOST and USER and REMOTE):
        print("Set AURORA_DEPLOY_HOST, AURORA_DEPLOY_USER, AURORA_DEPLOY_REMOTE "
              "(and AURORA_DEPLOY_PASSWORD unless using key auth) before deploying.")
        return 1
    for fn in FILES:
        if not os.path.exists(os.path.join(HERE, fn)):
            print("MISSING:", fn, "- aborting"); return 1
    ssh = paramiko.SSHClient(); ssh.set_missing_host_key_policy(paramiko.AutoAddPolicy())
    ssh.connect(HOST, 22, USER, PW or None, timeout=20, look_for_keys=not PW, allow_agent=not PW)
    def run(label, cmd, t=60):
        _, o, e = ssh.exec_command(cmd, timeout=t)
        out = o.read().decode(errors="replace").strip(); err = e.read().decode(errors="replace").strip()
        print("---", label, "---")
        if out: print(clean(out))
        if err: print("[stderr]", clean(err)[:400])
    PS = 'powershell -NoProfile -Command '
    sftp = ssh.open_sftp()
    for fn in FILES:
        sftp.put(os.path.join(HERE, fn), REMOTE + "\\" + fn); print("uploaded", fn)
    sftp.close()
    run("kill app on " + PORT, PS + '"Get-NetTCPConnection -LocalPort %s -State Listen -ErrorAction SilentlyContinue | ForEach-Object { Stop-Process -Id $_.OwningProcess -Force -ErrorAction SilentlyContinue }; Write-Output KILLED"' % PORT)
    time.sleep(2)
    run("start task", PS + '"schtasks /run /tn \'%s\' | Out-Null; Write-Output RAN"' % TASK)
    time.sleep(6)
    run("GET / status", PS + '"try{(Invoke-WebRequest http://127.0.0.1:%s/ -UseBasicParsing -TimeoutSec 8).StatusCode}catch{$_.Exception.Message}"' % PORT)
    ssh.close(); print("DEPLOY DONE")
    return 0

if __name__ == "__main__":
    sys.exit(main())
