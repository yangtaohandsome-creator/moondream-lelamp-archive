"""Terminate only a recorded child tree, including descendants with new sessions."""
import subprocess


def terminate_owned_tree(child, grace=5):
    import psutil
    try:
        root=psutil.Process(child.pid)
        owned=root.children(recursive=True)+[root]
    except psutil.NoSuchProcess:
        owned=[]
    for proc in reversed(owned):
        try:proc.terminate()
        except psutil.NoSuchProcess:pass
    gone,alive=psutil.wait_procs(owned,timeout=grace)
    for proc in alive:
        try:proc.kill()
        except psutil.NoSuchProcess:pass
    if child.poll() is None:
        try:child.wait(timeout=2)
        except subprocess.TimeoutExpired:child.kill();child.wait()
