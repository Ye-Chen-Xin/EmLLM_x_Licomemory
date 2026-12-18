import ast
import platform
import subprocess

from .common import Path, inventory, sha, write


def audit(cfg, out):
    out.mkdir(parents=True, exist_ok=True)
    result = {}
    for repo, path in cfg["repos"].items():
        root = Path(path)
        files = inventory(root)
        if not files:
            raise FileNotFoundError(root)
        symbols = []
        for name in files:
            if not name.endswith(".py"):
                continue
            tree = ast.parse((root / name).read_bytes())
            for node in ast.walk(tree):
                if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    symbols.append(
                        dict(
                            path=name,
                            symbol=node.name,
                            line_range=[node.lineno, node.end_lineno],
                            parameters=ast.unparse(node.args),
                            calls=sorted(
                                {
                                    ast.unparse(x.func)
                                    for x in ast.walk(node)
                                    if isinstance(x, ast.Call)
                                }
                            ),
                        )
                    )
        result[repo] = dict(
            files=files,
            sha256=sha(files),
            symbols=symbols,
            commit=None
            if not (root / ".git").exists()
            else subprocess.check_output(
                ["git", "-C", path, "rev-parse", "HEAD"], text=True
            ).strip(),
        )
    result["host"] = platform.platform()
    for opt in [["-L"], ["topo", "-m"]]:
        try:
            result[opt[0]] = subprocess.run(
                ["nvidia-smi", *opt],
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
            ).stdout
        except FileNotFoundError:
            result[opt[0]] = None
    write(out / "audit.json", result)
