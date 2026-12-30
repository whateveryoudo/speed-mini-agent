from pathlib import Path

from mcp.server import MCPServer

BASE_DIR = Path(__file__).resolve().parent
mcp = MCPServer("mini-agent-mcp")

@mcp.tool()
def list_project_files(subdir:str = ".") -> str:
    """列出当前项目目录下的文件和子目录，参数subdir为相对路径，默认当前根目录"""
    target = (BASE_DIR / subdir).resolve()
    if not target.is_relative_to(BASE_DIR) or not target.is_dir():
        return f"错误：无效的目录->{subdir}"
    items = []
    for p in sorted(target.iterdir()):
        if p.name in {".venv", "__pycache__", ".git"}:
            continue
        prefix = "[目录]" if p.is_dir() else "[文件]"
        items.append(f"{prefix} {p.name}")
    return "\n".join(items) if items else "目录为空"    

@mcp.tool()
def search_text(keyword: str) -> str:
    """在当前项目代码和文本文件中搜索包含自定关键词的行"""
    if not keyword.strip():
        return "错误：关键词不能为空"
    matched:list[str] = []
    for p in sorted(BASE_DIR.iterdir()):
        if not p.is_file() or p.suffix in {".lock", ".pyc"} or p.name.startswith(".env"):
            continue
        try:
            for line_no, line in enumerate(p.read_text(encoding="utf-8").splitlines(), 1):
                if keyword.lower() in line.lower():
                    matched.append(f"{p.name}:{line_no}:{line.strip()}")
                    if len(matched) >= 20:
                        return "\n".join(matched) + "\n...(最多显示20条)"
        except (UnicodeDecodeError, OSError):
            continue

    return "\n".join(matched) if matched else "未找到匹配项"

if __name__ == "__main__":
    mcp.run(transport="stdio")

