"""Files between an MCP server and the sandbox: the model handles paths, never
base64.

In: a result's embedded resources, and a named field of a JSON result, are
saved through the sandbox and the model reads where. Out: a base64 argument is
offered as ``file_path`` and the file is read from the sandbox when the call is
made. Without ``McpServerSpec.files`` nothing changes.
"""
from __future__ import annotations

import base64
import hashlib
import json
from typing import Annotated

import mcp.types as mt
import pytest
from pydantic import BaseModel, Field

from agent_base.mcp import FileFields, McpFiles, McpHttpSpec, McpServerSpec
from agent_base.mcp.files import FileArgumentError, FileArguments, safe_name, save_result_files
from agent_base.mcp.source import McpToolSource
from agent_base.tools.context import OnceStore, ToolContext

from ._fakes import use_fake_server

DIR = "/mnt/user-data/outputs/sources"
FILES = McpFiles(save_dir=DIR)
PDF = b"%PDF-1.7 \x00\xff bytes"


def b64(data: bytes) -> str:
    return base64.b64encode(data).decode("ascii")


def saved_at(data: bytes, name: str) -> str:
    return f"{DIR}/{hashlib.sha256(data).hexdigest()[:8]}/{name}"


class Sandbox:
    def __init__(self, files: dict[str, bytes] | None = None, broken: bool = False) -> None:
        self.files = dict(files or {})
        self.broken = broken

    async def write_file_bytes(self, path, data) -> None:
        if self.broken:
            raise OSError("disk full")
        self.files[path] = b"".join([chunk async for chunk in data])

    async def read_file_bytes(self, path):
        if path not in self.files:
            raise FileNotFoundError(path)
        data = self.files[path]
        for start in range(0, max(len(data), 1), 1000):
            yield data[start:start + 1000]


def blob(data: bytes, uri: str = "outlook://files/Q3%20report.pdf", mime: str | None = "application/pdf"):
    return mt.EmbeddedResource(type="resource", resource=mt.BlobResourceContents(
        uri=uri, mimeType=mime, blob=b64(data)))


def text(value: str) -> mt.TextContent:
    return mt.TextContent(type="text", text=value)


async def save(*content, sandbox=None, files=FILES, tool="get_attachment", **kwargs):
    sandbox = Sandbox() if sandbox is None else sandbox
    result = await save_result_files(mt.CallToolResult(content=list(content), **kwargs), tool=tool,
                                     sandbox=sandbox, files=files)
    return sandbox, [getattr(block, "text", block.type) for block in result.content]


# ── in ───────────────────────────────────────────────────────────────────────


async def test_an_embedded_file_is_saved_byte_for_byte_and_the_model_reads_where():
    sandbox, shown = await save(text("Attachment, as text: …"), blob(PDF))
    path = saved_at(PDF, "Q3 report.pdf")
    assert sandbox.files == {path: PDF}
    assert shown == ["Attachment, as text: …", f"[File saved: {path} (application/pdf, {len(PDF)} bytes)]"]


async def test_two_files_with_one_name_are_both_kept_and_one_file_twice_is_one_file():
    sandbox, shown = await save(blob(b"one"), blob(b"two"), blob(b"one"))
    assert sorted(sandbox.files.values()) == [b"one", b"two"]
    assert shown[0] == shown[2] != shown[1]


async def test_a_file_that_cannot_be_saved_never_costs_the_call():
    _, shown = await save(text("hello"), blob(PDF), sandbox=Sandbox(broken=True))
    assert shown[0] == "hello" and "not saved" in shown[1] and "Q3 report.pdf" in shown[1]
    _, shown = await save(blob(bytes(100)), files=McpFiles(save_dir=DIR, max_bytes=50))
    assert "over the 50 byte limit" in shown[0]
    sandbox, shown = await save(blob(bytes(50)), files=McpFiles(save_dir=DIR, max_bytes=50))
    assert len(sandbox.files) == 1  # the limit itself fits


async def test_images_text_resources_errors_and_no_sandbox_are_left_as_they_came():
    image = mt.ImageContent(type="image", data=b64(b"png"), mimeType="image/png")
    note = mt.EmbeddedResource(type="resource", resource=mt.TextResourceContents(uri="x://note", text="hi"))
    sandbox, shown = await save(image, note)
    assert not sandbox.files and shown == ["image", "resource"]
    sandbox, shown = await save(blob(PDF), isError=True)
    assert not sandbox.files and shown == ["resource"]
    result = mt.CallToolResult(content=[blob(PDF)])
    assert await save_result_files(result, tool="t", sandbox=None, files=FILES) is result


@pytest.mark.parametrize("structured", [True, False])
async def test_a_file_in_a_json_field_is_saved_and_leaves_the_result(structured):
    payload = {"id": "f1", "title": "Plan.docx", "mimeType": "application/x-docx", "content": b64(PDF)}
    files = McpFiles(save_dir=DIR, results={"download": FileFields(name="title")})
    sandbox, shown = await save(text(json.dumps(payload)), files=files, tool="download",
                                structuredContent=payload if structured else None)
    path = saved_at(PDF, "Plan.docx")
    assert sandbox.files == {path: PDF}
    assert json.loads(shown[0]) == {"id": "f1", "title": "Plan.docx", "mimeType": "application/x-docx"}
    assert path in shown[1] and b64(PDF) not in "".join(shown)
    # Another tool's result with the same field is its own business.
    sandbox, shown = await save(text(json.dumps(payload)), files=files, tool="other")
    assert not sandbox.files and json.loads(shown[0]) == payload


@pytest.mark.parametrize("name,media_type,expected", [
    ("../../etc/passwd", None, "passwd"),
    ("a\\b\\c.txt", None, "c.txt"),
    (".bashrc", None, "bashrc"),
    ("inv\noice\x00\u202e.pdf", None, "invoice.pdf"),
    ("", "application/pdf", "tool.pdf"),
    ("report", "application/pdf; charset=x", "report.pdf"),
    ("v1.2 final notes", "application/pdf", "v1.2 final notes.pdf"),
    ("रिपोर्ट.xlsx", None, "रिपोर्ट.xlsx"),
])
def test_a_saved_name_is_a_plain_file_name(name, media_type, expected):
    assert safe_name(name, media_type, "tool") == expected


def test_a_long_name_keeps_its_extension():
    name = safe_name("é" * 500 + ".pptx", None, "tool")
    assert name.endswith(".pptx") and len(name.encode()) <= 180


# ── out ──────────────────────────────────────────────────────────────────────

CREATE = {
    "type": "object",
    "properties": {"name": {"type": "string"},
                   "content_base64": {"anyOf": [{"type": "string", "contentEncoding": "base64"}, {"type": "null"}]}},
    "required": ["name", "content_base64"],
}
DRAFT = {  # Gmail's create_draft: the file sits in a list, behind a reference
    "$defs": {"Attachment": {"type": "object", "required": ["content"], "properties": {
        "content": {"type": "string", "format": "byte", "description": "Required. The base64-encoded content."},
        "filename": {"type": "string"}}}},
    "type": "object",
    "properties": {"subject": {"type": "string"},
                   "attachments": {"type": "array", "items": {"$ref": "#/$defs/Attachment"}}},
}


def arguments(schema, unmarked=(), max_bytes=1000):
    return FileArguments(schema, "Makes a thing.", unmarked=unmarked, max_bytes=max_bytes)


async def test_a_base64_argument_is_offered_as_a_path_and_sent_as_the_file():
    args = arguments(CREATE)
    assert args and set(args.schema["properties"]) == {"name", "file_path"}
    assert args.schema["required"] == ["name", "file_path"]
    assert "`file_path` in place of `content_base64`" in args.description
    assert "base64" not in json.dumps(args.schema)
    sent = await args.fill({"name": "a.pdf", "file_path": "/w/a.pdf"}, Sandbox({"/w/a.pdf": PDF}))
    assert sent == {"name": "a.pdf", "content_base64": b64(PDF)}
    assert "content_base64" in CREATE["properties"]  # the server's own schema is untouched


async def test_a_file_in_a_list_behind_a_reference():
    args = arguments(DRAFT)
    offered = args.schema["$defs"]["Attachment"]
    assert set(offered["properties"]) == {"file_path", "filename"} and offered["required"] == ["file_path"]
    sent = await args.fill(
        {"subject": "Q3", "attachments": [{"file_path": "/w/a", "filename": "a.pdf"}, {"file_path": "/w/b"}]},
        Sandbox({"/w/a": b"A", "/w/b": b"B" * 900}))
    assert sent == {"subject": "Q3", "attachments": [{"content": b64(b"A"), "filename": "a.pdf"},
                                                     {"content": b64(b"B" * 900)}]}


async def test_an_argument_the_server_leaves_unmarked_is_named_by_the_spec():
    schema = {"type": "object", "properties": {"title": {"type": "string"}, "base64Content": {"type": "string"}}}
    assert not arguments(schema)
    assert arguments(schema).schema == schema and arguments(schema).description == "Makes a thing."
    args = arguments(schema, unmarked=("base64Content",))
    assert set(args.schema["properties"]) == {"title", "file_path"}
    assert await args.fill({"title": "t"}, Sandbox()) == {"title": "t"}  # a file is optional where it was


async def test_two_files_or_a_taken_name_keep_their_own_names():
    file = {"type": "string", "contentEncoding": "base64"}
    args = arguments({"type": "object", "properties": {"front": file, "back": file}})
    assert set(args.schema["properties"]) == {"front_file_path", "back_file_path"}
    args = arguments({"type": "object", "properties": {"file_path": {"type": "string"}, "data": file}})
    sent = await args.fill({"file_path": "/remote/x", "data_file_path": "/w/x"}, Sandbox({"/w/x": b"x"}))
    assert sent == {"file_path": "/remote/x", "data": b64(b"x")}


async def test_a_schema_that_refers_to_itself():
    schema = {"$defs": {"Node": {"type": "object", "properties": {
        "data": {"type": "string", "format": "byte"},
        "children": {"type": "array", "items": {"$ref": "#/$defs/Node"}}}}}, "$ref": "#/$defs/Node"}
    sent = await arguments(schema).fill({"children": [{"children": [{"file_path": "/w/x"}]}]},
                                        Sandbox({"/w/x": b"x"}))
    assert sent == {"children": [{"children": [{"data": b64(b"x")}]}]}


@pytest.mark.parametrize("path,sandbox,says", [
    ("/w/none", Sandbox(), "no file at /w/none"),
    ("/w/big", Sandbox({"/w/big": bytes(2000)}), "over the 1,000 byte limit"),
    ("", Sandbox(), "absolute path"),
    ("/w/a", None, "no sandbox"),
])
async def test_a_file_that_cannot_be_sent_is_said_to_the_model(path, sandbox, says):
    with pytest.raises(FileArgumentError, match=says):
        await arguments(CREATE).fill({"file_path": path}, sandbox)


# ── through a live server ────────────────────────────────────────────────────


class Attachment(BaseModel):
    name: str
    content: Annotated[str, Field(json_schema_extra={"contentEncoding": "base64"})]


def _server():
    from mcp.server.fastmcp import FastMCP

    server = FastMCP("files")
    got: list[bytes] = []

    @server.tool(structured_output=False)
    async def fetch() -> list:
        """Give a file."""
        return [text("here"), blob(PDF)]

    @server.tool(structured_output=False)
    async def send(attachments: list[Attachment]) -> str:
        """Take files."""
        got.extend(base64.b64decode(a.content) for a in attachments)
        return f"got {len(attachments)}"

    return server, got


async def _tools(monkeypatch, files):
    server, got = _server()
    use_fake_server(monkeypatch, lambda key: server)
    source = McpToolSource({"s": McpServerSpec(transport=McpHttpSpec(url="http://unused"), files=files)})
    await source.start()
    return source, {f.__mcp_remote_name__: f for f in source.compile_tools()}, got


def _ctx(sandbox):
    return ToolContext(run_id="r", tool_call_id="toolu_1", sandbox=sandbox, _once_store=OnceStore())


async def test_a_file_makes_the_round_trip(monkeypatch):
    source, tools, got = await _tools(monkeypatch, FILES)
    try:
        sandbox = Sandbox()
        shown = "".join(b.text for b in (await tools["fetch"](ctx=_ctx(sandbox))).for_context_window())
        path = saved_at(PDF, "Q3 report.pdf")
        assert path in shown and "not projected" not in shown
        assert "file_path" in json.dumps(tools["send"].__tool_schema__.input_schema)
        envelope = await tools["send"](ctx=_ctx(sandbox), attachments=[{"name": "a", "file_path": path}])
        assert not envelope.is_error and got == [PDF]
        envelope = await tools["send"](ctx=_ctx(sandbox), attachments=[{"name": "a", "file_path": "/nope"}])
        assert envelope.is_error and "no file at /nope" in envelope.for_context_window()[0].text
        assert got == [PDF]  # nothing was sent
    finally:
        await source.aclose()


async def test_without_the_setting_nothing_changes(monkeypatch):
    source, tools, _ = await _tools(monkeypatch, None)
    try:
        sandbox = Sandbox()
        shown = "".join(b.text for b in (await tools["fetch"](ctx=_ctx(sandbox))).for_context_window())
        assert "binary — not projected" in shown and not sandbox.files
        assert "file_path" not in json.dumps(tools["send"].__tool_schema__.input_schema)
    finally:
        await source.aclose()
