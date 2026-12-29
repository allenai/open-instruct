"""Undo SynthFormulaNet's tokenisation ("each LaTeX symbol is separated by a space").

detok() only removes spaces. It keeps the ones that carry meaning: after a control word before a letter (\\xi x),
after a control space (\\ ), inside text-mode groups (\\text{for all}), and after a row break before a bracket that is
not a length (\\\\ [a] is not \\\\[a]).
"""
import re

TEXT_MACROS = ("text", "textrm", "textbf", "textit", "textnormal", "texttt", "textsf", "mbox", "hbox")
_CONTROL_WORD = re.compile(r"\\[A-Za-z]+$")
_LENGTH = re.compile(r"^\[-?[0-9.]+(cm|mm|pt|em|ex|in|pc|mu|bp|sp|dd|cc)\]")
_CUSTOM_MACRO = re.compile(r"(?:^| )\\ [A-Za-z] [A-Za-z](?: |$)")  # "\ p d e": an unexpanded user macro, a bad label


class BadLabel(ValueError):
  pass


def _text_group_end(s, start):
  """Index just past the brace group opening at s[start] == '{'."""
  depth = 0
  i = start
  while i < len(s):
    c = s[i]
    if c == "\\":
      i += 2
      continue
    if c == "{":
      depth += 1
    elif c == "}":
      depth -= 1
      if depth == 0:
        return i + 1
    i += 1
  raise BadLabel("unclosed text group")


def _join(tokens):
  out = []
  prev = None
  for tok in tokens:
    if tok == "":
      continue
    if tok == "\\":  # a control space
      out.append("\\ ")
      prev = "\\ "
      continue
    if prev is not None and _CONTROL_WORD.search(prev) and tok[0].isalpha():
      out.append(" ")
    out.append(tok)
    prev = tok
  return "".join(out)


def detok(s):
  if _CUSTOM_MACRO.search(s):
    raise BadLabel("unexpanded macro")
  # Split into text-mode groups (copied verbatim) and math (joined).
  pieces = []
  i = 0
  pattern = re.compile(r"\\(" + "|".join(TEXT_MACROS) + r")\s*\{")
  while True:
    m = pattern.search(s, i)
    if not m:
      pieces.append(("math", s[i:]))
      break
    pieces.append(("math", s[i:m.start()]))
    end = _text_group_end(s, m.end() - 1)
    pieces.append(("text", "\\" + m.group(1) + s[m.end() - 1:end]))
    i = end
  out = []
  for kind, piece in pieces:
    if kind == "text":
      out.append(piece)
      continue
    joined = _join(piece.split(" "))
    if out and joined and _CONTROL_WORD.search(out[-1]) and joined[0].isalpha():
      joined = " " + joined
    out.append(joined)
  result = "".join(out)
  # "\\ [x]": keep a space unless the bracket is a length, so a row that starts with a bracket stays a row.
  fixed = []
  i = 0
  while True:
    j = result.find("\\\\[", i)
    if j < 0:
      fixed.append(result[i:])
      break
    fixed.append(result[i:j + 2])
    if not _LENGTH.match(result[j + 2:]):
      fixed.append(" ")
    i = j + 2
  result = "".join(fixed).strip()
  if not result:
    raise BadLabel("empty")
  return result
